"""Stream sources, reserve evaluation identities and sample disjoint training images."""

import base64
import random
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from itertools import islice, zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image

from ..utils.hashing import sha256_bytes, sha256_file
from ..utils.io import read_json, read_jsonl, write_json, write_jsonl
from . import builders, dedup


def parquet(path, columns=None, *, batch_size=8):
    if not path.exists():
        return
    import pyarrow.parquet as pq

    with pq.ParquetFile(path) as file:
        if columns is not None:
            columns = [c for c in columns if c in file.schema_arrow.names]
        for batch in file.iter_batches(batch_size=batch_size, columns=columns):
            yield from batch.to_pylist()


def coco_id(row):
    return int(row["image_id"] if "image_id" in row else row["image_info"]["id"])


def add_reference(groups, i, row):
    """Keep one set of image metadata and all references, including nonadjacent rows."""
    source, refs = groups.setdefault(i, ({}, []))
    info = builders.image_info(row)
    if info:
        source["image_info"] = info
    for key in ("image", "path", "image_path", "file_name"):
        if value := row.pop(key, None):
            source.setdefault(key, value)
    if "queries" in row or "ref_list" in row or "bbox" in row:
        refs.append(row)


def group_tasks(rows, meta, rng=None):
    refs = [ref for row in rows for ref in builders.references(row, meta["width"], meta["height"])]
    if rng:
        rng.shuffle(refs)
    return {q["question"]: dict(meta, **q) for q in builders.tasks(refs)}.values()


class Images:
    def __init__(self, root, out, extra_zips=()):
        self.root = root
        self.downloads = out / "train2014"
        self.members = {}
        for path in [root / "val2017.zip", root / "coco.zip", *extra_zips]:
            if path.exists():
                with ZipFile(path) as archive:
                    for name in archive.namelist():
                        if name.lower().endswith(".jpg"):
                            self.members[Path(name).name] = (path, name)

    @staticmethod
    def embedded(embedded):
        if isinstance(embedded, dict) and embedded.get("bytes"):
            return embedded["bytes"]
        if isinstance(embedded, bytes) and embedded:
            return embedded
        if isinstance(embedded, str) and embedded:
            return base64.b64decode(embedded)

    def read(self, i, row):
        if data := self.embedded(row.get("image")):
            return data
        name = f"COCO_train2014_{i:012d}.jpg"
        for value in (
            row.get("image_path"),
            row.get("path"),
            row.get("file_name"),
            row.get("image_info", {}).get("file_name"),
        ):
            if value:
                path = self.root / value
                if path.is_file():
                    return path.read_bytes()
        for directory in [self.root / "images", self.root / "train2014", self.root, self.downloads]:
            for file in [f"{i}.jpg", f"{i:012d}.jpg", name]:
                path = directory / file
                if path.is_file():
                    data = path.read_bytes()
                    if (
                        directory == self.downloads
                        and sha256_bytes(data) != path.with_suffix(".sha256").read_text().strip()
                    ):
                        raise ValueError(f"SHA mismatch for {i}")
                    return data
        for file in (f"{i:012d}.jpg", name, f"{i}.jpg"):
            if file in self.members:
                path, member = self.members[file]
                with ZipFile(path) as archive:
                    return archive.read(member)
        raise FileNotFoundError(f"No source for COCO image {i}")

    def fetch(self, i, expected=None):
        name = f"COCO_train2014_{i:012d}.jpg"
        path = self.downloads / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(
            "https://images.cocodataset.org/train2014/" + name, timeout=45
        ) as response:
            data = response.read()
        with Image.open(BytesIO(data)) as image:
            if image.format != "JPEG":
                raise ValueError(name)
            image.load()
        digest = sha256_bytes(data)
        if expected and digest != expected:
            raise ValueError(f"SHA mismatch for {name}")
        with TemporaryDirectory(dir=path.parent) as directory:
            temp = Path(directory) / name
            temp.write_bytes(data)
            if sha256_file(temp) != digest:
                raise ValueError(f"SHA mismatch for {name}")
            sidecar = temp.with_suffix(".sha256")
            sidecar.write_text(digest)
            sidecar.replace(path.with_suffix(".sha256"))
            temp.replace(path)


def benchmarks(out, external_dir, fetch):
    if external_dir:
        for split, file in [("cv3d", "test_3d.parquet"), ("blink", "blink-depth.parquet")]:
            for r in parquet(external_dir / file):
                if split == "blink":
                    from ..eval.external import validate_blink

                    validate_blink([r])
                yield (
                    split,
                    str(r.get("source_filename") or r["idx"]),
                    r,
                    r.get("image") or r.get("image_1"),
                )
    vstar = out / "sources/vstar"
    hr = out / "sources/hr"
    if fetch:
        from huggingface_hub import snapshot_download

        for repo, folder, patterns in [
            (
                "craigwu/vstar_bench",
                vstar,
                ["test_questions.jsonl", "direct_attributes/*", "relative_position/*"],
            ),
            ("DreamMr/HR-Bench", hr, ["*.parquet"]),
        ]:
            snapshot_download(repo, repo_type="dataset", local_dir=folder, allow_patterns=patterns)
    if (vstar / "test_questions.jsonl").exists():
        for r in read_jsonl(vstar / "test_questions.jsonl"):
            path = (vstar / r["image"]).resolve()
            if not path.is_relative_to(vstar.resolve()):
                raise ValueError(path)
            yield "vstar", r["image"], r, path.read_bytes()
    for version in ("4k", "8k"):
        for r in parquet(hr / f"hr_bench_{version}.parquet", batch_size=1):
            yield "hr-" + version, str(r.get("index", "")), r, r["image"]


def balanced(rows, n, rng):
    """Alternate singles and pairs, cycling directions and crowded strata."""
    buckets = defaultdict(list)
    for r in rows:
        buckets[(r["task"], r["answer"], r.get("same_category", r["crowded"]))].append(r)
    for bucket in buckets.values():
        rng.shuffle(bucket)

    def cycle(task):
        groups = [buckets[k] for k in sorted(buckets) if k[0] == task]
        while any(groups):
            for g in groups:
                if g:
                    yield g.pop()

    result = []
    for group in zip_longest(cycle("single"), cycle("pair")):
        result.extend(r for r in group if r)
        if len(result) >= n:
            break
    return result[:n]


def prepare(
    refcoco_dir: Path,
    out: Path,
    *,
    diagnostic_dir=None,
    external_dir=None,
    fetch_benchmarks=False,
    download_missing=False,
    workers=8,
    train_hashes=None,
    image_zips=(),
    sft_size=4000,
    rl_size=3000,
    eval_size=1000,
    seed=42,
):
    pins = read_json(train_hashes) if train_hashes else {}
    rng = random.Random(seed)
    images = Images(refcoco_dir, out, extra_zips=image_zips)
    (out / "images").mkdir(parents=True, exist_ok=True)
    excluded = Counter()
    splits = defaultdict(list)
    ownership = {}

    def reserve(split, i, data, meta=None):
        with Image.open(BytesIO(data)) as src:
            w, h = src.size
            ext = src.format.lower()
        info = dict(width=w, height=h, id=i)
        if meta and (meta["width"], meta["height"]) != (w, h):
            raise ValueError(f"Wrong image dimensions for {i}")
        keys = dedup.fingerprints(info, data)
        if meta and meta.get("sha256", keys["sha256"]) != keys["sha256"]:
            raise ValueError(f"SHA mismatch for {i}")
        # Multiple questions and marked variants may share a source within a benchmark.
        for field, value in keys.items():
            owner = ownership.get((field, value))
            if owner and (owner != split or split == "train"):
                excluded[f"{split}/{field}"] += 1
                return None
        for k, v in keys.items():
            ownership[k, v] = split
        path = out / "images" / f"{keys['sha256']}.{ext}"
        if not path.exists() or sha256_file(path) != keys["sha256"]:
            path.write_bytes(data)
        return dict(
            image_id=i,
            image_path=str(path),
            width=w,
            height=h,
            sha256=keys["sha256"],
            rgb=keys["rgb"],
        )

    reserved_ids = set()
    if diagnostic_dir:
        for name in ("val", "heldout"):
            path = diagnostic_dir / f"{name}.jsonl"
            if not path.exists():
                continue
            for r in read_jsonl(path):
                split = "diagnostic-" + name
                reserved_ids.add(int(r["id"]))
                local = diagnostic_dir / "images" / f"{r['id']}.jpg"
                data = local.read_bytes() if local.exists() else images.read(int(r["id"]), r)
                meta = reserve(split, int(r["id"]), data, r)
                if meta:
                    splits[split].extend(dict(meta, **q) for q in builders.diagnostics(r))
    hr_refs = {}
    for split, key, r, image in benchmarks(out, external_dir, fetch_benchmarks):
        if isinstance(image, str) and image.isdecimal() and split.startswith("hr-"):
            meta = hr_refs[split, image]
        else:
            if not image:
                raise ValueError(f"Missing benchmark image for {split}/{key}")
            data = images.read(0, {"image": image})
            identity = sha256_bytes(data) if split.startswith("hr-") else key
            meta = reserve(split, f"{split}/{identity}", data)
        if split.startswith("hr-"):
            hr_refs[split, key] = meta
        if meta:
            splits[split].append(dict(meta, **builders.vqa(r)))

    names = ["val", "testA", "testB", "plus-testA", "plus-testB"]
    columns = [
        "image_id",
        "image_info",
        "raw_image_info",
        "ref_list",
        "category_id",
        "file_name",
        "image_path",
        "sentences",
        "raw_sentences",
        "captions",
        "bbox",
        "split",
    ]

    def load(i, source, online):
        expected = pins.get(str(i))
        try:
            data = images.read(i, source)
        except FileNotFoundError:
            if not online:
                raise
            images.fetch(i, expected=expected)
            data = images.read(i, {})
        if expected and sha256_bytes(data) != expected:
            raise ValueError(f"SHA mismatch for COCO {i}")
        return data

    # Draw once per image, independently of how many expressions each split contains.
    candidates = defaultdict(dict)
    for name in names:
        groups = {}
        for row in parquet(refcoco_dir / f"{name}.parquet", columns):
            add_reference(groups, coco_id(row), row)
        for i, group in groups.items():
            candidates[i][name] = group
    pending = {}
    for i, options in candidates.items():
        chosen = rng.choice(list(options))
        if i in reserved_ids:
            excluded[chosen + "/id"] += 1
        else:
            pending[i] = (chosen, *options[chosen])
        for name in options:
            if name != chosen:
                excluded[name + "/shared_id"] += 1
    reserved_ids.update(candidates)
    del candidates

    def emit(i, data):
        name, source, rows = pending.pop(i)
        meta = reserve(name, i, data, source.get("image_info"))
        if meta:
            splits[name].extend(group_tasks(rows, meta))

    # A nested test split can supply the image for a winning flat split. Stream
    # bytes separately so only annotations need to stay resident across splits.
    for name in names:
        for row in parquet(refcoco_dir / f"{name}.parquet", ["image_id", "image_info", "image"]):
            i = coco_id(row)
            if i in pending and (data := images.embedded(row.get("image"))):
                emit(i, data)
    for i in list(pending):
        emit(i, load(i, pending[i][1], download_missing))
    for name in names:
        if name in splits:
            splits[name] = balanced(splits[name], eval_size, rng)

    groups = {}
    source = refcoco_dir / "train.json"
    if source.exists():
        for row in read_json(source):
            add_reference(groups, int(row["id"]), row)
    for row in parquet(refcoco_dir / "train.parquet", [*columns, "image"]):
        if row.get("split", "train") == "train":
            add_reference(groups, coco_id(row), row)
    ids = [i for i, (_, rows) in groups.items() if rows]
    rng.shuffle(ids)
    pools = {"sft": [], "rl": []}
    sizes = {"sft": sft_size, "rl": rl_size}
    per_image = 12

    def consume(ids, online):
        missing = []
        remaining = iter(ids)

        def read(i):
            try:
                return load(i, groups[i][0], online)
            except FileNotFoundError:
                if online:
                    raise
                return None

        with ThreadPoolExecutor(max_workers=workers) as pool:
            while True:
                # Each image belongs to one pool and contributes at most per_image
                # tasks. Only submit downloads that even full groups would need.
                needed = sum(
                    (max(0, sizes[k] - len(rows)) + per_image - 1) // per_image
                    for k, rows in pools.items()
                )
                chunk = list(islice(remaining, min(workers, needed)))
                if not chunk:
                    return missing
                for i, data in zip(chunk, pool.map(read, chunk), strict=True):
                    if data is None:
                        missing.append(i)
                        continue
                    source, rows = groups[i]
                    meta = reserve("train", i, data, source.get("image_info"))
                    if not meta:
                        continue
                    dest = min(
                        (k for k in pools if len(pools[k]) < sizes[k]),
                        key=lambda k: len(pools[k]) / sizes[k],
                    )
                    pools[dest].extend(balanced(group_tasks(rows, meta, rng), per_image, rng))

    available = [i for i in ids if i not in reserved_ids]
    excluded["train/id"] = len(ids) - len(available)
    missing = consume(available, False)
    excluded["train/missing_local"] = len(missing)
    if download_missing:
        consume(missing, True)
    for name, rows in pools.items():
        splits[name] = balanced(rows, sizes[name], rng)
    report = dict(
        counts={}, sources={}, tasks={}, excluded=dict(excluded), seed=seed, requested=sizes
    )
    if (out / "manifest.json").exists():
        missing = set(read_json(out / "manifest.json")["counts"]) - splits.keys()
        if missing:
            raise ValueError(
                f"Rebuild would leave stale splits {sorted(missing)}. Use a new output directory."
            )
    for split, rows in splits.items():
        for j, row in enumerate(rows):
            row.update(split=split, uid=f"{split}/{j}")
        report["counts"][split] = len(rows)
        report["sources"][split] = len({r["image_id"] for r in rows})
        report["tasks"][split] = dict(Counter(r["task"] for r in rows))
        write_jsonl(out / f"{split}.jsonl", rows)
    write_json(out / "manifest.json", report)
    return report
