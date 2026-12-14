"""Geometry and I/O shared by the experiment, without a torch dependency."""
import math
import re
from pathlib import Path
from task import valid_box, relation, iou, load_jsonl

ROOT = Path("stage4")
OUT = ROOT / "results"
SEEDS = (42, 123)
SPLITS = ("fit", "hold", "dev", "test", "confirm")
SIDE = 384
EXTRA = (SIDE//32)**2


def original(split, seed):
    paths = {"fit": f"stage2/results/dev-w1-s{seed}.jsonl",
             "hold": f"stage2/results/hold-w1-s{seed}.jsonl",
             "dev": f"stage3/results/free-parent-s{seed}.jsonl"}
    return Path(paths.get(split, OUT / f"base-{split}-s{seed}.jsonl"))


def pictures(split):
    return Path({"fit":"data/images","hold":"stage2/data/images",
                 "dev":"stage3/data/images"}.get(split,"stage4/data/images"))


def size(b, w, h):
    return ((b[2]-b[0])*w/1000, (b[3]-b[1])*h/1000) if valid_box(b) else (0,0)


def window(a,b,w,h):
    """Choose the object whose shortest side is smallest in input pixels."""
    role = min(("a","b"), key=lambda r: min(size(a if r=="a" else b,w,h)))
    box = a if role=="a" else b
    if not valid_box(box):
        return role,[0,0,w,h]
    side = max(192, math.ceil(3*max(size(box,w,h))))
    left = round((box[0]+box[2])*w/2000 - side/2)
    top = round((box[1]+box[3])*h/2000 - side/2)
    x,y = max(0,min(w-side,left)),max(0,min(h-side,top))
    return role, [x,y,min(w,x+side),min(h,y+side)]


def decode(raw):
    # Consume only the first, explicitly prefixed coordinate list.
    m = re.match(r"^\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]",raw)
    if not m:
        return None
    out = list(map(int,m.groups()))
    return out if valid_box(out) else None


def restore(box, crop, w, h):
    if not valid_box(box):
        return None
    x,y,r,d=crop
    return [round((x*1000+box[0]*(r-x))/w),round((y*1000+box[1]*(d-y))/h),
            round((x*1000+box[2]*(r-x))/w),round((y*1000+box[3]*(d-y))/h)]


def hit(row, a, b, kind="geometry"):
    ok = iou(a,row["gt_a"])>=.5 and iou(b,row["gt_b"])>=.5
    correct = relation(a,b)==row["gold"]
    if kind=="direction": return int(correct)
    if kind=="boxes": return int(ok)
    if kind=="answer": return int(ok and row["answer"]==row["gold"])
    if kind!="geometry": raise ValueError(kind)
    return int(ok and correct)


def combine(row, rec, weight=1.0):
    role, crop=window(row["pred_a"],row["pred_b"],row["width"],row["height"])
    assert (rec["id"],rec["flip"],rec["role"],rec["crop"])==(row["id"],row["flip"],role,crop)
    assert rec["tokens"]==EXTRA
    box=restore(decode(rec["local_raw"]),crop,row["width"],row["height"])
    if not valid_box(box): box=None
    a,b=row["pred_a"],row["pred_b"]
    old=a if role=="a" else b
    candidate=box
    if box is not None and valid_box(old):
        box=[(1-weight)*p + weight*q for p,q in zip(old,box,strict=True)]
    if box is not None:
        if role=="a": a=box
        else: b=box
    return dict(row,**{k:rec[k] for k in ("role","crop","local_raw")},candidate=candidate,
                new_a=a,new_b=b,before=hit(row,row["pred_a"],row["pred_b"]),after=hit(row,a,b))


def joined(split,seed,weight=1.0):
    base=load_jsonl(original(split,seed))
    crops=load_jsonl(OUT/f"crop-{split}-s{seed}.jsonl")
    return [combine(r,c,weight) for r,c in zip(base,crops,strict=True)]
