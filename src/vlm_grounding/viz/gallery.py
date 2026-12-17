"""Build a single offline HTML gallery from trusted local images and untrusted text."""

import base64
from collections.abc import Iterable, Mapping
from html import escape
from io import BytesIO
from typing import Any

from PIL import Image, ImageOps

from ..geometry import valid_box

_STYLE = """
:root { font: 16px/1.5 system-ui,sans-serif; color:#18343b; background:#f3f6f5 }
body { max-width: 90rem; margin: auto; padding: 1.5rem }
h1,h2 { line-height:1.2; margin:0; overflow-wrap:anywhere }
h2 { font-size:1.1rem }
header { display:flex; gap:1rem; align-items:center; flex-wrap:wrap; padding:1rem 0 }
input,select { font:inherit; color:inherit; padding:.45rem; max-width:100% }
main { display:grid; gap:1.25rem; grid-template-columns:repeat(auto-fill,minmax(min(100%,23rem),1fr)) }
article { padding:1rem; min-width:0; border:1px solid #d6e1df; border-radius:.6rem; background:white }
figure { margin:1rem 0; position:relative }
img { display:block; width:100%; height:auto }
svg { position:absolute; inset:0; width:100%; height:100% }
rect { vector-effect:non-scaling-stroke; fill:none; stroke-width:3; filter:drop-shadow(0 1px 1px #16313f) }
.gt { stroke:#4af3ce }
.pred { stroke:#ffb543; stroke-dasharray:7 4 }
.hide-gt .gt,.hide-pred .pred { display:none }
summary,label { cursor:pointer }
summary { color:#235c62 }
pre,p { white-space:pre-wrap; overflow-wrap:anywhere }
small,output { color:#496870 }
"""
_SCRIPT = """
const search = document.querySelector('input[type=search]');
const group = document.querySelector('select');
const cards = [...document.querySelectorAll('article')];
function update() {
  let visible = 0;
  for (const card of cards) {
    card.hidden = (group.value && group.value !== card.dataset.group) ||
      !card.textContent.toLowerCase().includes(search.value.trim().toLowerCase());
    if (!card.hidden) visible++;
  }
  document.querySelector('output').textContent = visible + ' of ' + cards.length + ' cases';
}
search.addEventListener('input',update);
group.addEventListener('change',update);
for (const box of document.querySelectorAll('input[type=checkbox]')) {
  box.addEventListener('change', () => document.body.classList.toggle('hide-'+box.value,!box.checked));
}
update();
"""


def _image(case: Mapping[str, Any]) -> str:
    with Image.open(case["image"]) as original:
        image = original.convert("RGB")
    if case.get("flip"):
        image = ImageOps.mirror(image)
    image.thumbnail((960, 960))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _card(case: Mapping[str, Any], group: str) -> str:
    rects = []
    labels = []
    for kind in ("gt", "pred"):
        for suffix in ("", "_a", "_b"):
            key = kind + suffix
            box = case.get(key)
            if not valid_box(box):
                continue
            x, y, r, b = box
            label = escape(f"{key} {box}")
            labels.append(label)
            rects.append(
                f'<rect class="{kind}" x="{x}" y="{y}" width="{r - x}" height="{b - y}">'
                f"<title>{label}</title></rect>"
            )
    heading = escape(str(case["id"]))
    prompt = escape(str(case.get("question", case.get("prompt", ""))))
    raw = escape(str(case.get("raw", "")))
    group = escape(group)
    return f"""<article data-group="{group}">
<small>{group}</small><h2>{heading}</h2><p>{prompt}</p>
<figure><img loading="lazy" alt="Case {heading}" src="{_image(case)}">
<svg viewBox="0 0 1000 1000" preserveAspectRatio="none">{"".join(rects)}</svg></figure>
<details><summary>Coordinates and model output</summary>
<pre>{"<br>".join(labels)}</pre><pre>{raw}</pre></details></article>"""


def render_gallery(cases: Iterable[Mapping[str, Any]], *, title: str = "Grounding cases") -> str:
    """Render id/image records with optional group, question, raw and normalized boxes.

    Use gt/pred or paired gt_a, gt_b, pred_a, pred_b. For flip=True, supply
    the original image and boxes already expressed in the mirrored view.
    """
    groups = set()
    cards = []
    for case in cases:
        group = str(case.get("group") or "Ungrouped")
        groups.add(group)
        cards.append(_card(case, group))
    options = "".join(f'<option value="{escape(g)}">{escape(g)}</option>' for g in sorted(groups))
    title = escape(title)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>{_STYLE}</style></head>
<body><h1>{title}</h1><header>
<input type="search" aria-label="Search cases" placeholder="Search cases">
<select aria-label="Filter by group"><option value="">All groups</option>{options}</select>
<label><input type="checkbox" checked value="gt"> Reference (solid teal)</label>
<label><input type="checkbox" checked value="pred"> Prediction (dashed amber)</label>
<output aria-live="polite">{len(cards)} cases</output></header>
<main>{"".join(cards)}</main><script>{_SCRIPT}</script></body></html>"""
