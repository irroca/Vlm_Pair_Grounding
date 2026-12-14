"""Render an offline inspection of actual and counterfactual selective localization."""

import argparse
import base64
import hashlib
import io
import json
import math
from pathlib import Path

from PIL import Image

from stage4.core import SEEDS, SIDE, decode, hit, restore, size, window
from task import iou, load_jsonl, relation, valid_box

LABELS = {
    "gain": "触发后挽回",
    "harm": "触发后误伤",
    "miss": "未触发的机会",
    "avoid": "未触发避开误伤",
    "same": "联合结果不变",
}


def category(r):
    if r["before"] == r["after"]:
        return "same"
    if r["selected"]:
        return "gain" if r["after"] else "harm"
    return "miss" if r["after"] else "avoid"


def project(box, crop, w, h):
    """Map a global 0–1000 box to the crop, leaving clipping to the viewport."""
    if box is None:
        return None
    x, y, right, bottom = crop
    return [
        (v * scale - 1000 * origin) / extent
        for v, scale, origin, extent in zip(
            box, (w, h) * 2, (x, y) * 2, (right - x, bottom - y) * 2, strict=True
        )
    ]


def verify(r):
    w, h, role = r["width"], r["height"], r["role"]
    a, b = r["pred_a"], r["pred_b"]
    u, v = r["new_a"], r["new_b"]
    if (role, r["crop"]) != window(a, b, w, h):
        raise ValueError("Mismatched role or crop window")
    if (b if role == "a" else a) != (v if role == "a" else u):
        raise ValueError("The unselected role changed")
    if r["gold"] != relation(r["gt_a"], r["gt_b"]) or r["gold"] is None:
        raise ValueError("Mismatched gold direction")
    if not math.isfinite(r["gate_px"]) or type(r["selected"]) is not bool:
        raise ValueError("Invalid routing data")
    shortest = min(size(r["pred_" + role], w, h))
    if r["selected"] != (shortest <= r["gate_px"]):
        raise ValueError("Mismatched short-side decision")
    if "local_raw" in r:
        mapped = restore(decode(r["local_raw"]), r["crop"], w, h)
        if r["candidate"] != (mapped if valid_box(mapped) else None):
            raise ValueError("Mismatched local-to-global projection")
    if r["candidate"] is None and (a, b) != (u, v):
        raise ValueError("Changed boxes without a valid candidate")
    old, candidate = r["pred_" + role], r["candidate"]
    if candidate is not None:
        mixed = (
            [0.25 * x + 0.75 * y for x, y in zip(old, candidate, strict=True)]
            if old is not None
            else candidate
        )
        if not valid_box(candidate) or r["new_" + role] != mixed:
            raise ValueError("Mismatched fused box")
    before, after = hit(r, a, b), hit(r, u, v)
    if (r["before"], r["after"], r["decision"]) != (
        before,
        after,
        after if r["selected"] else before,
    ):
        raise ValueError("Mismatched geometric outcome or final decision")


def choose(results):
    buckets = {}
    for seed in SEEDS:
        seen = set()
        for r in load_jsonl(results / f"decisions-test-s{seed}.jsonl"):
            key = r["id"], r["flip"]
            if key in seen:
                raise ValueError(f"Duplicate view {seed} {key}")
            seen.add(key)
            try:
                verify(r)
            except ValueError as err:
                raise ValueError(f"Seed {seed}, view {key}: {err}") from err
            buckets.setdefault((category(r), seed), []).append(r)
    chosen, used = {}, set()
    for key, group in sorted(buckets.items(), key=lambda pair: len(pair[1])):
        group.sort(key=lambda r: (not r["selected"], r["id"], r["flip"]))
        entry = next((r for r in group if r["id"] not in used), group[0])
        chosen[key] = entry
        used.add(entry["id"])
    return [
        (seed, chosen[k, seed]) for k in LABELS for seed in SEEDS if (k, seed) in chosen
    ]


def jpeg(im, limit):
    for quality in (87, 78, 66, 52, 38):
        out = io.BytesIO()
        im.save(out, "JPEG", quality=quality, optimize=True)
        if out.tell() <= limit:
            break
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode()


def example(seed, r, images):
    w, h = r["width"], r["height"]
    raw = (images / f"{r['id']}.jpg").read_bytes()
    if hashlib.sha256(raw).hexdigest() != r["sha256"]:
        raise ValueError(f"Image hash mismatch for {r['id']}")
    with Image.open(io.BytesIO(raw)) as src:
        if src.size != (w, h):
            raise ValueError(f"Image dimensions mismatch for {r['id']}")
        im = src.convert("RGB")
    if r["flip"]:
        im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    crop = r["crop"]
    enlarged = im.crop(crop).resize((SIDE, SIDE), Image.Resampling.BICUBIC)
    role = r["role"]
    local = (
        decode(r["local_raw"])
        if "local_raw" in r
        else project(r["candidate"], crop, w, h)
    )
    panels = []
    for prefix, key in (("pred", "before"), ("new", "after")):
        a, b = (r[f"{prefix}_{k}"] for k in "ab")
        panels.append(
            {
                "a": a,
                "b": b,
                "direction": relation(a, b),
                "ok": r[key],
                "iou": [iou(a, r["gt_a"]), iou(b, r["gt_b"])],
            }
        )
    keys = (
        "id",
        "flip",
        "a",
        "b",
        "gt_a",
        "gt_b",
        "gold",
        "role",
        "selected",
        "gate_px",
        "decision",
        "crop",
        "candidate",
    )
    return {
        **{k: r[k] for k in keys},
        "group": category(r),
        "seed": seed,
        "panels": panels,
        "photo": jpeg(im, 72500),
        "zoom": jpeg(enlarged, 34000),
        "window": [v * 1000 / scale for v, scale in zip(crop, (w, h) * 2, strict=True)],
        "short": [min(size(r["pred_" + k], w, h)) for k in "ab"],
        "mapped_iou": iou(r["candidate"], r["gt_" + role]),
        "local": local if r["candidate"] is not None else None,
        "old": project(r["pred_" + role], crop, w, h),
        "truth": project(r["gt_" + role], crop, w, h),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images", type=Path, default=Path("stage4/data/images"))
    ap.add_argument("--results", type=Path, default=Path("stage4/results"))
    ap.add_argument("--out", type=Path, default=Path("stage4/results/cases.html"))
    args = ap.parse_args()
    cases = [example(s, r, args.images) for s, r in choose(args.results)]
    if not cases:
        ap.error("No decision records")
    payload = json.dumps(
        {"cases": cases, "labels": LABELS, "side": SIDE},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    html = PAGE.replace("__PAYLOAD__", payload.replace("<", r"\u003c"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(
        args.out,
        len(html.encode()),
        "bytes",
        [(c["group"], c["seed"], c["id"]) for c in cases],
    )


PAGE = r"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>选择性重定位 · 案例复盘</title>
<style>
:root{--ink:#122b42;--soft:#50677a;--line:#d8e1e7;--a:#59efed;--b:#ffca51;--crop:#f682bd}
*{box-sizing:border-box}
body{font:15px/1.55 system-ui,sans-serif;background:#f2f5f8;color:var(--ink);margin:0;font-variant-numeric:tabular-nums}
main{max-width:1290px;margin:auto;padding:26px}
h1{font-size:clamp(23px,3vw,32px);margin:2px 0;letter-spacing:-.02em}small{font-weight:700;color:#125981}
p,footer,summary{font-size:14px;color:var(--soft);margin:4px 0}
nav,header,section,.tools,.title,.verdict{display:flex;align-items:center;gap:11px;flex-wrap:wrap}
nav,header,section,.title,.verdict{justify-content:space-between}nav{margin:18px 0 13px}
button,select{font:inherit;font-size:14px;padding:7px 11px;background:white;color:var(--ink);border:1px solid #b9c8d3;border-radius:7px;cursor:pointer;max-width:100%}
button:hover,select:hover{border-color:#165886}input{accent-color:#185783}
label{font-size:14px;cursor:pointer;white-space:nowrap}input{margin:0 5px 0 0}
article{border:1px solid var(--line);background:#fff;border-radius:14px;padding:17px}
.a,.b{display:inline-block;padding:0 6px;margin-right:5px;border-radius:4px}
.a{background:var(--a)}.b{background:var(--b)}
.dot{display:inline-block;width:13px;height:13px;border:3px solid var(--crop);vertical-align:-2px;margin-right:5px}
#panels{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:15px;margin:15px 0}
.title{padding:9px 0;border-top:1px solid var(--line);font-size:15px;gap:4px}
.title span{font-size:13px;color:var(--soft)}
.scene{height:clamp(265px,38vh,415px);border-radius:8px;overflow:hidden;display:flex;align-items:center;justify-content:center;background:#172c3c}
.frame{display:flex;position:relative;max-width:100%;overflow:hidden}
img{display:block;max-width:100%;height:auto;max-height:clamp(265px,38vh,415px)}
.box{position:absolute;border:2.4px solid var(--color);filter:drop-shadow(0 1px 1px #12283a)}
.box i{position:absolute;background:var(--color);font:bold 12px/16px system-ui;padding:0 3px;min-width:16px;text-align:center;top:-2px;left:-2px;white-space:nowrap}
.gt,.old{border-style:dashed}.gt{--color:#fff}
.gt i,.old i{top:auto;left:auto;bottom:-2px;right:-2px;background:#132534;color:var(--color)}
.window{--color:var(--crop);box-shadow:0 0 0 900px #0316214a;border-width:2px;filter:none}
.window i{top:auto;bottom:-2px;left:-2px}
.hide-gt .gt,.hide-window .window,.hide-pred .pred,.hide-pred .old{display:none}
.metrics{display:grid;grid-template-columns:repeat(3,1fr);margin:10px 0;text-align:center;font-size:13px;color:var(--soft)}
.metrics b{font-size:16px;display:block}.ok{color:#00704f}.fail{color:#ae3724}
.status{text-align:center;padding-top:6px;font-size:14px;border-top:1px solid var(--line)}
.verdict{background:#edf4fd;color:#174673;border-radius:9px;padding:10px 13px;font-size:14px}
.verdict b{font-size:16px}
details{margin-top:10px}summary{cursor:pointer}pre{background:#f2f6f8;white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px;line-height:1.8;padding:12px}
footer{font-size:13px;margin-top:13px;line-height:1.8}
@media(max-width:880px){main{padding:16px 11px}article{padding:12px}#panels{grid-template-columns:1fr;gap:20px}nav,.tools{gap:7px}.title{font-size:16px}button,select{padding:7px}label{font-size:13px}}
</style>
<main>
<header><div>
<small>第四阶段　/　选择性重定位</small>
<h1>放大局部能修正小目标框吗？</h1>
<p>先比较两个预测框在原图上的短边，选出短边更短的目标。若该短边不超过阈值，就追加一次局部推理。</p>
</div></header>
<nav><div class="tools"><select id="which" aria-label="选择案例"></select>
<button id="prev" aria-label="上一例">←</button><button id="next" aria-label="下一例">→</button></div>
<div class="tools">
<label><input type="checkbox" id="gt" checked>白色虚线标注框</label>
<label><input type="checkbox" id="pred" checked>预测框</label>
<label><input type="checkbox" id="window" checked><i class="dot"></i>裁剪窗口</label>
</div></nav>
<article>
<section><div class="tools"><strong><b class="a">A</b><span id="a"></span></strong>
<strong><b class="b">B</b><span id="b"></span></strong><strong id="gold"></strong></div>
<div class="tools"><span id="route"></span><span id="score"></span></div></section>
<div id="panels"></div>
<div class="verdict" aria-live="polite"><b id="result"></b><span id="explain"></span></div>
<details><summary>查看裁剪窗口、框坐标和策略选择</summary><pre id="info"></pre></details>
</article>
<footer>以 A 的框中心相对 B 的水平位置判方向。两框 IoU 分别达到 0.50 且按框算出的方向正确，才算几何联合成功。更新目标的坐标按 25% 首轮框和 75% 映回整图的候选框融合。<br>
为检验未触发的机会，离线对所有视图都做了局部推理。未触发时，后两图仅展示假设重定位的结果，策略实际保留首轮输出。标注框仅供复核。<br>
按是否触发和成败变化选例，每类每个种子至多一个视图，优先展示不同源图。案例不代表各类在测试集中的占比。</footer>
</main>
<script id="data" type="application/json">__PAYLOAD__</script>
<script>
const $=id=>document.getElementById(id), {cases,labels,side}=JSON.parse($('data').textContent);
const direction=d=>d==='left'?'左':d==='right'?'右':'未判';
const ok=b=>b?'成功 ✓':'失败 ×', cls=b=>b?'ok':'fail';
const fmt=x=>x==null?'—':x<.5&&x>=.4995?'<0.500':x.toFixed(3);
const coords=x=>x?'['+x.map(n=>+n.toFixed(2)).join(', ')+']':'无有效框';
function add(parent,tag,text='',name=''){
 const el=document.createElement(tag);el.textContent=text;el.className=name;parent.append(el);return el;
}
for(const c of cases) $('which').add(new Option(labels[c.group]+' · 种子 '+c.seed+' / '+(c.flip?'镜像':'原图')+' #'+c.id));
function draw(frame,p,label,style,role){
 if(!p)return;
 const [x,y,right,bottom]=p, el=add(frame,'div','','box '+style);
 Object.assign(el.style,{left:x/10+'%',top:y/10+'%',width:(right-x)/10+'%',height:(bottom-y)/10+'%'});
 if(role)el.style.setProperty('--color','var(--'+role+')');
 if(label)add(el,'i',label);
}
function panel(title,note,src){
 const part=add($('panels'),'div'), header=add(part,'div','','title');
 add(header,'strong',title);add(header,'span',note);
 const frame=add(add(part,'div','','scene'),'div','','frame');
 const img=add(frame,'img');img.alt=title;img.src=src;
 const metrics=add(part,'div','','metrics'), status=add(part,'div','','status');
 function stat(label,text,style=''){add(add(metrics,'div',label),'b',text,style)}
 return {frame,stat,status};
}
function full(c,index){
 const p=c.panels[index], name=index?(c.selected?'③ 融合后整图':'③ 假设融合后'):'① 首轮整图';
 const {frame,stat,status}=panel(name,index?(c.candidate?'更新目标 '+c.role.toUpperCase():'保留原框'):'短边更短 · '+c.role.toUpperCase(),c.photo);
 if(!index)draw(frame,c.window,'裁剪','window');
 for(const k of ['a','b'])draw(frame,p[k],k.toUpperCase(),'pred',k);
 for(const k of ['a','b'])draw(frame,c['gt_'+k],k.toUpperCase(),'gt');
 for(const [i,k] of ['a','b'].entries())stat(k.toUpperCase()+' IoU',p[k]?fmt(p.iou[i]):'—',cls(p.iou[i]>=.50));
 stat('按框算方向',direction(p.direction),cls(p.direction===c.gold));
 add(status,'strong','几何联合'+ok(p.ok),cls(p.ok));
}
function local(c){
 const role=c.role, k=role.toUpperCase(), idx=role==='a'?0:1;
 const {frame,stat,status}=panel(c.selected?'② 局部重定位':'② 假设局部重定位',k+' · '+side+' × '+side,c.zoom);
 draw(frame,c.old,'原','old',role);draw(frame,c.local,'新','pred',role);draw(frame,c.truth,'','gt');
 const [x,y,r,b]=c.crop;
 stat('窗口像素',(r-x)+'×'+(b-y));
 stat('原框 IoU',c.old?fmt(c.panels[0].iou[idx]):'—');
 stat('候选 IoU',c.candidate?fmt(c.mapped_iou):'—');
 status.textContent=c.candidate?(c.old?'彩色虚线为原框，实线为局部候选框':'缺少首轮框，实线为局部候选框'):'局部输出无有效候选，保留原框';
}
function render(){
 const c=cases[$('which').selectedIndex], k=c.role, role=k.toUpperCase(), final=c.panels[Number(c.selected)];
 $('a').textContent=c.a;$('b').textContent=c.b;$('gold').textContent='真值 · A 在'+direction(c.gold);
 $('route').textContent=(c.selected?'已触发':'未触发')+' · 目标 '+role;
 const short=Math.min(...c.short), gate=c.gate_px;
 $('score').textContent='短边 '+Number(short.toFixed(4))+' px '+(c.selected?'≤':'>')+' 阈值 '+Number(gate.toFixed(4))+' px';
 $('panels').replaceChildren();full(c,0);local(c);full(c,1);
 $('result').textContent='策略最终结果　A 在'+direction(final.direction)+'　几何联合'+ok(c.decision);
 if(!final.direction)$('result').textContent='策略最终结果　方向未判　几何联合'+ok(c.decision);

 $('explain').textContent=c.selected?(c.candidate?(c.old?'使用融合框，原框占 25%，局部候选占 75%。':'首轮缺框，采用映回整图的局部候选。'):'候选无效，保留首轮框。'):'策略保留首轮结果。后两幅图仅供离线复核。';
 $('info').textContent=[
  '首轮框的像素短边　A '+c.short[0].toFixed(1)+' px　B '+c.short[1].toFixed(1)+' px',
  '裁剪窗口（当前视图像素）　'+coords(c.crop),
  '首轮 '+role+' 框（整图）　'+coords(c.panels[0][k]),
  '局部 '+role+' 候选（裁剪图）　'+coords(c.local),
  '局部候选映回整图　'+coords(c.candidate),
  (c.selected?'重定位后':'假设重定位后')+'的 '+role+' 框　'+coords(c.panels[1][k]),
  '策略最终采用的 '+role+' 框　'+coords(final[k]),
  '标注 '+role+' 框　'+coords(c['gt_'+k]),
  '窗口以像素为单位，其余各轴均按所在图像的宽高独立归一化到 0–1000。候选 IoU 在整图上计算。'
 ].join('\n');
}
$('which').onchange=render;
for(const [key,n] of [['prev',-1],['next',1]]) $(key).onclick=()=>{
 $('which').selectedIndex=($('which').selectedIndex+n+cases.length)%cases.length;render();
};
for(const k of ['gt','pred','window']) $(k).onchange=()=>$('panels').classList.toggle('hide-'+k,!$(k).checked);
render();
</script></html>
"""

if __name__ == "__main__":
    main()
