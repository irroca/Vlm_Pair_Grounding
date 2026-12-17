"""Build a portable, offline comparison of original and mirrored VLM predictions."""

import argparse
import base64
import io
import json
import math
from collections import defaultdict
from pathlib import Path

try:
    from PIL import Image
except ImportError:  # Original JPEGs also work without Pillow.
    Image = None


GROUPS = {
    "conflict": ("按框算对，回答错", "至少一侧的预测框中心给出了正确方向，但模型回答了反方向。"),
    "weak": ("回答对，框未达标", "至少一侧的回答正确，但有目标缺框或 IoU 低于 0.50。"),
    "miss": ("定位和回答都失误", "至少一侧的回答错误，且两个目标中有一个或两个定位未达标。"),
    "format": ("回答无法解析", "至少一侧没有可识别的方向回答。可展开查看原始输出。"),
    "other": ("其他方向错误", "两个目标框均达标，仍可能因中心相近或回答与框不一致而判错方向。"),
    "pass": ("两侧都答对且框达标", "原图和镜像的回答均正确，四个目标框的 IoU 均达到 0.50。"),
}


def score(row, name):
    x = row.get("iou_" + name)
    return float(x) if x is not None and math.isfinite(float(x)) else 0.0


def aligned(row):
    return all(row.get("pred_" + key) and score(row, key) >= 0.5 for key in "ab")


def classify(pair):
    for row in pair:
        if (row.get("geom") == row["gold"] and row.get("answer") in ("left", "right")
                and row["answer"] != row["gold"]):
            return "conflict"
    if any(row.get("answer") not in ("left", "right") for row in pair):
        return "format"
    if any(row["answer"] == row["gold"] and not aligned(row) for row in pair):
        return "weak"
    if any(row["answer"] != row["gold"] and not aligned(row) for row in pair):
        return "miss"
    if any(row["answer"] != row["gold"] for row in pair):
        return "other"
    return "pass"


def thumbnail(path):
    if Image is None:
        raw = path.read_bytes()
    else:
        with Image.open(path) as im:
            im.thumbnail((960, 720))
            out = io.BytesIO()
            im.convert("RGB").save(out, "JPEG", quality=87, optimize=True)
            raw = out.getvalue()
    return "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")


def examples(source, images, per_group):
    records = defaultdict(dict)
    with source.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            r = json.loads(line)
            if r["mode"] not in ("grounded", "direct", "blind"):
                continue
            key = (r["mode"], bool(r["flip"]))
            bucket = records[int(r["id"])]
            if key in bucket:
                raise ValueError(f"Duplicate image/mode/flip at line {line_number}")
            bucket[key] = r

    grouped = defaultdict(list)
    for image_id, bucket in sorted(records.items()):
        if not all(("grounded", flip) in bucket for flip in (False, True)):
            continue
        pair = [bucket["grounded", flip] for flip in (False, True)]
        if (pair[0]["gold"] == pair[1]["gold"]
                or any(pair[0][k] != pair[1][k] for k in ("a", "b"))):
            raise ValueError(f"Invalid mirror pair for image {image_id}")
        group = classify(pair)
        if len(grouped[group]) >= per_group:
            continue
        views = []
        for flip, r in enumerate(pair):
            view = {k: r.get(k) for k in (
                "gt_a", "gt_b", "pred_a", "pred_b", "gold", "answer", "geom", "raw"
            )}
            for k in "ab":
                view["iou_" + k] = score(r, k) if r.get("pred_" + k) else None
            for mode in ("direct", "blind"):
                view[mode] = bucket.get((mode, bool(flip)), {}).get("answer")
            views.append(view)
        grouped[group].append(dict(id=image_id, a=pair[0]["a"], b=pair[0]["b"],
                                   group=group, views=views,
                                   image=thumbnail(images / f"{image_id}.jpg")))
    return [case for group in GROUPS for case in grouped[group]]


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>图像翻转与空间定位 · 成对案例</title>
<style>
:root{color-scheme:light;--ink:#18283b;--soft:#51667a;--line:#d6e0e7;--blue:#1457ae;
 --a:#68ecff;--b:#ffcf57;--good:#007553;--bad:#ae3622}
*{box-sizing:border-box}
body{margin:0;background:#f3f6f8;color:var(--ink);font:15px/1.55 system-ui,"PingFang SC",sans-serif}
main{max-width:1160px;margin:auto;padding:28px 28px 36px}
header,nav,.row,.legend,.tools,.counter,.note,.iou{display:flex;align-items:center;flex-wrap:wrap;gap:10px}
header,nav,.row{justify-content:space-between}
header{align-items:flex-end;margin-bottom:20px}
h1{font-size:clamp(23px,3vw,33px);line-height:1.35;margin:2px 0 7px;letter-spacing:-.03em}
p{margin:0;color:var(--soft);font-size:14px}
.small,footer{font-size:13px;color:var(--soft)}
.eyebrow{font-size:11px;letter-spacing:.16em;color:var(--blue);font-weight:750}
nav{border-top:1px solid var(--line);padding:14px 0}
button,select{font:inherit;font-size:14px;background:white;border:1px solid #bdccd9;color:var(--ink);border-radius:8px;padding:7px 12px;cursor:pointer}
button:hover,select:hover{border-color:var(--blue)}
button:disabled{opacity:.45;cursor:default}
button:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid #4088ea;outline-offset:2px}
#position{font-size:14px;min-width:54px;text-align:center;font-variant-numeric:tabular-nums}
.panel{background:white;border-radius:16px;border:1px solid var(--line);padding:18px;box-shadow:0 4px 16px #233a5006}
.row{margin-bottom:14px}
.legend{gap:14px}
.legend label{display:flex;align-items:center;gap:6px;cursor:pointer;font-size:14px}
input{accent-color:var(--blue);margin:0;width:16px;height:16px}
.line{width:26px;border-top:3px solid #364960}
.dash{border-top-style:dashed}
#objects{display:flex;flex-wrap:wrap;gap:10px;align-items:center;font-size:17px}
.badge{display:inline-flex;align-items:center;justify-content:center;font-size:14px;color:#0e2434;width:24px;height:24px;border-radius:6px;margin-right:6px;font-weight:800}
.a{background:var(--a)}.b{background:var(--b)}
#source{color:var(--soft);font:13px ui-monospace,monospace}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}
.gap{font-size:13px;text-align:center;color:var(--soft);margin:8px 0;font-variant-numeric:tabular-nums}
.caption{display:flex;justify-content:space-between;align-items:center;padding:0 0 7px}
.scene{background:#18283b;display:flex;justify-content:center;align-items:center;border-radius:10px;overflow:hidden}
.canvas{position:relative;display:inline-flex;max-width:100%}
img{max-width:100%;width:auto;height:auto;max-height:clamp(280px,44vh,540px);display:block}
.mirrored img{transform:scaleX(-1)}
.box{position:absolute;border:2.5px solid var(--color);box-shadow:0 0 0 1px #10182566,inset 0 0 0 1px #10182566;pointer-events:none}
.pred{border-style:dashed;filter:drop-shadow(0 1px 1px #111)}
.tag{position:absolute;background:var(--color);color:#142536;line-height:17px;min-width:17px;text-align:center;font-size:12px;font-weight:800;border-radius:3px;box-shadow:0 0 0 1px #14253688}
.gt .tag{left:-2px;top:-2px}
.pred .tag{right:-2px;bottom:-2px;background:#122235;color:var(--color)}
.hide-gt .gt,.hide-pred .pred{display:none}
.iou{font-variant-numeric:tabular-nums;font-size:13px;gap:12px}
.good{color:var(--good)}.bad{color:var(--bad)}.na{color:var(--soft)}
.answers{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));text-align:center;margin:12px 0 10px;gap:4px}
.answers div{border-right:1px solid var(--line)}
.answers div:last-child{border:0}
.answers span{display:block;font-size:13px;color:var(--soft)}
.answers b{display:block;font-size:17px;margin-top:2px}
details{font-size:13px;color:var(--soft);border-top:1px solid #e6edf2;padding-top:9px}
summary{cursor:pointer}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6f9;padding:10px;border-radius:6px;color:var(--ink)}
.note{margin:16px 0 0;background:#edf4ff;color:#174780;padding:10px 14px;border-radius:8px;font-size:14px}
.note b{white-space:nowrap}
footer{margin-top:15px;line-height:1.9}
@media(max-width:760px){
 main{padding:16px 12px}.panel{padding:12px}.grid{grid-template-columns:1fr;gap:18px}
 .legend{gap:10px}.legend label,.answers span{font-size:12px}.line{width:18px}
 #objects{font-size:15px}.answers b{font-size:15px}.answers{gap:0}
 .counter{margin-left:auto}.tools{width:100%}select{max-width:100%}
}
</style>
<main>
<header>
<div><div class="eyebrow">VLM &nbsp; / &nbsp; SPATIAL GROUNDING</div>
<h1>图片翻转后，答案跟着变了吗？</h1>
<p>比较 A 和 B 的框中心，判断 A 在 B 的左侧还是右侧。镜像只改变画面，提问保持相同。</p></div>
<span class="small">按 ← → 键切换案例</span>
</header>
<nav aria-label="选择案例">
<div class="tools"><label for="filter">筛选</label><select id="filter"></select></div>
<div class="counter"><button id="prev">← 上一组</button><span id="position" aria-live="polite"></span><button id="next">下一组 →</button></div>
</nav>
<section class="panel">
 <div class="row">
  <div id="objects"><strong><span class="badge a">A</span><span id="a"></span></strong>
  <strong><span class="badge b">B</span><span id="b"></span></strong><span id="source"></span></div>
  <div class="legend">
   <label><input type="checkbox" checked id="gt"><span class="line"></span>标注框</label>
   <label><input type="checkbox" checked id="pred"><span class="line dash"></span>预测框</label>
  </div>
 </div>
 <div class="grid" id="pair"></div>
 <div class="note"><b id="group"></b><span id="reason"></span></div>
</section>
<footer>
“直接答”只要求给出方向，“无图答”移除视觉输入，“带框答”要求同时输出定位框和方向，“按框算”直接比较预测框的横向中心。<br>
中心差为 A 的横向中心减去 B 的横向中心，以图宽为单位。负值表示 A 在左，正值表示 A 在右。IoU 衡量预测框与标注框的重叠程度，达到 0.50 计为达标。<br>横线表示缺失或无法解析。筛选数量仅统计本页选取的图对，不代表全量分布。每对仅归入一个类别。
</footer>
</main>
<template id="view">
 <article>
  <div class="caption"><strong></strong><div class="iou"></div></div>
  <div class="scene"><div class="canvas"><img alt=""></div></div>
  <div class="gap"></div>
  <div class="answers"></div>
  <details><summary>查看带框回答原文</summary><pre></pre></details>
 </article>
</template>
<script id="data" type="application/json">__PAYLOAD__</script>
<script>
const $ = (id) => document.getElementById(id);
const {cases, groups} = JSON.parse($('data').textContent);
const direction = x => x === 'left' ? '左' : x === 'right' ? '右' : '—';
let items = cases, index = 0;
$('filter').add(new Option('全部案例（'+cases.length+'）', 'all'));
for (const [key,[title]] of Object.entries(groups)){
 const count = cases.filter(s => s.group === key).length;
 if(count) $('filter').add(new Option(title+'（'+count+'）', key));
}
function append(parent, tag, text, cls=''){
 const el=document.createElement(tag);
 el.className=cls; el.textContent=text; parent.append(el); return el;
}
function frame(canvas, coords, kind, name){
 if(!Array.isArray(coords) || coords.length!==4 ||
     !coords.every(v=>Number.isFinite(v) && v>=0 && v<=1000)) return;
 const [x,y,r,b]=coords;
 if(r<=x || b<=y) return;
 const el=append(canvas,'div','','box '+kind);
 Object.assign(el.style,{left:x/10+'%',top:y/10+'%',width:(r-x)/10+'%',height:(b-y)/10+'%'});
 el.style.setProperty('--color','var(--'+name+')');
 append(el,'span',name.toUpperCase(),'tag');
}
function gap(view, kind) {
 const a=view[kind+'_a'],b=view[kind+'_b'];
 if(!a || !b) return '—';
 const value=(a[0]+a[2]-b[0]-b[2])/20;
 return (value>0?'+':'')+value.toFixed(2)+'%';
}
function render(item, view, flip) {
 const panel=$('view').content.firstElementChild.cloneNode(true);
 const name=flip?'水平镜像':'原图';
 panel.querySelector('strong').textContent=name;
 const img=panel.querySelector('img');
 img.alt=name+'，目标 A 为 '+item.a+'，目标 B 为 '+item.b;
 img.src=item.image;
 if(flip) panel.classList.add('mirrored');
 for(const key of ['a','b']){
  const val=view['iou_'+key];
  append(panel.querySelector('.iou'),'span',key.toUpperCase()+' IoU '+(val==null?'—':val.toFixed(3)),
   val==null?'na':val>=.50?'good':'bad');
  for(const kind of ['gt','pred']) frame(panel.querySelector('.canvas'),view[kind+'_'+key],kind,key);
 }
 panel.querySelector('.gap').textContent='中心差 · 标注 '+gap(view,'gt')+'　预测 '+gap(view,'pred');
 for(const [key,label] of [['gold','真值'],['direct','直接答'],['blind','无图答'],['answer','带框答'],['geom','按框算']]){
  const cell=append(panel.querySelector('.answers'),'div','');
  append(cell,'span',label);
  const value=direction(view[key]);
  const status=key==='gold'||value==='—'?'':view[key]===view.gold?'good':'bad';
  append(cell,'b',value+(status==='good'?' ✓':status==='bad'?' ×':''),status);
 }
 panel.querySelector('pre').textContent=view.raw || '（空）';
 $('pair').append(panel);
}
function show(delta=0){
 index=(index+delta+items.length)%items.length;
 const item=items[index];
 $('position').textContent=(index+1)+' / '+items.length;
 $('source').textContent='COCO #'+item.id;
 for(const key of ['a','b']) $(key).textContent=item[key];
 [$('group').textContent,$('reason').textContent]=groups[item.group];
 $('pair').replaceChildren();
 item.views.forEach((view,i)=>render(item,view,i));
 $('prev').disabled=$('next').disabled=items.length<2;
}
$('filter').onchange=()=>{
 const key=$('filter').value;
 items=cases.filter(s=>key==='all'||s.group===key);
 index=0; show();
};
for(const k of ['gt','pred']) $(k).onchange=()=>$('pair').classList.toggle('hide-'+k,!$(k).checked);
$('prev').onclick=()=>show(-1); $('next').onclick=()=>show(1);
document.addEventListener('keydown',e=>{
 if(['SELECT','INPUT'].includes(e.target.tagName)||e.altKey||e.ctrlKey||e.metaKey) return;
 if(e.key==='ArrowRight') show(1);
 if(e.key==='ArrowLeft') show(-1);
});
show();
</script>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-group", type=int, default=3, help="Pairs per category, ordered by COCO ID")
    args = parser.parse_args()
    cases = examples(args.input, args.images, args.per_group)
    if not cases:
        parser.error("No complete grounded original/mirror pairs found")
    payload = json.dumps(dict(cases=cases, groups=GROUPS), ensure_ascii=False, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(PAGE.replace("__PAYLOAD__", payload.replace("<", r"\u003c")), encoding="utf-8")
    print(f"{len(cases)} pairs, {args.output.stat().st_size/1024:.0f} KiB -> {args.output}")


if __name__ == "__main__":
    main()
