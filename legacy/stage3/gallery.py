"""Make a self-contained comparison of direction probes and free generation."""

import argparse
import base64
import hashlib
import io
import json
import math
from pathlib import Path

from PIL import Image

from stage3.shared import BRANCHES as ARMS
from stage3.shared import KINDS, SEEDS, make_prefix
from task import flip_box, load_jsonl, score, valid_box, view


def load(sources, results):
    expected = {(s["id"], f): view(s, f) for s in sources for f in (False, True)}
    if len(expected) != len(sources) * 2:
        raise ValueError("Duplicate source ID")
    rows = {}
    for seed in SEEDS:
        for (i, f), gt in expected.items():
            a, b = gt["gt_a"], gt["gt_b"]
            rows[i, f, seed] = {
                "gold": gt["gold"],
                "clean": [a, b],
                "mirror": [flip_box(a), flip_box(b)],
                "swap": [b, a],
                "natural": None,
                "prefixes": {},
                "models": {arm: {} for arm in ARMS},
            }
        for arm in ARMS:
            suffix = f"{arm}-s{seed}.jsonl"
            for r in load_jsonl(results / ("free-" + suffix)):
                if r["mode"] != "grounded":
                    continue
                key = r["id"], r["flip"]
                gt, m = expected[key], rows[key[0], key[1], seed]
                outputs = m["models"][arm]
                if "free" in outputs or any(
                    r[k] != gt[k] for k in ("a", "b", "gt_a", "gt_b", "gold", "sha256")
                ):
                    raise ValueError(
                        f"Duplicate or mismatched free response {suffix} {key}"
                    )
                parsed = score(gt, "grounded", r["raw"])
                boxes = [parsed["pred_a"], parsed["pred_b"]]
                outputs["free"] = {
                    "boxes": boxes,
                    "answer": parsed["answer"],
                    "raw": r["raw"],
                    "iou": [parsed["iou_a"], parsed["iou_b"]],
                }
                if arm == "parent" and all(map(valid_box, boxes)):
                    m["natural"] = boxes
            for r in load_jsonl(results / ("probe-" + suffix)):
                key = r["id"], r["flip"], seed
                m = rows[key]
                outputs, kind = m["models"][arm], r["kind"]
                if kind not in KINDS or kind in outputs:
                    raise ValueError(
                        f"Unknown or duplicate probe {suffix} {key} {kind}"
                    )
                natural = m["natural"] or (None, None)
                cast = {
                    "id": r["id"],
                    "flip": r["flip"],
                    "pred_a": natural[0],
                    "pred_b": natural[1],
                }
                if m[kind] is None or r["prefix"] != make_prefix(
                    expected[key[:2]], kind, cast
                ):
                    raise ValueError(f"Mismatched prefix {suffix} {key} {kind}")
                m["prefixes"][kind] = r["prefix"]
                left, right = r["left"], r["right"]
                if not (math.isfinite(left) and math.isfinite(right)):
                    raise ValueError(f"Non-finite logit {suffix} {key}")
                answer = "left" if left > right else "right" if right > left else None
                outputs[kind] = {
                    "left": left,
                    "right": right,
                    "answer": answer,
                    "top": r.get("top_label"),
                }
            for i, f in expected:
                m = rows[i, f, seed]
                required = {"free", *(k for k in KINDS if m[k] is not None)}
                if not required.issubset(m["models"][arm]):
                    raise ValueError(f"Incomplete outputs {suffix} {(i, f)}")
    return rows


def select(rows):
    choices = {}
    for (i, f, seed), m in sorted(rows.items()):
        for kind in ("swap", "free"):
            clean, mixed = (
                m["models"][arm][kind]["answer"] for arm in ("clean", "mixed")
            )
            if clean and mixed and clean != mixed:
                key = kind, mixed == m["gold"], seed
                # Prefer a direction change that also changes the joint metric.
                winner = m["models"]["mixed" if key[1] else "clean"]["free"]
                secondary = kind == "free" and min(winner["iou"]) < 0.5
                choices.setdefault(key, []).append((secondary, i, f))
    # Give sparse categories first pick. If needed, reuse a source across conditions.
    seen, picks = set(), []
    for (kind, gain, seed), pool in sorted(
        choices.items(), key=lambda item: len(item[1])
    ):
        pool.sort()
        _, i, f = next((s for s in pool if s[1] not in seen), pool[0])
        seen.add(i)
        picks.append(
            {"id": i, "side": int(f), "seed": seed, "gain": gain, "kind": kind}
        )
    return sorted(picks, key=lambda x: (x["kind"] != "swap", not x["gain"], x["seed"]))


def photo(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Image hash mismatch at {path}")
    with Image.open(io.BytesIO(raw)) as im:
        for edge, quality in ((720, 87), (560, 82), (400, 75), (300, 65)):
            im.thumbnail((edge, edge))
            buf = io.BytesIO()
            im.convert("RGB").save(buf, "JPEG", quality=quality, optimize=True)
            if buf.tell() < 105_000:
                return (
                    "data:image/jpeg;base64,"
                    + base64.b64encode(buf.getvalue()).decode()
                )
    raise ValueError(f"Cannot compress {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("stage3/data/test.jsonl"))
    ap.add_argument("--images", type=Path, default=Path("stage3/data/images"))
    ap.add_argument("--results", type=Path, default=Path("stage3/results"))
    ap.add_argument("--out", type=Path, default=Path("stage3/results/cases.html"))
    args = ap.parse_args()
    sources = load_jsonl(args.data)
    rows = load(sources, args.results)
    picks = select(rows)
    if not picks:
        ap.error("No clean/mixed direction reversals in swap or free")
    cases = {}
    selected_ids = {p["id"] for p in picks}
    for src in sources:
        i = src["id"]
        if i in selected_ids:
            cases[i] = {
                "a": src["a"],
                "b": src["b"],
                "image": photo(args.images / f"{i}.jpg", src["sha256"]),
                "views": {s: [rows[i, False, s], rows[i, True, s]] for s in SEEDS},
            }
    data = json.dumps(
        {"cases": cases, "picks": picks},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    html = PAGE.replace("__DATA__", data.replace("<", r"\u003c"))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(html, encoding="utf-8")
    print(args.out, len(html.encode()), "bytes", picks)


PAGE = r"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>给定的框与画面冲突时，模型怎么回答？</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#162e3e;background:#f1f5f7;font:15px/1.55 system-ui,sans-serif}
main{max-width:1140px;margin:auto;padding:24px}h1{margin:2px 0;font-size:clamp(22px,3vw,31px)}
p,footer,small{color:#4b6375;margin:5px 0;font-size:14px}small{font-weight:700;color:#1765a0}
nav,.row,.tools,h2{display:flex;align-items:center;flex-wrap:wrap;gap:9px}
nav,.row,h2{justify-content:space-between}nav{margin:18px 0 12px}
select,button{background:white;color:#132e40;font:inherit;font-size:14px;padding:7px 10px;cursor:pointer;border:1px solid #b9c9d2;border-radius:7px;max-width:100%}
button:hover,select:hover{border-color:#1765a0}input{accent-color:#174d88}
section{padding:16px;border-radius:14px;background:white;border:1px solid #d9e2e6}
label{font-size:14px;cursor:pointer}.a,.b{display:inline-block;border-radius:4px;padding:0 6px;margin-right:6px}
.a{background:#5ce4ff}.b{background:#ffd563}
#panels{margin:15px 0;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}
h2{margin:0 0 9px;font-size:15px}h2 select{font-weight:600}article{min-width:0}
.scene{display:flex;justify-content:center;background:#192c3b;border-radius:8px;overflow:hidden}
.frame{display:flex;position:relative;max-width:100%}img{max-width:100%;height:auto;max-height:40vh}
.mirror img{transform:scaleX(-1)}
.box{position:absolute;border:2.5px solid var(--c);filter:drop-shadow(0 1px 1px #142236)}
.box i{position:absolute;top:-2px;left:-2px;background:var(--c);color:#132e40;font:bold 12px/16px system-ui;width:16px;text-align:center}
.alt{border-style:dashed}.alt i{top:auto;left:auto;bottom:-2px;right:-2px;background:#132e40;color:var(--c)}
.hidegt .gt,.hidealt .alt{display:none}
.metrics{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));font-size:13px;text-align:center;color:#4b6375;margin:11px 0;gap:4px}
.metrics b{display:block;font-size:16px;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
.ok{color:#057756}.fail{color:#b33a27}
.status{text-align:center;font-size:14px;padding:7px;background:#edf4fa;color:#234867;border-radius:5px}
details{font-size:13px;margin-top:8px;color:#4b6375}summary{cursor:pointer}
pre{white-space:pre-wrap;overflow-wrap:anywhere;color:#152a38;padding:10px;background:#f2f6f9;border-radius:6px}
footer{line-height:1.8;font-size:13px;margin-top:15px}
@media(max-width:760px){main{padding:14px 10px}section{padding:11px}#panels{grid-template-columns:1fr}.tools{gap:6px}nav{margin:10px 0}h2{gap:4px}h2 select{font-size:13px;padding:6px}}
</style><main>
<small>第三阶段　/　COCO val2017　/　方向判断</small>
<h1>给定的框与画面冲突时，模型怎么回答？</h1>
<p>干预时，先把指定坐标写入回答前缀，只比较模型接下来对 left 和 right 的分数。模型无法改框。自由生成时，模型自己输出框和方向。</p>
<nav><div class="tools"><select id="which" aria-label="选择案例"></select>
<button id="prev" aria-label="上一例">←</button><button id="next" aria-label="下一例">→</button></div>
<div class="tools"><select id="seed" aria-label="训练种子"><option value="42">种子 42</option><option value="123">种子 123</option></select>
<select id="side" aria-label="选择视图"><option>原图</option><option>水平镜像</option></select>
<button id="reset">恢复入选对照</button></div></nav>
<section>
<div class="row"><div class="tools"><strong><b class="a">A</b><span id="a"></span></strong>
<strong><b class="b">B</b><span id="b"></span></strong><strong id="gold"></strong></div>
<div class="tools"><label><input id="gt" checked type="checkbox">实线标注框</label>
<label><input id="alt" checked type="checkbox">虚线给定框或预测框</label></div></div>
<div id="panels"></div>
<p>方向按 A 的框中心相对 B 的框中心判断。对错以当前画面的标注为准。切换“框镜像”只翻转坐标，切换“水平镜像”则翻转整张图。</p>
</section>
<footer>parent 是继续训练前的模型。clean 用正确框，mixed 混用正确框和镜像框，GRPO 在同样的混合条件下采样方向并按奖励更新。“起点预测框”沿用同种子 parent 自由生成的坐标，缺框时该项不可用。<br>
分数为方向词的原始 logit，差值按左减右计算。平分记为未判，汇总时计错。自由生成的联合成功要求方向正确且两个框的 IoU 分别达到 0.50。<br>
案例按 clean 与 mixed 的方向判断是否反转筛选。每个种子分别从角色互换和自由生成中选取纠正与退步各至多一例，优先选择不同源图以及联合结果也发生改变的自由回答。入选标签只描述最初对照，无法据此推断总体效果。</footer>
</main>
<script id="payload" type="application/json">__DATA__</script>
<script>
const $=id=>document.getElementById(id), {cases,picks}=JSON.parse($('payload').textContent);
const names={parent:'parent',clean:'clean',mixed:'mixed',grpo:'GRPO'};
const kinds={swap:'给定框 · 角色互换',clean:'给定框 · 正确标注',mirror:'给定框 · 框镜像',natural:'给定框 · 起点预测框',free:'自由生成'};
const direction=x=>x==='left'?'左':x==='right'?'右':'未判';
function add(parent,tag,text='',cls=''){
 const el=document.createElement(tag);el.className=cls;el.textContent=text;parent.append(el);return el;
}
const current=()=>picks[$('which').selectedIndex];
for(const p of picks) $('which').add(new Option((p.kind==='swap'?'角色互换':'自由生成')+' · '+(p.gain?'纠正':'退步')+' / '+p.seed+' '+(p.side?'镜像':'原图')+' #'+p.id));
const controls=[0,1].map(i=>{
 const panel=add($('panels'),'article'), header=add(panel,'h2');
 function select(items,label){
  const menu=add(header,'select');
  menu.setAttribute('aria-label',label+(i+1));
  for(const [key,name] of Object.entries(items)) menu.add(new Option(name,key));
  menu.onchange=render;return menu;
 }
 return {arm:select(names,'模型 '),mode:select(kinds,'条件 '),body:add(panel,'div')};
});
function box(frame,p,key,cls){
 if(!p) return;
 const [x,y,r,b]=p, el=add(frame,'div','','box '+cls);
 Object.assign(el.style,{left:x/10+'%',top:y/10+'%',width:(r-x)/10+'%',height:(b-y)/10+'%'});
 el.style.setProperty('--c',key?'#ffd563':'#5ce4ff');add(el,'i',key?'B':'A');
}
function render(){
 const c=cases[current().id], flip=$('side').selectedIndex, m=c.views[$('seed').value][flip];
 $('panels').classList.toggle('mirror',!!flip);
 for(const k of ['a','b']) $(k).textContent=c[k];
 $('gold').textContent='画面真值 · A 在'+direction(m.gold);
 for(const {arm,mode,body} of controls){
  const kind=mode.value, s=m.models[arm.value][kind], free=kind==='free';
  body.replaceChildren();
  const frame=add(add(body,'div','','scene'),'div','','frame'), img=add(frame,'img');
  img.src=c.image;img.alt='COCO '+current().id+(flip?' 镜像':' 原图');
  m.clean.forEach((p,i)=>box(frame,p,i,'gt'));
  if(!s){add(body,'p','同种子 parent 未生成两个有效框，本视图未评估此条件。');continue}
  const boxes=free?s.boxes:m[kind], [a,b]=boxes;
  boxes.forEach((p,i)=>box(frame,p,i,'alt'));
  const dx=a&&b?a[0]+a[2]-b[0]-b[2]:null;
  const geom=dx==null?'缺框':dx===0?'同中心':dx<0?'左':'右';
  const metrics=add(body,'div','','metrics'), hit=s.answer===m.gold;
  function stat(label,value,cls=''){add(add(metrics,'div',label),'b',value,cls)}
  stat(free?'自由回答':'分数判断',direction(s.answer)+(hit?' ✓':' ×'),hit?'ok':'fail');
  stat(free?'预测框方向':'给定框方向',geom);
  if(free){
   s.iou.forEach((v,i)=>stat((i?'B':'A')+' IoU',boxes[i]?(v<.5&&v>=.4995?'<0.500':v.toFixed(3)):'—',v>=.5?'ok':'fail'));
   const joint=hit&&Math.min(...s.iou)>=.5;
   add(body,'div','模型自行定位并回答　'+(joint?'联合成功 ✓':'联合未达标 ×'),'status');
  }else{
   const delta=s.left-s.right;
   stat('左分数',Number(s.left.toPrecision(6)));stat('右分数',Number(s.right.toPrecision(6)));
   add(body,'div','左减右　'+(delta>0?'+':'')+Number(delta.toPrecision(5))+(delta===0?'　平分，未判':'　固定坐标，仅读取方向分数'),'status');
  }
  const details=add(body,'details');
  add(details,'summary',free?'查看模型原始回复':'查看实际给定的前缀');add(details,'pre',free?s.raw:m.prefixes[kind]);
  if(!free&&s.top!=null) add(details,'p','全词表得分最高的词元　'+JSON.stringify(s.top));
 }
}
function reset(){
 const p=current(); $('side').selectedIndex=p.side;$('seed').value=p.seed;
 controls[0].arm.value='clean';controls[1].arm.value='mixed';
 controls.forEach(c=>c.mode.value=p.kind);render();
}
$('which').onchange=$('reset').onclick=reset;$('side').onchange=$('seed').onchange=render;
for(const [key,step] of [['prev',-1],['next',1]]) $(key).onclick=()=>{
 $('which').selectedIndex=($('which').selectedIndex+step+picks.length)%picks.length;reset();
};
for(const k of ['gt','alt']) $(k).onchange=()=>$('panels').classList.toggle('hide'+k,!$(k).checked);
reset();
</script></html>
"""

if __name__ == "__main__":
    main()
