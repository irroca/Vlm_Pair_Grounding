"""Select counterexamples and improvements from paired holdout views for offline review."""

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path

from PIL import Image

from stage2.routing import escalate
from task import load_jsonl, score, view

FILES = {"lo": "sft96", "mid": "sft224", "hi": "sft384", "w1": "w1-s42", "w16": "w16-s42"}


def predictions(sources, results):
    views = {(r["id"], f): view(r, f) for r in sources for f in (False, True)}
    if len(views) != 2 * len(sources):
        raise ValueError("Repeated source ID")
    rows = {key: {} for key in views}
    for model, suffix in FILES.items():
        for r in load_jsonl(results / f"hold-{suffix}.jsonl"):
            if r["mode"] != "grounded":
                continue
            key = (r["id"], r["flip"])
            expected = views[key]
            if model in rows[key] or any(
                r[k] != expected[k] for k in ("a", "b", "gt_a", "gt_b", "sha256", "gold")
            ):
                raise ValueError(f"Duplicate or mismatched view {suffix} {key}")
            s = score(expected, "grounded", r["raw"])
            hit = min(s["iou_a"], s["iou_b"]) >= 0.5
            rows[key][model] = dict(
                a=s["pred_a"], b=s["pred_b"], ia=s["iou_a"], ib=s["iou_b"],
                answer=s["answer"], geom=s["geom"], tokens=r["visual_tokens"],
                joint=hit and s["answer"] == s["gold"], geo=hit and s["geom"] == s["gold"],
            )
            if model == "lo":
                rows[key]["rerun"] = escalate(dict(s, visual_tokens=r["visual_tokens"]))
        if any(model not in methods for methods in rows.values()):
            raise ValueError(f"Missing holdout output in {suffix}")
    for key, methods in rows.items():
        gt = views[key]
        methods.update(a=gt["gt_a"], b=gt["gt_b"], gold=gt["gold"])
    return rows


def select(rows):
    # One source per slot. Prefer an answer change alongside a joint success change.
    buckets = [[] for _ in range(4)]
    for (image_id, flip), m in sorted(rows.items()):
        if m["w1"]["joint"] != m["w16"]["joint"]:
            same = m["w1"]["answer"] == m["w16"]["answer"]
            buckets[int(m["w1"]["joint"])].append((same, image_id, flip))
        if m["rerun"] and m["lo"]["geo"] != m["hi"]["geo"]:
            buckets[2 + int(m["lo"]["geo"])].append((False, image_id, flip))
    seen, selected = set(), []
    for group, candidates in enumerate(buckets):
        n = 0
        for _, image_id, flip in sorted(candidates):
            if image_id not in seen:
                selected.append((group, image_id, flip))
                seen.add(image_id)
                n += 1
                if n == 2:
                    break
    return selected


def photo(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Image hash mismatch at {path}")
    with Image.open(io.BytesIO(raw)) as im:
        for size in (700, 540, 380):
            im.thumbnail((size, size))
            buf = io.BytesIO()
            im.convert("RGB").save(buf, "JPEG", quality=87, optimize=True)
            if buf.tell() < 160_000:
                return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    raise ValueError(f"Thumbnail too large at {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("stage2/data/holdout.jsonl"))
    ap.add_argument("--images", type=Path, default=Path("stage2/data/images"))
    ap.add_argument("--results", type=Path, default=Path("stage2/results"))
    ap.add_argument("--out", type=Path, default=Path("stage2/results/cases.html"))
    args = ap.parse_args()
    sources = load_jsonl(args.data)
    rows = predictions(sources, args.results)
    index = {r["id"]: r for r in sources}
    cases = []
    for group, i, flip in select(rows):
        src = index[i]
        cases.append(dict(
            id=i, group=group, flip=int(flip), a=src["a"], b=src["b"],
            image=photo(args.images / f"{i}.jpg", src["sha256"]),
            views=[rows[i, False], rows[i, True]],
        ))
    if not cases:
        ap.error("No holdout views changed the selected outcomes")
    data = json.dumps(cases, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    html = PAGE.replace("__DATA__", data.replace("<", r"\u003c"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(args.out, len(html.encode()), "bytes", [(c["group"], c["id"]) for c in cases])


PAGE = r"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>加权和重算改变了什么？</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#132e40;background:#f2f6f7;font:15px/1.55 system-ui,sans-serif}
main{max-width:1130px;margin:auto;padding:24px}h1{margin:0;font-size:clamp(23px,3vw,32px)}
p,footer,small{color:#496276;margin:5px 0;font-size:14px}small{font-weight:700;color:#1765a0}
nav,.row,.tools,h2{display:flex;align-items:center;flex-wrap:wrap;gap:10px}
nav,.row,h2{justify-content:space-between}nav{margin:18px 0 12px}
select,button{background:white;color:#132e40;font:inherit;font-size:14px;padding:7px 10px;cursor:pointer;border:1px solid #bacbd1;border-radius:7px;max-width:100%}
button:hover,select:hover{border-color:#1765a0}input{accent-color:#174d88}
section{padding:17px;border-radius:14px;background:white;border:1px solid #d9e2e6}
label{font-size:14px;cursor:pointer}.a,.b{display:inline-block;border-radius:4px;padding:0 6px;margin-right:6px}
.a{background:#5ce4ff}.b{background:#ffd563}
#panels{margin:15px 0;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}
h2{margin:0 0 9px;font-size:15px}h2 span{font-size:13px;font-weight:500;font-variant-numeric:tabular-nums}
.scene{display:flex;justify-content:center;background:#192c3b;border-radius:8px;overflow:hidden}
.frame{display:flex;position:relative;max-width:100%}img{max-width:100%;height:auto;max-height:42vh}
.mirror img{transform:scaleX(-1)}
.box{position:absolute;border:2.5px solid var(--c);filter:drop-shadow(0 1px 1px #142236)}
.box i{position:absolute;top:-2px;left:-2px;background:var(--c);color:#132e40;font:bold 12px/16px system-ui;width:16px;text-align:center}
.pred{border-style:dashed}.pred i{top:auto;left:auto;bottom:-2px;right:-2px;background:#132e40;color:var(--c)}
.hidegt .gt,.hidepred .pred{display:none}
.metrics{display:grid;grid-template-columns:repeat(4,1fr);font-size:13px;text-align:center;color:#4b6375;margin:10px 0 6px}
.metrics b{display:block;font-size:16px;font-variant-numeric:tabular-nums}.ok{color:#057756}.fail{color:#b33a27}
.status{text-align:center;font-size:14px;border-top:1px solid #dce5e7;padding-top:8px}
#path{background:#edf5fe;border-radius:7px;padding:11px 13px;color:#174c85;font-size:14px}
footer{line-height:1.8;font-size:13px;margin-top:15px}
@media(max-width:760px){main{padding:15px 10px}section{padding:11px}#panels{grid-template-columns:1fr}.tools{gap:6px}nav{margin:10px 0}h2{gap:4px}}
</style><main>
<small>第二阶段　/　独立留出集</small>
<h1>加权和重算改变了什么？</h1>
<p>比较同一视图的两次输出。方向指 A 的框中心相对 B 的框中心在左还是在右。</p>
<nav><div class="tools"><select id="which" aria-label="选择案例"></select>
<button id="prev" aria-label="上一例">←</button><button id="next" aria-label="下一例">→</button></div>
<div class="tools"><select id="side" aria-label="选择视图"><option>原图</option><option>水平镜像</option></select>
<button id="reset">恢复入选对照</button></div></nav>
<section>
<div class="row"><div class="tools"><strong><b class="a">A</b><span id="a"></span></strong>
<strong><b class="b">B</b><span id="b"></span></strong><strong id="gold"></strong></div>
<div class="tools"><label><input id="gt" checked type="checkbox">实线标注框</label>
<label><input id="pred" checked type="checkbox">虚线预测框</label></div></div>
<div id="panels"></div>
<div id="path"></div></section>
<footer>加权案例按模型答对且双框达标的变化选取，优先展示方向也改变的视图。两组均从同一 SFT 检查点继续训练，方向词损失权重分别为 1 和 16，仅展示种子 42。<br>
重算案例按双框达标且按框算对的变化选取，对比首次推理与按规则触发重算的离线回放结果。双框达标要求 A、B 各自 IoU ≥ 0.50。横线表示无法读出。<br>
每类在相同优先级中按源图 ID 选至多两张，源图不重复。案例标记只描述入选时的视图与对照。这里刻意选了改善和退步的例子，不能用它们估计整体效果。</footer>
</main>
<script id="payload" type="application/json">__DATA__</script>
<script>
const $=id=>document.getElementById(id), cases=JSON.parse($('payload').textContent);
const tags=['加权 · 联合转对','加权 · 联合转错','重算 · 几何联合转对','重算 · 几何联合转错'];
const names={w1:'方向词权重 1',w16:'方向词权重 16',lo:'SFT · 预算 96',mid:'SFT · 预算 224',hi:'SFT · 预算 384',route:'SFT · 按需重算'};
const direction=x=>x==='left'?'左':x==='right'?'右':'—';
const add=(parent,tag,text='',cls='')=>{let el=document.createElement(tag);el.className=cls;el.textContent=text;parent.append(el);return el};
const active=()=>cases[$('which').selectedIndex];
cases.forEach(c=>$('which').add(new Option(tags[c.group]+' / '+(c.flip?'镜像':'原图')+' #'+c.id)));
const controls=[0,1].map(i=>{
 const panel=add($('panels'),'article'), header=add(panel,'h2'), menu=add(header,'select');
 menu.setAttribute('aria-label','对照条件 '+(i+1));
 for(const [key,name] of Object.entries(names)) menu.add(new Option(name,key));
 menu.onchange=render;
 return {menu,cost:add(header,'span'),body:add(panel,'div')};
});
function box(frame,p,key,cls){
 if(!p) return;
 const [x,y,r,b]=p, el=add(frame,'div','','box '+cls);
 Object.assign(el.style,{left:x/10+'%',top:y/10+'%',width:(r-x)/10+'%',height:(b-y)/10+'%'});
 el.style.setProperty('--c',key==='a'?'#5ce4ff':'#ffd563');add(el,'i',key.toUpperCase());
}
function render(){
 const c=active(), flip=$('side').selectedIndex, m=c.views[flip], low=m.lo;
 $('panels').classList.toggle('mirror',!!flip);
 for(const k of ['a','b']) $(k).textContent=c[k];
 $('gold').textContent='真值 · A 在'+direction(m.gold);
 for(const {menu,cost,body} of controls){
  const route=menu.value==='route', again=route&&m.rerun, s=route?(again?m.hi:low):m[menu.value];
  cost.textContent=(again?low.tokens+' + '+s.tokens+' = '+(low.tokens+s.tokens):s.tokens)+' 视觉 token';
  body.replaceChildren();
  const frame=add(add(body,'div','','scene'),'div','','frame'), img=add(frame,'img');
  img.src=c.image;img.alt='COCO '+c.id+(flip?' 镜像':' 原图');
  for(const k of ['a','b']) {box(frame,m[k],k,'gt');box(frame,s[k],k,'pred')}
  const metrics=add(body,'div','','metrics');
  function stat(name,value,hit){add(add(metrics,'div',name),'b',value+(hit?' ✓':' ×'),hit?'ok':'fail')}
  stat('模型回答',direction(s.answer),s.answer===m.gold);stat('按框计算',direction(s.geom),s.geom===m.gold);
  for(const k of ['a','b']) stat(k.toUpperCase()+' IoU',s[k]?(s['i'+k]<.5&&s['i'+k]>=.4995?'<0.500':s['i'+k].toFixed(3)):'—',s['i'+k]>=0.5);
  add(body,'div','双框达标＋回答正确 '+(s.joint?'✓':'×')+'　双框达标＋按框算对 '+(s.geo?'✓':'×'),'status');
 }
 const area=b=>(b[2]-b[0])*(b[3]-b[1])/1e6;
 const why=low.a&&low.b?'较小预测框的面积占比 × '+low.tokens+' 个视觉 token = '+Number((Math.min(area(low.a),area(low.b))*low.tokens).toFixed(6))+(m.rerun?' < 1':' ≥ 1'):'缺少有效预测框';
 $('path').textContent='原 SFT 的独立路由判断　'+why+'，'+(m.rerun?'按预算 384 重算并采用第二次输出，共 '+(low.tokens+m.hi.tokens):'保留第一次输出，共 '+low.tokens)+' 个视觉 token。';
}
function reset(){
 const c=active(); $('side').selectedIndex=c.flip;
 controls[0].menu.value=c.group<2?'w1':'lo';controls[1].menu.value=c.group<2?'w16':'route';render();
}
$('which').onchange=$('reset').onclick=reset;$('side').onchange=render;
for(const [key,step] of [['prev',-1],['next',1]]) $(key).onclick=()=>{
 $('which').selectedIndex=($('which').selectedIndex+step+cases.length)%cases.length;reset();
};
for(const k of ['gt','pred']) $(k).onchange=()=>$('panels').classList.toggle('hide'+k,!$(k).checked);
reset();
</script></html>
"""

if __name__ == "__main__":
    main()
