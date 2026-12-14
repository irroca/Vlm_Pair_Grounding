/* Render the same editable Markdown into a standalone HTML report and A4 PDF. */
const fs=require("node:fs"),path=require("node:path"),{pathToFileURL}=require("node:url");
const {chromium}=require("playwright");
const here=__dirname;
const name="视觉证据可靠性与选择性重定位";
const dest=path.join(here,"output","pdf");
const styles=`
@page{size:A4;margin:0}
*{box-sizing:border-box}
html,body{margin:0;color:#193649;background:#edf2f3;font-family:"Arial","PingFang SC","Microsoft YaHei",sans-serif;-webkit-print-color-adjust:exact;print-color-adjust:exact}
.sheet{margin:18px auto;background:white;width:210mm;height:296.8mm;padding:13mm 15.2mm;position:relative;page-break-after:always}
.sheet:last-of-type{page-break-after:auto}
@media print{.sheet{margin:0}html,body{background:white}}
header,footer{display:flex;justify-content:space-between;font-size:12.6px;align-items:center;letter-spacing:.6px;color:#386370}
header{padding-bottom:12px;border-bottom:1.3px solid #85b5b6;font-weight:600}
header span:first-child{color:#007365}
footer{position:absolute;left:15.2mm;right:15.2mm;bottom:10mm;border-top:1px solid #c3d4d5;padding-top:10px}
article{font-size:var(--body,15.4px);line-height:1.71;display:flow-root;letter-spacing:.03px}
h1,h2{color:#102e41;text-wrap:balance}
h1{margin:23px 0 17px;font-size:29px;font-weight:720;line-height:1.32;letter-spacing:-.4px}
h2{font-size:1.2em;font-weight:670;line-height:1.42;margin:1.15em 0 .42em;color:#007365}
p{margin:.65em 0;text-align:justify}
strong{font-weight:680;color:#003f44}
em{font-style:normal;color:#516a76}
p:has(>em:only-child){line-height:1.55;font-size:.85em;margin-top:.42em}
p:has(img){margin:.82em 0 .45em}
p>img{display:block;width:100%;height:auto;margin:auto}
.cover img{width:85%}
.cover h1{font-size:34px;letter-spacing:-.6px;margin-top:23px;margin-bottom:11px}
.cover h1+p{color:#476572;font-size:14px;line-height:1.82;text-align:left}
.cover h1+p strong{font-size:20px;color:#007365}
table{border-collapse:collapse;margin:1em 0;width:100%;font-feature-settings:"tnum";font-size:.91em;line-height:1.42}
th,td{padding:.49em .62em;border-bottom:1px solid #d4e2e4;vertical-align:middle}
th{color:white;background:#163e50;text-align:left;font-weight:600}
tbody tr:nth-child(even){background:#f1f6f6}
tbody tr:has(strong){background:#e1f3ef}
th:not(:first-child),td:not(:first-child){white-space:nowrap}
.data th,.data td{white-space:normal}
blockquote{margin:1em 0 0;padding:.7em 1em;border-left:4px solid #008474;background:#eaf6f2;color:#174c4e}
blockquote p{margin:0}
ul,ol{margin:.55em 0 1em;padding-left:1.4em}
li{padding-left:.16em;margin:.44em 0}
li::marker{color:#007365;font-weight:700}
code{font-size:.91em;font-family:Menlo,monospace;background:#f1f5f6;padding:1px 4px}
`;
async function main(){
 const {marked}=await import(pathToFileURL(require.resolve("marked")).href);
 let text=fs.readFileSync(path.join(here,"README.md"),"utf8").trim();
 const parts=text.split(/\n---\n/);
 const pages=parts.map((md,i)=>{
  let body=marked.parse(md).replace(/<img src="([^"]+)"/g,(_,src)=>{
   let mime=src.endsWith(".svg")?"image/svg+xml":"image/jpeg";
   return '<img src="data:'+mime+';base64,'+fs.readFileSync(path.resolve(here,src)).toString("base64")+'"';
  });
  const pageNo=String(i+1).padStart(2,"0");
  return '<section class="sheet '+(i===0?'cover':i===1?'data':'')+'"><header><span>视觉与多模态研究　/　空间推理</span><span>Qwen3-VL-4B　 ·　实验报告</span></header><article>'+body+'</article><footer><span>视觉证据可靠性与选择性重定位　　 2026.12.13</span><span>'+pageNo+'　/　'+parts.length+'</span></footer></section>'
 });
 let html='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>'+name+' · 实验报告</title><style>'+styles+'</style></head><body>'+pages.join("")+'</body></html>';
 const exe=process.env.CHROME_PATH||"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
 const b=await chromium.launch({executablePath:exe,headless:true});
 try{
 const page=await b.newPage();
 await page.setContent(html,{waitUntil:"load"});await page.emulateMedia({media:"print"});
 const checks=await page.evaluate(async()=>{
   await document.fonts.ready;await Promise.all([...document.images].map(im=>im.decode()));
   const rect=el=>el.getBoundingClientRect();
   return [...document.querySelectorAll(".sheet")].map(s=>{
     let a=s.querySelector("article"),f=s.querySelector("footer");
     const gap=()=>rect(f).top-rect(a).bottom;
     for(let size=16.4;size>12.8;size-=.1){
        a.style.setProperty("--body",size.toFixed(1)+"px");if(gap()>17)break;
     }
     return [a.style.getPropertyValue("--body"),Math.round(gap()),a.scrollWidth-a.clientWidth];
   });
 });
 console.log("body size, footer gap, overflow",checks);
 if(checks.some(r=>r[1]<8||r[2]>2))throw Error("Page layout must be adjusted.");
 fs.mkdirSync(dest,{recursive:true});
 fs.writeFileSync(path.join(dest,name+".html"),await page.content());
 await page.pdf({path:path.join(dest,name+".pdf"),printBackground:true,preferCSSPageSize:true,tagged:true,outline:true});
 } finally{await b.close()}
}
main().catch(err=>{console.error(err);process.exit(1)})
