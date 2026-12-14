"""Make a prediction-blind, offline review packet from all enumerated gaps."""
import csv
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import cv2
import numpy as np
from PIL import Image

from reviewer_event_audit import OUT, folder

HTML = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>EndoVis 事件复核</title>
<style>body{font:16px system-ui;max-width:950px;margin:24px auto;padding:12px;color:#17262b}section{display:flex;gap:20px;align-items:start}img{width:100%;max-width:470px}aside img{width:210px}input,select,button{font:inherit;margin:5px}label{display:block}input[type=range]{width:60%}input[type=number]{width:75px}</style>
<h1>EndoVis 消失与重现事件复核</h1><p>左侧为原始图像。右侧绿色轮廓标出缺口前的目标。逐帧查看目标是否完全消失、何时重新可见、能否确认同一实例。小面积可见也算可见。无法判断时选“证据不足”。所有方法的预测均已隐藏。</p>
<label>片段 <select id="sel"></select></label><section><div><img id="curr"><div><button id="prev">上一帧</button><input id="slider" type="range"><button id="next">下一帧</button></div><b id="no"></b></div><aside><p>缺口前目标参考</p><img id="ref"><p id="bounds"></p></aside></section>
<label>复核人 <input id="reviewer"></label><label>事件 <select id="state"><option value="">待复核</option><option value="occlusion">完全遮挡</option><option value="out">完全出画</option><option value="mixed">出画与遮挡交织</option><option value="visible">期间仍可见或标注中断</option><option value="uncertain">证据不足</option></select></label>
<label>重现身份 <select id="identity"><option value="">待复核</option><option value="same">确认同一实例</option><option value="different">确认不同实例</option><option value="uncertain">身份无法确认</option><option value="na">不适用</option></select></label>
<label>首个完全不可见帧 <input id="a" type="number"> 首个重新可见帧 <input id="b" type="number"></label><label>备注 <input id="note" size="60"></label>
<button id="save">保存当前记录</button><button id="export">导出复核 JSON</button><span id="msg"></span>
<script src="manifest.js"></script><script>
const el=k=>document.getElementById(k), entries=MANIFEST, records={};let index=0;
try {Object.assign(records,JSON.parse(localStorage.getItem('jbhi-event-audit-v1')||'{}'))} catch(e){}
entries.forEach((e,i)=>el('sel').add(new Option(e.id,i)));
function frame(){let e=entries[index],n=Number(el('slider').value);el('curr').src='frames/v'+e.video+'_'+n+'.jpg';el('no').textContent='原序列帧号 '+n}
function show(){index=Number(el('sel').value);let e=entries[index],r=records[e.id]||{};el('ref').src='refs/'+e.id+'.jpg';el('bounds').textContent='掩码缺口 '+e.a+' 至 '+(e.b-1)+'，请根据原始图像独立核实。';Object.assign(el('slider'),{min:e.lo,max:e.hi,value:e.a});['state','identity','note'].forEach(k=>el(k).value=r[k]||'');el('a').value=r.a??'';el('b').value=r.b??'';if(r.reviewer)el('reviewer').value=r.reviewer;el('msg').textContent='已记录 '+Object.keys(records).length+'/'+entries.length;frame()}
el('sel').onchange=show;el('slider').oninput=frame;el('prev').onclick=()=>{el('slider').stepDown();frame()};el('next').onclick=()=>{el('slider').stepUp();frame()};
function save(){let e=entries[index],r={id:e.id};for(let k of ['state','identity','reviewer','note'])r[k]=el(k).value.trim();
if(!r.state||!r.identity||!r.reviewer){el('msg').textContent='请填写复核人、事件及身份判断';return false}
for(let k of ['a','b'])r[k]=el(k).value===''?null:Number(el(k).value);
if(['occlusion','out','mixed'].includes(r.state)&&!(Number.isInteger(r.a)&&Number.isInteger(r.b)&&r.a>=e.lo&&r.b<=e.hi&&r.a<r.b)){el('msg').textContent='请核对起止帧；若超出片段，选证据不足并注明';return false}
records[e.id]=r;try{localStorage.setItem('jbhi-event-audit-v1',JSON.stringify(records))}catch(err){};el('msg').textContent='已记录 '+Object.keys(records).length+'/'+entries.length+'，请导出保存';return true}
el('save').onclick=save;el('export').onclick=()=>{let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(Object.values(records),null,2)],{type:'application/json'}));a.download='EndoVis_human_event_review.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)};show()
</script></html>"""


def main():
    events=[]
    written=set()
    destination=OUT/"EndoVis_event_review.zip"
    with ZipFile(destination,"w",ZIP_DEFLATED) as z:
        z.writestr("index.html",HTML)
        for cohort in ("formal","development"):
            with (OUT/f"{cohort}_events.csv").open() as f:
                for row in csv.DictReader(f):
                    a,b,v,oid=map(int,(row["first_absent"],row["first_return"],row["video"],row["object_id"]))
                    lower,upper=(225,299) if cohort=="formal" and v<=8 else (0,299 if cohort=="formal" else 224)
                    lo,hi=max(lower,a-6),min(upper,b+6)
                    id_=f"{cohort}_{row['seq']}_{a}_{b}"
                    events.append(dict(id=id_,video=v,lo=lo,hi=hi,a=a,b=b))
                    for t in range(lo,hi+1):
                        name=f"frames/v{v}_{t}.jpg"
                        if name not in written:
                            im=cv2.imread(str(folder(v,"JPEGImages")/f"{t:05}.png"))
                            z.writestr(name,cv2.imencode(".jpg",im,[cv2.IMWRITE_JPEG_QUALITY,90])[1].tobytes())
                            written.add(name)
                    t=a-1
                    im=cv2.imread(str(folder(v,"JPEGImages")/f"{t:05}.png"))
                    with Image.open(folder(v,"Annotations")/f"{t:05}.png") as mask:
                        binmask=np.uint8(np.asarray(mask.resize(im.shape[1::-1],Image.Resampling.NEAREST))==oid)
                    contours,_=cv2.findContours(binmask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(im,contours,-1,(50,255,90),2)
                    z.writestr("refs/"+id_+".jpg",cv2.imencode(".jpg",im)[1].tobytes())
        z.writestr("manifest.js","const MANIFEST="+json.dumps(events)+";")
    print(destination,len(events),"events",len(written),"frames")


if __name__=="__main__":
    main()

