"""Show only the author records needing boundary reconciliation, without predictions."""
import base64
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/reviewer_event_audit"
cases = [
    dict(title="第 2 段，视频 1 的抓持钳",video=1,
         reference="formal_v1_prograsp_forceps_2_279_281",
         frames=list(range(278,288)),
         message="原待核对区间是第 279–280 帧。您填写的是第 283–286 帧完全不可见、第 287 帧返回。新时段与原待核对区间没有交集，且原掩码在第 283–286 帧仍有目标。",
         question="请确认您填写的 283–286 帧是否确实对应绿线标出的这把器械完全不可见。若边界需要更正，请回复首个不可见帧和首个返回帧。"),
    dict(title="第 3、4 段，视频 1 的超声探头",video=1,
         reference="formal_v1_ultrasound_probe_4_284_286",
         frames=list(range(283,297)),
         message="两条记录都填写第 284 帧开始消失，其中一条填写第 286 帧返回，另一条填写第 292 帧返回。二者对第 286–291 帧的可见性有不同判断。",
         question="请确认返回发生在 286、292，还是其他帧。若是两次独立的消失，请分别写出两个起止区间。原数据在 292 帧没有这个目标的掩码，若确认该帧返回，还需要补回可见部分的框。"),
    dict(title="第 17、18 段，视频 7 的血管闭合器",video=7,
         reference="formal_v7_vessel_sealer_6_261_263",
         frames=list(range(260,268)),
         message="两条记录均填写第 261–262 帧不可见、第 263 帧返回，目前按同一次事件计数。第 18 段原待核对的是第 265 帧。",
         question="请确认第 265 帧是否发生了另一次完全消失。若没有，只需确认两条记录描述同一次事件。若有，请给出第二次起止帧。"),
]
with ZipFile(OUT/"EndoVis_event_review.zip") as z:
    def image(path):
        return "data:image/jpeg;base64,"+base64.b64encode(z.read(path)).decode("ascii")
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>需要确认的三处时间记录</title>
<style>body{font:17px/1.65 'Microsoft YaHei',sans-serif;color:#21383e;background:#f3f6f6;max-width:1200px;margin:auto;padding:24px}section{background:white;border:1px solid #ccdada;border-radius:12px;padding:22px;margin:25px 0}h1{font-size:27px}h2{font-size:22px}figure{margin:0}img{width:100%;display:block}.reference{width:320px;max-width:100%}.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}figcaption{padding:5px;text-align:center}strong{color:#076b61}.question{padding:14px;background:#edf7f4;border-left:4px solid #218773}small{color:#64767a}@media(max-width:700px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}}</style>
<h1>只需核对这三处记录</h1><p>20 条标注已经收到。下面集中展示边界冲突或重复的片段。请始终跟踪绿线标出的器械，任何一小段仍可见都算可见。</p><p>可直接在聊天中按“第 2 段”“第 3、4 段”“第 17、18 段”回复。若证据不足，也可以写“无法确认”。</p>"""
    for c in cases:
        html += "<section><h2>"+c["title"]+"</h2><p>"+c["message"]+"</p>"
        html += '<figure class="reference"><img src="'+image("refs/"+c["reference"]+".jpg")+'"><figcaption>中断前目标，绿线用于指认</figcaption></figure>'
        html += '<p class="question"><strong>'+c["question"]+"</strong></p><div class=\"grid\">"
        for t in c["frames"]:
            html += '<figure><img src="'+image(f"frames/v{c['video']}_{t}.jpg")+'"><figcaption>第 '+str(t)+" 帧</figcaption></figure>"
        html += "</div></section>"
    html += "<small>页面展示原始图像和目标参考，未显示方法预测。</small></html>"
    (OUT/"Boundary_check_3.html").write_text(html,encoding="utf-8")
print("Wrote Boundary_check_3.html")

