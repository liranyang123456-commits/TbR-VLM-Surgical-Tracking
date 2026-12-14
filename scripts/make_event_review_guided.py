"""Build a self-contained, guided author review page from the blinded image packet."""
import base64
import csv
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/reviewer_event_audit"
TOOLS = {
    "prograsp_forceps": "抓持钳",
    "ultrasound_probe": "超声探头",
    "bipolar_forceps": "双极钳",
    "large_needle_driver": "持针器",
    "needle_driver": "持针器",
    "monopolar_curved_scissors": "弯剪刀",
    "grasping_retractor": "牵开器",
    "vessel_sealer": "血管闭合器",
}


def main():
    events = []
    with (OUT / "formal_events.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            a, b, video, oid = (int(row[k]) for k in
                                 ("first_absent", "first_return", "video", "object_id"))
            tool = row["seq"].split("_", 1)[1].rsplit("_", 1)[0]
            events.append(dict(id=f"formal_{row['seq']}_{a}_{b}",
                               cohort="formal", video=video, object_id=oid,
                               a=a, b=b, tool=TOOLS.get(tool, "目标器械")))
    images = {}
    with ZipFile(OUT / "EndoVis_event_review.zip") as packet:
        previous_html = packet.read("index.html")
        manifest = json.loads(packet.read("manifest.js").decode("utf-8")
                              .removeprefix("const MANIFEST=").removesuffix(";"))
        indexed = {e["id"]: e for e in manifest}
        for event in events:
            source = indexed[event["id"]]
            event.update(lo=source["lo"], hi=source["hi"])
            names = [f"refs/{event['id']}.jpg"]
            names.extend(f"frames/v{event['video']}_{t}.jpg"
                         for t in range(event["lo"], event["hi"]+1))
            for name in names:
                if name not in images:
                    data = base64.b64encode(packet.read(name)).decode("ascii")
                    images[name] = "data:image/jpeg;base64," + data
    template = Path(__file__).with_name("event_review_guided.html").read_text(encoding="utf-8")
    assert template.count("__REVIEW_DATA__") == 1
    payload = json.dumps(dict(events=events, images=images), ensure_ascii=False).replace("<", "\\u003c")
    target = OUT / "EndoVis_review_20.html"
    target.write_text(template.replace("__REVIEW_DATA__", payload), encoding="utf-8")
    extracted_page = OUT / "EndoVis_event_review/index.html"
    if extracted_page.is_file() and extracted_page.read_bytes() == previous_html:
        extracted_page.write_bytes(target.read_bytes())
    print(json.dumps(dict(path=str(target), events=len(events), images=len(images),
                          size_mb=round(target.stat().st_size/1024**2, 2)), ensure_ascii=True))


if __name__ == "__main__":
    main()

