"""Misst ein Modell auf val (Standard) oder einmalig auf test.

    python evaluate.py --name basis
    python evaluate.py --name basis --split test --threshold 0.3 --final
"""
import argparse
import contextlib
import csv
import io
import json
import statistics
import time
import zipfile

import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.ops import box_iou

import detect
from split import PREFIX, ROOT, ZIP, boxes


def match(pred, gt, iou=0.5):
    """pred nach Sicherheit sortiert. Jede Person zählt einmal, weitere Treffer sind Fehlalarme."""
    hit, free = [], set(range(len(gt)))
    ious = box_iou(pred, gt) if len(gt) and len(pred) else None
    for i in range(len(pred)):
        j = max(free, key=lambda j: ious[i, j], default=None)
        ok = j is not None and ious[i, j].item() >= iou
        if ok:
            free.remove(j)
        hit.append(ok)
    return hit


def at_threshold(records, n_gt, t):
    hits = [h for r in records for h, s in zip(r["hit"], r["scores"]) if s >= t]
    tp = sum(hits)
    p, r = tp / len(hits) if hits else 0.0, tp / n_gt
    f2 = 5 * p * r / (4 * p + r) if tp else 0.0
    return {"threshold": t, "precision": p, "recall": r, "f2": f2, "false_alarms_per_image": (len(hits) - tp) / len(records)}


def average_precision(records):
    gt, dt = [], []
    for i, r in enumerate(records):
        for x1, y1, x2, y2 in r["gt"]:
            gt.append(dict(id=len(gt) + 1, image_id=i, category_id=1, iscrowd=0, area=(x2 - x1) * (y2 - y1), bbox=[x1, y1, x2 - x1, y2 - y1]))
        for (x1, y1, x2, y2), s in zip(r["boxes"], r["scores"]):
            dt.append(dict(image_id=i, category_id=1, score=s, bbox=[x1, y1, x2 - x1, y2 - y1]))
    if not dt:
        return 0.0, 0.0
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = {"info": {}, "images": [{"id": i} for i in range(len(records))], "categories": [{"id": 1}], "annotations": gt}
        coco.createIndex()
        e = COCOeval(coco, coco.loadRes(dt), "bbox")
        e.params.maxDets = [1, 10, 300]
        e.evaluate()
        e.accumulate()
    p = e.eval["precision"][:, :, 0, 0, 2]  # IoU x Recall, alle Größen
    return float(p.mean()), float(p[0].mean())


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--name", required=True, help="Name der Ergebnisdatei")
    a.add_argument("--model", default=detect.MODEL)
    a.add_argument("--split", choices=["train", "val", "test"], default="val")
    a.add_argument("--no-tiles", action="store_true", help="ganzes Bild auf 640x640 verkleinern")
    a.add_argument("--threshold", type=float, help="sonst: bester F2-Wert auf diesem Teil")
    a.add_argument("--limit", type=int, help="nur jedes n-te Bild, sodass etwa so viele übrig bleiben")
    a.add_argument("--final", action="store_true")
    a = a.parse_args()
    if a.split == "test" and not (a.final and a.threshold is not None):
        raise SystemExit("Testdaten nur ganz am Schluss: --final und die auf val gewählte --threshold angeben.")

    rows = [r for r in csv.DictReader(open(ROOT / "splits.csv")) if r["split"] == a.split]
    if a.limit:
        rows = rows[:: max(1, len(rows) // a.limit)]
    model = detect.load(a.model)
    detect.detect(model, Image.new("RGB", (1280, 1280)), not a.no_tiles)  # Aufwärmen, zählt nicht zur Zeit

    records = []
    with zipfile.ZipFile(ZIP) as z:
        for n, row in enumerate(rows, 1):
            data = z.read(f"{PREFIX}/JPEGImages/{row['image']}.jpg")
            gt = boxes(z.read(f"{PREFIX}/Annotations/{row['image']}.xml"))
            t = time.perf_counter()
            b, s = detect.detect(model, Image.open(io.BytesIO(data)), not a.no_tiles)
            t = time.perf_counter() - t
            hit = match(b, torch.tensor(gt, dtype=torch.float32).reshape(-1, 4))
            records.append(dict(image=row["image"], location=row["location"], gt=gt, boxes=b.tolist(), scores=s.tolist(), hit=hit, seconds=t))
            if n % 25 == 0:
                print(f"{n}/{len(rows)}", flush=True)

    n_gt = sum(len(r["gt"]) for r in records)
    curve = [at_threshold(records, n_gt, t / 100) for t in range(1, 100)]
    best = at_threshold(records, n_gt, a.threshold) if a.threshold is not None else max(curve, key=lambda c: c["f2"])
    m_ap, ap50 = average_precision(records)
    summary = dict(
        name=a.name, model=a.model, split=a.split, tiles=not a.no_tiles, images=len(records), persons=n_gt,
        map=m_ap, ap50=ap50, **best, seconds_per_image=statistics.median(r["seconds"] for r in records),
        device=detect.device(), torch=torch.__version__,
    )
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (ROOT / "data/predictions").mkdir(parents=True, exist_ok=True)
    stem = f"{a.name}_{a.split}" + (f"_{len(records)}" if a.limit else "")
    json.dump(records, open(ROOT / f"data/predictions/{stem}.json", "w"))
    if not a.limit:
        json.dump(summary | {"curve": curve}, open(out / f"{stem}.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


def selftest():
    g = torch.tensor([[0.0, 0, 10, 10], [50, 50, 60, 60]])
    assert match(torch.tensor([[0.0, 0, 10, 9], [0, 0, 10, 10], [80, 80, 90, 90]]), g) == [True, False, False]
    assert match(torch.zeros(0, 4), g) == [] and match(g, torch.zeros(0, 4)) == [False, False]
    r = [dict(gt=g.tolist(), boxes=g.tolist(), scores=[0.9, 0.4], hit=[True, True])]
    assert all(abs(v - 1) < 1e-6 for v in average_precision(r))
    assert at_threshold(r, 2, 0.5)["recall"] == 0.5


if __name__ == "__main__":
    selftest()
    main()
