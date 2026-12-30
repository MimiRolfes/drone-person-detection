"""Zeichnet 20 typische Fehler des gewählten Stands auf der Validierung nach docs/fehler.jpg.

Auswahl und Ursachen sind von Hand festgelegt, nach Durchsicht der Bildausschnitte.
"""
import io
import json
import zipfile

import torch
from PIL import Image, ImageDraw
from torchvision.ops import box_iou

from split import PREFIX, ROOT, ZIP

NAME, THRESHOLD = "v1-epoch-10", 0.34
# (Art, Bild, Nummer): "m" = verpasste Person (Nummer in gt), "f" = Fehlalarm (nach Sicherheit sortiert)
CASES = [
    ("m", "train_BRA_1024", 0), ("m", "train_CAP_0012", 0), ("m", "train_BRA_1019", 0), ("m", "train_BRA_1060", 0),
    ("m", "train_BRA_1028", 3), ("m", "train_BRA_1065", 2), ("m", "train_BRA_1071", 0), ("m", "train_BRA_1069", 0),
    ("m", "train_BRA_1012", 0), ("m", "train_RAK_0067", 0), ("m", "train_RAK_0076", 0), ("m", "train_SB_0007", 0),
    ("f", "train_SB_0023", 0), ("f", "train_BLA_0001", 0), ("f", "train_SB_0007", 0), ("f", "train_CAP_0050", 0),
    ("f", "train_CAP_0026", 0), ("f", "train_BRA_1003", 4), ("f", "train_CAP_0057", 1), ("f", "train_BRA_1035", 0),
]


def split_errors(r):
    """-> (Boxen über der Schwelle, davon Fehlalarme, Nummern der verpassten Personen)."""
    shown = [(b, h) for b, s, h in zip(r["boxes"], r["scores"], r["hit"]) if s >= THRESHOLD]
    # dieselbe Zuordnung wie evaluate.match: jede Person nur einmal, beste Box zuerst
    free = set(range(len(r["gt"])))
    for b, h in shown:
        if h:
            iou = box_iou(torch.tensor([b]), torch.tensor(r["gt"], dtype=torch.float32))[0]
            free.remove(max(free, key=lambda j: iou[j]))
    return shown, [b for b, h in shown if not h], sorted(free)


def main():
    records = {r["image"]: r for r in json.load(open(ROOT / f"data/predictions/{NAME}_val.json"))}
    missed = alarms = loose = weak = near = 0
    for r in records.values():
        shown, false, miss = split_errors(r)
        gt = torch.tensor(r["gt"], dtype=torch.float32).reshape(-1, 4)
        missed, alarms = missed + len(miss), alarms + len(false)
        near += sum(len(gt) > 0 and box_iou(torch.tensor([b]), gt).max().item() > 0.1 for b in false)
        for k in miss:
            iou = box_iou(gt[k : k + 1], torch.tensor(r["boxes"]).reshape(-1, 4))[0].tolist()
            is_weak = any(i >= 0.5 and s < THRESHOLD for i, s in zip(iou, r["scores"]))
            weak += is_weak
            loose += not is_weak and any(0.1 < i < 0.5 and s >= THRESHOLD for i, s in zip(iou, r["scores"]))
    print(f"verpasst {missed}: {weak} mit passender Box unter der Schwelle, {loose} weitere nur mit ungenauer Box darüber")
    print(f"Fehlalarme {alarms}: {near} an einer markierten Person, {alarms - near} woanders")

    size, sheet = 300, Image.new("RGB", (5 * 310 - 10, 4 * 310 - 10), "white")
    with zipfile.ZipFile(ZIP) as z:
        for n, (kind, name, k) in enumerate(CASES):
            r = records[name]
            shown, false, miss = split_errors(r)
            assert kind == "f" or k in miss, (name, k, miss)
            x1, y1, x2, y2 = r["gt"][k] if kind == "m" else false[k]
            half = max(75, 0.7 * max(x2 - x1, y2 - y1))
            x, y, f = (x1 + x2) / 2 - half, (y1 + y2) / 2 - half, size / (2 * half)
            img = Image.open(io.BytesIO(z.read(f"{PREFIX}/JPEGImages/{name}.jpg"))).convert("RGB")
            crop = img.crop([round(v) for v in (x, y, x + 2 * half, y + 2 * half)]).resize((size, size), Image.BICUBIC)
            d = ImageDraw.Draw(crop)
            for color, boxes in (("lime", r["gt"]), ("cyan", [b for b, h in shown if h]), ("red", false)):
                for b in boxes:
                    d.rectangle([(b[0] - x) * f, (b[1] - y) * f, (b[2] - x) * f, (b[3] - y) * f], outline=color, width=3)
            d.rectangle([0, 0, 34, 26], fill="black")
            d.text((6, 2), str(n + 1), fill="white", font_size=20)
            sheet.paste(crop, (n % 5 * 310, n // 5 * 310))
    (ROOT / "docs").mkdir(exist_ok=True)
    sheet.save(ROOT / "docs/fehler.jpg", quality=88)


if __name__ == "__main__":
    main()
