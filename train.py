"""Trainiert RT-DETR auf Ausschnitten der Trainingsbilder nach.

    python train.py --out data/models/v1
    python train.py --out data/models/v1 --resume   # nach Abbruch weitermachen
    python train.py --selftest                      # lernt 8 Ausschnitte auswendig

Sieht nur Bilder mit split=train. Gemessen wird danach mit evaluate.py --model <out>/epoch-NN.
"""
import argparse
import csv
import io
import json
import math
import random
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import pil_to_tensor

import detect
from detect import PERSON, TILE
from split import PREFIX, ROOT, ZIP, boxes

VISIBLE = 0.3  # angeschnittene Personen ab diesem sichtbaren Anteil beschriften


def train_rows():
    rows = [r for r in csv.DictReader(open(ROOT / "splits.csv")) if r["split"] == "train"]
    assert len(rows) == 989, "splits.csv passt nicht zur festgelegten Aufteilung"
    return rows


def labels_for(gt, x, y):
    """Personen im Ausschnitt ab (x, y) als cxcywh zwischen 0 und 1."""
    if not len(gt):
        return gt.reshape(-1, 4)
    b = gt - torch.tensor([x, y, x, y])
    c = b.clamp(0, TILE)
    area = lambda t: (t[:, 2] - t[:, 0]) * (t[:, 3] - t[:, 1])
    c = c[area(c) >= VISIBLE * area(b).clamp(min=1)]
    return torch.stack([(c[:, 0] + c[:, 2]) / 2, (c[:, 1] + c[:, 3]) / 2, c[:, 2] - c[:, 0], c[:, 3] - c[:, 1]], 1) / TILE


class Crops(Dataset):
    """Ein Eintrag = ein Bild mit mehreren Ausschnitten in Originalgröße."""

    def __init__(self, rows, per_image=4, augment=True):
        self.rows, self.per_image, self.augment, self.zip = rows, per_image, augment, None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        self.zip = self.zip or zipfile.ZipFile(ZIP)  # erst hier öffnen: jeder Worker braucht seine eigene Datei
        name = self.rows[i]["image"]
        img = pil_to_tensor(Image.open(io.BytesIO(self.zip.read(f"{PREFIX}/JPEGImages/{name}.jpg"))).convert("RGB"))
        gt = torch.tensor(boxes(self.zip.read(f"{PREFIX}/Annotations/{name}.xml")), dtype=torch.float32).reshape(-1, 4)
        _, h, w = img.shape
        assert h >= TILE and w >= TILE, name
        out = []
        for k in range(self.per_image):
            x, y = random.randint(0, w - TILE), random.randint(0, h - TILE)
            if len(gt) and k % 2 == 0:  # jeder zweite Ausschnitt enthält eine zufällige Person
                x1, y1, x2, y2 = (int(v) for v in random.choice(gt.tolist()))
                x = min(max(random.randint(min(x2 - TILE, x1), x1), 0), w - TILE)
                y = min(max(random.randint(min(y2 - TILE, y1), y1), 0), h - TILE)
            crop, b = img[:, y : y + TILE, x : x + TILE].float() / 255, labels_for(gt, x, y)
            if self.augment:
                if random.random() < 0.5:
                    crop, b[:, 0] = crop.flip(2), 1 - b[:, 0]
                if random.random() < 0.5:
                    crop, b[:, 1] = crop.flip(1), 1 - b[:, 1]
                mean = crop.mean()
                crop = (((crop - mean) * random.uniform(0.8, 1.2) + mean) * random.uniform(0.8, 1.2)).clamp(0, 1)
            out.append((crop, b))
        return out


def collate(items):
    pairs = [p for item in items for p in item]
    return torch.stack([c for c, _ in pairs]), [b for _, b in pairs]


def seed_worker(_):
    random.seed(torch.initial_seed() % 2**32)


def optimizer_for(model, lr):
    backbone = [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad]
    rest = [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]
    return torch.optim.AdamW([{"params": backbone, "lr": lr / 10}, {"params": rest, "lr": lr}], weight_decay=1e-4)


def step(model, opt, crops, targets):
    dev = model.device
    labels = [{"class_labels": torch.full((len(b),), PERSON, dtype=torch.long, device=dev), "boxes": b.to(dev)} for b in targets]
    loss = model(pixel_values=crops.to(dev), labels=labels).loss
    if not torch.isfinite(loss):
        raise SystemExit(f"Loss ist {loss.item()}, Abbruch")
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
    opt.step()
    return loss.item()


def main(a):
    out = Path(a.out)
    state_file = out / "state.pt"
    if state_file.exists() and not a.resume:
        raise SystemExit(f"{state_file} gibt es schon: --resume oder anderes --out")
    out.mkdir(parents=True, exist_ok=True)

    rows = train_rows()[: a.limit]
    data = Crops(rows, a.crops)
    steps = math.ceil(len(rows) / a.images)
    model = detect.load().train()
    opt = optimizer_for(model, a.lr)
    total, warmup = steps * a.epochs, min(200, steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warmup) * (0.05 + 0.95 * (1 + math.cos(math.pi * min(s / total, 1))) / 2)
    )
    settings = {k: v for k, v in vars(a).items() if k not in ("resume", "workers", "selftest")}
    first = 1
    if a.resume and state_file.exists():
        state = torch.load(state_file, map_location="cpu", weights_only=True)
        assert state["settings"] == settings, f"andere Einstellungen als beim Start: {state['settings']}"
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        first = state["epoch"] + 1

    for epoch in range(first, a.epochs + 1):
        # Seed je Epoche, damit ein fortgesetzter Lauf dieselben Ausschnitte sieht
        random.seed(a.seed + epoch), np.random.seed(a.seed + epoch), torch.manual_seed(a.seed + epoch)
        loader = DataLoader(
            data, a.images, shuffle=True, num_workers=a.workers, collate_fn=collate, worker_init_fn=seed_worker,
            generator=torch.Generator().manual_seed(a.seed + epoch),
        )
        t, losses = time.perf_counter(), []
        for n, (crops, targets) in enumerate(loader, 1):
            losses.append(step(model, opt, crops, targets))
            sched.step()
            if n == 10 or n % 50 == 0:
                print(f"Epoche {epoch} Schritt {n}/{steps} Loss {np.mean(losses[-50:]):.3f} {(time.perf_counter() - t) / n:.2f} s/Schritt", flush=True)
        seconds = time.perf_counter() - t
        print(f"Epoche {epoch}/{a.epochs} fertig: Loss {np.mean(losses):.3f}, {seconds:.0f} s", flush=True)
        with open(out / "log.jsonl", "a") as f:
            f.write(json.dumps(dict(epoch=epoch, loss=float(np.mean(losses)), seconds=seconds, **settings)) + "\n")
        if epoch == 1 or epoch % a.save_every == 0 or epoch == a.epochs:
            model.save_pretrained(out / f"epoch-{epoch:02d}")
        tmp = state_file.with_suffix(".tmp")  # erst fertig schreiben, dann umbenennen: ein Abbruch zerstört nichts
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=epoch, settings=settings), tmp)
        tmp.replace(state_file)


def selftest(a):
    # Boxen: ganz drin, zu 20 % sichtbar (fliegt raus), halb sichtbar (bleibt, beschnitten)
    gt = torch.tensor([[110.0, 120, 130, 160], [80, 200, 105, 220], [90, 300, 110, 320]])
    b = labels_for(gt, 100, 100) * TILE
    assert torch.allclose(b, torch.tensor([[20.0, 40, 20, 40], [5, 210, 10, 20]])), b
    assert labels_for(torch.zeros(0, 4), 0, 0).shape == (0, 4)

    torch.manual_seed(0), random.seed(0)
    rows = [r for r in train_rows() if int(r["persons"]) > 0][::150][:4]
    crops, targets = collate([Crops(rows, 2, augment=False)[i] for i in range(4)])
    print("Personen je Ausschnitt:", [len(t) for t in targets])
    model = detect.load().train()
    opt = optimizer_for(model, 1e-4)
    step(model, opt, crops[:2], [torch.zeros(0, 4)] * 2)  # ganz leerer Batch darf nicht abstürzen
    t = time.perf_counter()
    for i in range(a.steps):
        j = torch.randperm(8)[:2]
        loss = step(model, opt, crops[j], [targets[k] for k in j])
        if i % 20 == 0:
            print(f"Schritt {i} Loss {loss:.2f} {(time.perf_counter() - t) / (i + 1):.2f} s/Schritt", flush=True)
    path = ROOT / "data/models/selftest"
    model.save_pretrained(path)

    # Neu laden und über denselben Weg wie evaluate.py suchen
    from evaluate import match
    found = {}
    for name, m in (("vorher", detect.load()), ("nachher", detect.load(str(path)))):
        tp = fp = 0
        for crop, b in zip(crops, targets):
            image = Image.fromarray((crop * 255).round().byte().permute(1, 2, 0).numpy())
            xyxy = torch.cat([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1) * TILE
            hit = match(detect.detect(m, image, min_score=0.5)[0], xyxy)
            tp, fp = tp + sum(hit), fp + len(hit) - sum(hit)
        found[name] = tp
        print(f"{name}: {tp} von {sum(map(len, targets))} Personen ab Sicherheit 0,5, {fp} Fehlalarme")
    assert found["nachher"] >= 0.9 * sum(map(len, targets)), "Auswendiglernen hat nicht geklappt"


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--out", default="data/models/v1")
    a.add_argument("--epochs", type=int, default=30)
    a.add_argument("--images", type=int, default=4, help="Bilder pro Schritt")
    a.add_argument("--crops", type=int, default=4, help="Ausschnitte pro Bild")
    a.add_argument("--lr", type=float, default=1e-4)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--save-every", type=int, default=5)
    a.add_argument("--workers", type=int, default=2)
    a.add_argument("--limit", type=int, help="nur die ersten n Bilder")
    a.add_argument("--resume", action="store_true")
    a.add_argument("--selftest", action="store_true")
    a.add_argument("--steps", type=int, default=150, help="nur für --selftest")
    a = a.parse_args()
    selftest(a) if a.selftest else main(a)
