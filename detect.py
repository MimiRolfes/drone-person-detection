"""Personensuche in großen Bildern: Kacheln, RT-DETR, Zusammenführen."""
import torch
from torchvision.ops import box_convert, nms
from torchvision.transforms.functional import pil_to_tensor
from transformers import RTDetrForObjectDetection

MODEL = "PekingU/rtdetr_r18vd"
REVISION = "ac77a11ff0170a41b771c03264987f8ce2b0d753"
PERSON = 0  # COCO-Klasse
TILE = 640  # Eingangsgröße des Modells
OVERLAP = 200  # größer als die größte Person in HERIDAL (190 px), so liegt jede in einer Kachel ganz drin
BATCH = 8 if torch.cuda.is_available() else 1  # auf dem M2 ist einzeln am schnellsten


def device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def load(path=MODEL):
    model = RTDetrForObjectDetection.from_pretrained(path, revision=REVISION if path == MODEL else None)
    return model.eval().to(device())


def starts(size, tile=TILE, overlap=OVERLAP):
    """Startpunkte der Kacheln; die letzte schließt bündig mit dem Bildrand ab."""
    if size <= tile:
        return [0]
    return [*range(0, size - tile, tile - overlap), size - tile]


def cut_off(boxes, x, y, w, h, tile=TILE, margin=2):
    """True für Boxen, die an einer Kachelkante im Bildinneren kleben.

    Die Nachbarkachel sieht dieselbe Person ganz, deshalb fliegt das Bruchstück raus.
    """
    return (
        ((boxes[:, 0] <= x + margin) & (x > 0))
        | ((boxes[:, 1] <= y + margin) & (y > 0))
        | ((boxes[:, 2] >= x + tile - margin) & (x + tile < w))
        | ((boxes[:, 3] >= y + tile - margin) & (y + tile < h))
    )


@torch.no_grad()
def forward(model, batch):
    out = model(pixel_values=batch.to(model.device).float() / 255)
    return out.logits[..., PERSON].sigmoid().float().cpu(), out.pred_boxes.float().cpu()


def detect(model, image, tiled=True, min_score=0.01, iou=0.5, limit=300):
    """PIL-Bild -> (Boxen xyxy in Bildpixeln, Sicherheitswerte), beste zuerst."""
    img = pil_to_tensor(image.convert("RGB"))
    _, h, w = img.shape
    if tiled:
        pos = [(x, y) for y in starts(h) for x in starts(w)]
        # Bilder kleiner als eine Kachel rechts/unten schwarz auffüllen
        img = torch.nn.functional.pad(img, (0, max(0, TILE - w), 0, max(0, TILE - h)))
        tiles = [img[:, y : y + TILE, x : x + TILE] for x, y in pos]
        scale = torch.tensor([TILE] * 4)
    else:
        pos = [(0, 0)]
        tiles = [torch.nn.functional.interpolate(img[None].float(), (TILE, TILE), mode="bilinear", antialias=True)[0]]
        scale = torch.tensor([w, h, w, h])

    all_boxes, all_scores = [], []
    for i in range(0, len(tiles), BATCH):
        scores, boxes = forward(model, torch.stack(tiles[i : i + BATCH]))
        for (x, y), s, b in zip(pos[i : i + BATCH], scores, boxes):
            keep = s >= min_score
            s, b = s[keep], box_convert(b[keep], "cxcywh", "xyxy") * scale + torch.tensor([x, y, x, y])
            if tiled:
                ok = ~cut_off(b, x, y, w, h)
                s, b = s[ok], b[ok]
            all_boxes.append(b)
            all_scores.append(s)
    boxes, scores = torch.cat(all_boxes), torch.cat(all_scores)
    boxes[:, 0::2] = boxes[:, 0::2].clamp(0, w)
    boxes[:, 1::2] = boxes[:, 1::2].clamp(0, h)
    keep = nms(boxes, scores, iou)[:limit]
    return boxes[keep], scores[keep]


if __name__ == "__main__":  # Selbsttest ohne Modell
    for size in (300, 640, 641, 2250, 3000, 4000):
        s = starts(size)
        assert s[0] == 0 and s[-1] + TILE >= size and all(b - a <= TILE - OVERLAP for a, b in zip(s, s[1:]))
        # jede 190-px-Person liegt in mindestens einer Kachel, ohne deren Innenkante zu berühren
        for p in range(max(1, size - 190)):
            b = torch.tensor([[p, 0, p + 190, 10]])
            if p + 190 <= size and p % 7 == 0:
                assert any(x <= p and p + 190 <= x + TILE and not cut_off(b, x, 0, size, TILE)[0] for x in s), (size, p)
    print("ok", len(starts(4000)) * len(starts(3000)), "Kacheln pro 4000x3000-Bild")
