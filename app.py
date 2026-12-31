"""Demo: Bild hochladen, Personen suchen, Markierungen mit Sicherheitswert ansehen.

    python app.py                                # nachtrainiertes Modell
    python app.py --model PekingU/rtdetr_r18vd   # unverändertes Modell, lädt es bei Bedarf herunter
"""
import argparse
import time
from pathlib import Path

import gradio as gr
from PIL import Image, ImageDraw, ImageOps

import detect

THRESHOLD = 0.34  # auf der Validierung gewählt


def search(image, threshold):
    if image is None:
        raise gr.Error("Bitte zuerst ein Bild hochladen.")
    image = ImageOps.exif_transpose(image).convert("RGB")
    t = time.perf_counter()
    boxes, scores = detect.detect(MODEL, image)
    found = image, list(zip(boxes.tolist(), scores.tolist())), time.perf_counter() - t
    return found, *show(found, threshold)


def crop(image, box):
    """Quadratischer Ausschnitt um einen Fund, mindestens 150 px breit."""
    x1, y1, x2, y2 = box
    half, x, y = max(75, x2 - x1, y2 - y1), (x1 + x2) / 2, (y1 + y2) / 2
    out = image.crop([round(v) for v in (x - half, y - half, x + half, y + half)])
    f = 400 / out.width
    out = out.resize((400, 400))
    ImageDraw.Draw(out).rectangle([(v - o + half) * f for v, o in zip((x1 - 3, y1 - 3, x2 + 3, y2 + 3), (x, y, x, y))], outline="red", width=2)
    return out


def place(frame, width, height, taken, image_width, image_height):
    """Nächster freier Platz für die Beschriftung über dem Rahmen, sonst darunter."""
    x = min(max(0, frame[0]), max(0, image_width - width))
    for y, step in ((frame[1] - height, -height / 4), (frame[3], height / 4)):
        while 0 <= y <= image_height - height:
            if all(x >= t[2] or x + width <= t[0] or y >= t[3] or y + height <= t[1] for t in taken):
                return x, y, x + width, y + height
            y += step
    return x, 0, x + width, height


def show(found, threshold):
    """Zeichnet die Funde ab der Schwelle, ohne das Modell neu zu starten."""
    if found is None:
        return None, [], ""
    image, hits, seconds = found
    hits = [(b, s) for b, s in hits if s >= threshold]
    marked, crops = image.copy(), []
    draw = ImageDraw.Draw(marked)
    unit = max(image.size) / 1000  # Strich und Schrift bleiben auch im verkleinerten Bild lesbar
    pad, size = 3 * unit, max(10, 14 * unit)
    frames = [(x1 - pad, y1 - pad, x2 + pad, y2 + pad) for (x1, y1, x2, y2), _ in hits]
    names, labels = [], []
    for n, (frame, (box, s)) in enumerate(zip(frames, hits), 1):
        name = f"{n}: {s * 100:.0f} %"
        crops.append((crop(image, box), name))
        names.append(name)
        width = draw.textlength(name, font_size=size) + pad
        label = place(frame, width, 1.3 * size, frames + labels, image.width, image.height)
        labels.append(label)
        # Linien zuerst, damit sie unter allen Beschriftungen liegen
        draw.line([(frame[0] + frame[2]) / 2, (frame[1] + frame[3]) / 2, label[0] + width / 2, (label[1] + label[3]) / 2], fill="red", width=max(1, round(unit)))
    for name, label in zip(names, labels):
        draw.rectangle(label, fill="red")
        draw.text((label[0] + pad / 2, label[1]), name, fill="white", font_size=size)
    for frame, (box, _) in zip(frames, hits):
        x1, y1, x2, y2 = map(round, box)
        marked.paste(image.crop((x1, y1, x2, y2)), (x1, y1))  # keine Linie über einer Person
        draw.rectangle(frame, outline="red", width=max(1, round(2 * unit)))
    count = f"**{len(hits)} {'Fund' if len(hits) == 1 else 'Funde'}** ab {threshold * 100:.0f} % Sicherheit"
    text = f"{count}, Suche {seconds:.1f} s".replace(".", ",")
    if not hits:
        text += ". Das heißt nicht, dass niemand auf dem Bild ist."
    return marked, crops, text


with gr.Blocks(title="Personensuche auf Drohnenbildern", analytics_enabled=False) as demo:
    gr.Markdown("# Personensuche auf Drohnenbildern\nVorstudie, nicht für echte Einsätze. Das Modell übersieht Personen und meldet falsche.")
    found = gr.State()
    with gr.Row():
        with gr.Column(scale=1):
            image = gr.Image(type="pil", sources=["upload"], label="Drohnenbild")
            threshold = gr.Slider(0.05, 0.95, THRESHOLD, step=0.01, label="Mindest-Sicherheit", info="Niedriger: weniger übersehen, mehr Fehlalarme")
            button = gr.Button("Personen suchen", variant="primary")
        with gr.Column(scale=2):
            text = gr.Markdown()
            marked = gr.Image(label="Funde", format="jpeg", interactive=False, buttons=["download", "fullscreen"])
            crops = gr.Gallery(label="Funde vergrößert", columns=4, object_fit="contain", interactive=False, buttons=["fullscreen"])
    out = [marked, crops, text]
    button.click(search, [image, threshold], [found, *out])
    threshold.release(show, [found, threshold], out, show_progress="hidden")
    # neues Bild: alte Funde weg, damit sie nicht zum falschen Bild gehören
    image.change(lambda: (None, None, [], ""), None, [found, *out], show_progress="hidden")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--model", default=str(Path(__file__).parent / "data/models/v1/epoch-10"))
    a = a.parse_args()
    if a.model != detect.MODEL and not Path(a.model).is_dir():
        raise SystemExit(f"{a.model} fehlt. Erst nachtrainieren (siehe README) oder --model {detect.MODEL} angeben.")
    # ein Rahmen am oberen Rand und ein belegter Platz: Beschriftung weicht aus
    assert place((50, 0, 60, 10), 20, 10, [(50, 0, 60, 10)], 100, 100) == (50, 10, 70, 20)
    assert place((50, 50, 60, 60), 20, 10, [(50, 40, 60, 60)], 100, 100) == (50, 30, 70, 40)
    MODEL = detect.load(a.model)
    detect.detect(MODEL, Image.new("RGB", (1280, 1280)))  # Aufwärmen, sonst dauert die erste Suche länger
    demo.launch()
