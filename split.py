"""Teilt HERIDAL nach Orten in train/val/test und schreibt splits.csv.

Liest direkt aus data/raw/heridal.zip, entpackt nichts.
"""
import csv
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent
ZIP = ROOT / "data/raw/heridal.zip"
PREFIX = "heridal_keras_retinanet_voc"

# Gleiche Orte mit zwei Kürzeln, siehe https://arxiv.org/abs/2611.20127
ALIAS = {"GRO": "GOR", "MOB": "BLA"}
# Von Hand festgelegt, bevor ein Modell gelaufen ist. Danach nicht mehr ändern.
SPLIT = {
    "train": ["BRK", "GOR", "MED", "VRD", "ZRI"],
    "val": ["BLA", "BRA", "CAP", "RAK", "SB"],
    "test": ["BLI", "BRS", "CAB", "JAS", "TRS"],
}


def boxes(xml):
    return sorted(
        tuple(int(float(o.find("bndbox").findtext(k))) for k in ("xmin", "ymin", "xmax", "ymax"))
        for o in ET.fromstring(xml).findall("object")
    )


def main():
    split_of = {loc: s for s, locs in SPLIT.items() for loc in locs}
    assert len(split_of) == sum(map(len, SPLIT.values())), "Ort in mehreren Teilen"

    rows, seen, skipped = [], {}, Counter()
    with zipfile.ZipFile(ZIP) as z:
        names = set(z.namelist())
        # "train_" zuerst: von Duplikaten bleibt die Trainingskopie. Bei 3 Bildern weicht die
        # Personenzahl ab, dort sind die Trainingsboxen richtig (von Hand angesehen).
        for n in sorted((n for n in names if n.startswith(f"{PREFIX}/JPEGImages/") and n.endswith(".jpg")), reverse=True):
            stem = Path(n).stem
            xml = f"{PREFIX}/Annotations/{stem}.xml"
            if xml not in names:  # ohne Annotation ist unklar, ob Personen drauf sind
                skipped["ohne Annotation"] += 1
                continue
            info = z.getinfo(n)
            key = (info.CRC, info.file_size)
            loc = ALIAS.get(stem.split("_")[1], stem.split("_")[1])
            if key in seen:
                other, other_loc = seen[key]
                assert loc == other_loc, f"{stem} und {other}: gleiches Bild, anderer Ort"
                skipped["Duplikat"] += 1
                continue
            seen[key] = (stem, loc)
            rows.append((split_of[loc], loc, stem, len(boxes(z.read(xml)))))

    rows.sort()
    with open(ROOT / "splits.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["split", "location", "image", "persons"])
        w.writerows(rows)

    print("Übersprungen:", dict(skipped))
    for s in SPLIT:
        p = [r[3] for r in rows if r[0] == s]
        print(f"{s:5} {len(p):5} Bilder {sum(p):5} Personen {p.count(0):4} ohne Person")


if __name__ == "__main__":
    main()
