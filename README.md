# Drone person detection

Personen auf Drohnenbildern erkennen. Portfolio-Projekt und Vorstudie für eine Such- und Rettungsdrohne, nicht für echte Einsätze.

**Stand:** Basismessung mit unverändertem RT-DETR R18 fertig, Trainingsskript auf dem Mac getestet. Als Nächstes: Nachtraining auf der Cloud-GPU.

## Daten

[HERIDAL im VOC-Format](https://zenodo.org/records/5662351) (8,3 GB, CC BY 3.0). Die Bilder liegen nicht im Repo.

```bash
mkdir -p data/raw
curl -fL -C - -o data/raw/heridal.zip https://zenodo.org/api/records/5662351/files/heridal_keras_retinanet_voc.zip/content
md5 data/raw/heridal.zip   # c2b625ae986898a870b9d8a907aefe45
python3 split.py           # schreibt splits.csv
```

Die mitgelieferte Aufteilung wird nicht benutzt: 65 der 101 Testbilder sind bytegleich auch im Training. `split.py` entfernt diese Duplikate und 37 Bilder ohne Annotation, legt [Orte mit zwei Kürzeln](https://arxiv.org/abs/2611.20127) zusammen und teilt nach ganzen Orten:

| Teil | Orte | Bilder | Personen | Bilder ohne Person |
|---|---|---|---|---|
| train | BRK, GOR, MED, VRD, ZRI | 989 | 2351 | 334 |
| val | BLA, BRA, CAP, RAK, SB | 275 | 329 | 107 |
| test | BLI, BRS, CAB, JAS, TRS | 318 | 411 | 120 |

Die Testdaten werden erst ganz am Schluss einmal ausgewertet.

## Basismessung (Validierung)

Unverändertes [RT-DETR R18](https://huggingface.co/PekingU/rtdetr_r18vd) (Apache 2.0), 275 Bilder, 329 Personen. Treffer ab IoU 0,5. Schwelle: bester F2-Wert auf der Validierung, F2 gewichtet Recall stärker als Precision.

| | Schwelle | Recall | Precision | Fehlalarme/Bild | AP50 | mAP 50-95 | Zeit/Bild (M2) |
|---|---|---|---|---|---|---|---|
| ganzes Bild verkleinert | 0,10 | 26,1 % | 8,6 % | 3,31 | 9,4 % | 5,4 % | 0,2 s |
| 63 Kacheln (640 px, 200 px Überlappung) | 0,34 | 41,3 % | 33,7 % | 0,97 | 30,5 % | 19,0 % | 6,4 s |

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python evaluate.py --name basis-ohne-kacheln --no-tiles
.venv/bin/python evaluate.py --name basis
```

## Nachtraining

`train.py` trainiert auf 640-px-Ausschnitten in Originalgröße, nur mit den Trainingsorten. Vier Ausschnitte pro Bild, jeder zweite enthält eine Person, falls das Bild welche hat. Der volle Lauf (30 Epochen) ist für eine Cloud-GPU gedacht: [kaggle.ipynb](kaggle.ipynb).

Regel, festgelegt vor dem Lauf: Es zählt der gespeicherte Stand mit dem höchsten AP50 auf der Validierung, danach die Schwelle mit dem besten F2-Wert.

```bash
.venv/bin/python train.py --selftest             # lernt 8 Ausschnitte auswendig, gut 1 Minute auf dem M2
.venv/bin/python train.py --out data/models/v1   # mit --resume nach einem Abbruch weiter
```
