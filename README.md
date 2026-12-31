# Drone person detection

Personen auf Drohnenbildern erkennen. Portfolio-Projekt und Vorstudie für eine Such- und Rettungsdrohne, nicht für echte Einsätze.

**Ergebnis:** Auf Testbildern von fünf Orten, die das Modell nie gesehen hat, findet es nach dem Nachtraining 81,0 % der Personen, vorher 35,0 %. Die Fehlalarme sinken von 0,93 auf 0,52 pro Bild.

## Demo

![Demo mit sechs Funden](docs/demo.jpg)

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
curl -fLO https://github.com/MimiRolfes/drone-person-detection/releases/download/v1/model-v1.zip   # 75 MB
unzip model-v1.zip                                     # legt data/models/v1/epoch-10 an
.venv/bin/python app.py                                # nachtrainiertes Modell
.venv/bin/python app.py --model PekingU/rtdetr_r18vd   # unverändertes Modell
```

Dann http://localhost:7860 öffnen, Bild hochladen, „Personen suchen“. Der Regler ändert die Mindest-Sicherheit, ohne neu zu suchen. Das Bild bleibt auf dem eigenen Rechner. Das nachtrainierte Modell gibt es als [Release v1](https://github.com/MimiRolfes/drone-person-detection/releases/tag/v1) (Apache 2.0), oder selbst trainieren: [Nachtraining](#nachtraining). Bild: HERIDAL (CC BY 3.0), Validierung, Markierungen ergänzt.

## Ergebnis auf den Testdaten

Einmalige Messung am 31.12.2026, 318 Bilder, 411 Personen. Modellstand und Schwelle standen vorher fest, danach wurde nichts mehr geändert. Beide Modelle mit denselben Kacheln, Schwelle 0,34, Treffer ab IoU 0,5.

| | Recall | Precision | Fehlalarme/Bild | AP50 | mAP 50-95 | Zeit/Bild (M2) |
|---|---|---|---|---|---|---|
| unverändert | 35,0 % | 32,7 % | 0,93 | 27,3 % | 12,7 % | 6,1 s |
| **nachtrainiert** | **81,0 %** | **66,9 %** | **0,52** | **79,8 %** | **47,2 %** | 7,4 s |

Recall nach Ort:

| Ort | Bilder | Personen | unverändert | nachtrainiert |
|---|---|---|---|---|
| BLI | 9 | 46 | 52,2 % | 84,8 % |
| BRS | 66 | 103 | 24,3 % | 58,3 % |
| CAB | 8 | 34 | 44,1 % | 82,4 % |
| JAS | 186 | 98 | 56,1 % | 93,9 % |
| TRS | 49 | 130 | 19,2 % | 87,7 % |

```bash
.venv/bin/python evaluate.py --name basis --split test --threshold 0.34 --final
.venv/bin/python evaluate.py --name v1-epoch-10 --model data/models/v1/epoch-10 --split test --threshold 0.34 --final
```

## Grenzen

- **Kein Einsatzwerkzeug.** Auf den Testdaten übersieht das Modell 78 von 411 markierten Personen. „0 Funde“ heißt nicht, dass niemand da ist.
- **Fehlalarme:** 0,52 pro Bild auf den Testdaten. Auf der Validierung waren es zum Beispiel Kleidung, Rucksäcke und Steine. Jeder Fund muss von einem Menschen geprüft werden.
- **Nur ein Datensatz.** Trainiert und gemessen auf HERIDAL. Andere Landschaften, Nacht, Schnee, Wärmebilder und andere Kameras sind nicht geprüft.
- **Schwankt nach Ort:** auf den Testdaten zwischen 58,3 % (BRS) und 93,9 % (JAS) gefundene Personen. Häufige Ursachen auf der Validierung sind Schatten und dicht stehende Gruppen.
- **Der Sicherheitswert ist keine Wahrscheinlichkeit.** Er wurde nicht kalibriert, 60 % heißt nicht „in 6 von 10 Fällen richtig“.
- **Nicht live:** mehrere Sekunden pro 4000x3000-Bild auf einem M2. Kein Video, keine Drohnensteuerung, keine Gesichtserkennung.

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

Die Testdaten wurden erst ganz am Schluss einmal ausgewertet.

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

Lauf vom 30.12.2026 auf Kaggle (Tesla T4, 30 Epochen, knapp 2,5 Stunden). Messung auf der Validierung mit denselben Kacheln wie oben:

| | Schwelle | Recall | Precision | Fehlalarme/Bild | AP50 | mAP 50-95 |
|---|---|---|---|---|---|---|
| unverändert | 0,34 | 41,3 % | 33,7 % | 0,97 | 30,5 % | 19,0 % |
| Epoche 1 | 0,68 | 67,2 % | 61,9 % | 0,49 | 57,9 % | 34,8 % |
| Epoche 5 | 0,57 | 72,3 % | 73,5 % | 0,31 | 69,6 % | 43,0 % |
| **Epoche 10 (gewählt)** | **0,34** | **84,2 %** | **61,7 %** | **0,63** | **77,6 %** | **50,4 %** |
| Epoche 15 | 0,50 | 78,7 % | 68,7 % | 0,43 | 75,8 % | 46,6 % |
| Epoche 20 | 0,29 | 82,7 % | 61,7 % | 0,61 | 75,9 % | 47,4 % |
| Epoche 25 | 0,28 | 84,2 % | 58,6 % | 0,71 | 75,6 % | 47,0 % |
| Epoche 30 | 0,38 | 83,0 % | 63,6 % | 0,57 | 76,1 % | 46,9 % |

Stand und Schwelle sind auf der Validierung ausgewählt, die Werte sind deshalb eher zu günstig. Zeit pro Bild: auf 31 Validierungsbildern direkt nacheinander gemessen, brauchen beide Modelle auf dem M2 rund 3 s (unverändert 3,0 s, nachtrainiert 3,2 s). Die 6,4 s oben stammen aus einem früheren, langsameren Lauf mit allen 275 Bildern. Auf der T4 sind es 1,8 s.

## Typische Fehler (Validierung, Epoche 10, Schwelle 0,34)

![20 typische Fehler](docs/fehler.jpg)

Grün: markierte Person. Türkis: Treffer. Rot: Box des Modells ohne Treffer. Ausschnitte aus HERIDAL (CC BY 3.0), Boxen ergänzt. Auswahl und Ursachen nach Augenschein, erzeugt mit `errors.py`.

| Nr. | Fehler | Ursache |
|---|---|---|
| 1–4 | Person verpasst und Fehlalarm | Box umfasst den Schatten mit, IoU unter 0,5 |
| 5, 6 | verpasst | Personen dicht beieinander, eine Box für mehrere |
| 7–9 | verpasst | dunkle Kleidung im Schatten, Sicherheitswert unter der Schwelle |
| 10 | verpasst | zwischen Baum und Felsen im Schatten, keine Box |
| 11 | Person verpasst und Fehlalarm | Markierung umfasst nur den Oberkörper, das Modell die ganze Person |
| 12 | verpasst | markiert ist gelber Stoff, im Ausschnitt ist keine Person erkennbar |
| 13–15 | Fehlalarm | Kleidung und Rucksäcke am Boden |
| 16–18 | Fehlalarm | Steine, überbelichtete Flecken, rotes Auto |
| 19, 20 | Fehlalarm laut Datensatz | echte Person, im Datensatz nicht markiert |

- Von 52 verpassten Personen haben 44 eine passende Box unterhalb der Schwelle. 39 der 52 stammen von einem Ort (BRA).
- Von 172 Fehlalarmen liegen 32 an einer markierten Person. Unter den übrigen 140 zeigen mindestens 12 eine echte, nicht markierte Person. Die Precision ist also etwas höher als gemessen; Recall zählt nur markierte Personen. Die Markierungen bleiben unverändert.
