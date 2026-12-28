# Drone person detection

Personen auf Drohnenbildern erkennen. Portfolio-Projekt und Vorstudie für eine Such- und Rettungsdrohne, nicht für echte Einsätze.

**Stand:** Daten aufgeteilt. Als Nächstes: Basismessung mit unverändertem RT-DETR R18.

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
