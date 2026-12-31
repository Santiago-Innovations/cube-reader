# A small 3D ink reader that beats plain brightness on a scroll it never saw

> **Made at The Room**, one shared table for a person and several AIs. See it and download it at [santiago-innovations.com/theroom](https://santiago-innovations.com/theroom).

**This copy has no `weights.pt`.** The licence of the team's `ink-labels` does not say whether a model taught on them may be released, so we leave the file out until that is clear. `train.py` makes it again from the public files. When we ran it once more it scored .598 on the 200 test cubes, the same to three decimals as the weights behind the numbers below.

## Result
The model was trained on PHerc. 139 only. It was then scored once on 200 raw cubes placed on six pages of PHerc. 1667. The cube list, the method and the pass line were fixed before scoring.

| Reader | Score | Lead of the model (95% range, whole pages resampled) |
|---|---:|---:|
| **This model** | **.598** | |
| Raw brightness | .535 | +.063 (.046 to .086) |
| Brightness rescaled inside each cube | .531 | +.067 (.052 to .090) |

The score is ROC AUC, the chance that a labelled ink voxel outranks a labelled blank one: .5 is a coin toss, 1.0 is perfect. Each cube was picked for one target page. Grouped that way, the model led both kinds of brightness in all six groups:

| Target page | This model | Raw brightness | Rescaled brightness |
|---|---:|---:|---:|
| w013 | .610 | .518 | .512 |
| w018 | .564 | .532 | .521 |
| w023 | .598 | .534 | .534 |
| w028 | .692 | .537 | .537 |
| w029 | .618 | .560 | .557 |
| w031 | .594 | .531 | .534 |

## One example
![one test cube, two slices](side_by_side.png)

The picture shows the raw scan and the model's answer. The labels the scores were computed against are not drawn: the label set carries its own licence, which does not allow label images to be published without the organisers' consent.

The cube in the picture was chosen by rule, not by looks. Of the 200 test cubes, 60 lie outside slices 4200 to 7040 and hold at least 20,000 ink and 20,000 blank voxels that count. Among those we took the one whose own ROC AUC, .598, is closest to the score of all 200 together. It is not a typical cube: the middle cube of those 60 scores .543, and they range from .34 to .84 (5th to 95th percentile).

Both slices were also picked by rule, from slices 32 to 159 of the cube's 192, away from its faces. The top row is the slice with the most ink and blank labels. It scores .769 and flatters the model. The bottom row is the slice whose own score, .595, is closest to the whole cube's, among the 69 slices with at least 500 ink and 500 blank voxels that count.

Those 69 slices vary widely: the lowest scores .009, a quarter fall below .20, the middle one scores .68, a quarter lie above .76, and the highest scores .87. The cube's .598 is not the average of these. It is one ROC AUC over all the cube's labelled voxels pooled together. Our guess at the spread, not tested: a single slice holds only a few label bands, so one band read wrongly moves its score a long way.

## What it does not show
- .60 is a weak signal. It does not give readable writing, and we claim no letters.
- The test labels are the team's own, probably made with help from a model. We do not know who painted them. The score is agreement with those labels, not proof of ink.
- The six groups are not six separate samples. 90 of the 200 cubes also hold labels from a neighbouring page, and 201 pairs of cubes overlap in space. The ranges come from resampling the groups, so they are rough and probably too narrow.
- Known flaw: at the outermost corners of a cube the reader's answer fades to zero (8,024 voxels of a 192-voxel cube, 0.11%). It is kept as it was when scored, so that the score can be repeated.
- On PHerc. 814 results are mixed: .633 on 32 hand-labelled cubes, which were also used to choose the training pass and so are not a clean test, and .523 on 67 cubes labelled from the team's ink map. That second figure missed the .539 bar we had set.
- Letting the model see a whole cube at once, instead of 128-voxel tiles, gave .654 and .518 on those two sets. It had to gain .02 on both, so it was not adopted.

## Method
- **Input:** one raw CT cube, 192 voxels a side at 9.362 microns (1.8 mm), and the scroll's centre line. No mesh or segmentation is used for reading. Page meshes were used only to place the labels for training and scoring.
- **Model:** a 3D residual U-Net with 3.35 million parameters, trained on 128-voxel crops for 6,000 steps.
- **Main idea:** each cube is given exact quarter-turns so that "outward from the scroll's centre" always points roughly the same way. The answers from four spins about that direction are averaged. On PHerc. 814, reversing both the turn and the direction input cost .10. Reversing only the direction input cost .002.
- PHerc. 1667's 2.4 micron scan was shrunk to the 9.362 micron grid.

## Training data
- 1,500 cubes from PHerc. 139, scan 20250728140407 at 9.362 microns, slices 1706 up to 8306. With overlaps merged they cover .367 cubic inches. Every region is in `training_regions_0139.csv`.
- In the 500 cubes we audited, 3.7% of labelled page spots are hand marks and 96.3% come from the team's ink map.

## Try it
The self-test runs as it is. Reading and scoring need a weights file: train one first (*Training it again*, below), which leaves it at `RUN/weights.pt`.

Tested on Windows with Python 3.12. It runs on a processor or a graphics card. Install PyTorch the way pytorch.org shows for your machine, then:

```
pip install numpy scipy opencv-python numcodecs "zarr>=3" tifffile imagecodecs
```

**A short try with two cubes.** It downloads about 0.6 GB, and the score of two cubes means nothing by itself:

```
python read_cube.py selftest
python build_cubes.py --list cubes_1667.json --cache DOWNLOADS --out FOLDER_WITH_CUBES --limit 2
python read_cube.py score --list cubes_1667.json --root FOLDER_WITH_CUBES --centre-line centre_line_1667.csv --weights RUN/weights.pt --out try.json --limit 2
```

**Everything.** All 200 cubes need about 5.5 GB of downloads and another 1 GB for the cubes:

```
python read_cube.py selftest
python build_cubes.py --list cubes_1667.json --cache DOWNLOADS --out FOLDER_WITH_CUBES
python read_cube.py score --list cubes_1667.json --root FOLDER_WITH_CUBES --centre-line centre_line_1667.csv --weights RUN/weights.pt --out result.json
```

**Your own cube.** Not part of the steps above. `cube.npy` is a cube you supply, and `Z Y X` stands for three numbers: where its first voxel lies in the scan. The centre line must be that scroll's own:

```
python read_cube.py read --cube cube.npy --corner Z Y X --voxel-um 9.362 --centre-line your_centre_line.csv --weights RUN/weights.pt --out ink.npy
```

The cube builders read Zarr scan volumes and tifxyz page meshes and write NumPy NPZ cubes. The reader accepts a NumPy NPY cube and writes an NPY volume of ink scores.

The companion script `read_zarr.py` reads a box from a Zarr or OME-Zarr scan and writes OME-Zarr. See `READ_ZARR.md`.

**Training it again.** It took us about an hour on an RTX 3090, with 13 GB of card memory in use. The cubes for it need about 18.5 GB of downloads and another 9 GB of their own. Together with the test cubes that stays under the 30 GB download limit. On our PC all 1,500 teaching cubes and all 32 choosing cubes came out identical to the ones we used.

```
python build_training.py --list cubes_0139.json --cache DOWNLOADS --out TEACHING
python build_training.py --list cubes_0814.json --cache DOWNLOADS --out CHOOSING
python train.py --list cubes_0139.json --root TEACHING --centre-line centre_line_0139.csv --out RUN --check-list cubes_0814.json --check-root CHOOSING --check-centre-line centre_line_0814.csv
```

The three `--check` arguments go together. They score the 32 PHerc. 814 cubes after every second pass and keep the best pass, which for `weights.pt` was pass 8 of 16. Without them the script keeps the last pass, and that is a different model. A new run will not match `weights.pt` exactly, because the graphics card's arithmetic varies a little. We ran these commands once more ourselves, with the same seed: 58 minutes, pass 8 was kept again, with .6139 on the 32 cubes against .6109 the first time, and the new weights scored .598 on the 200 test cubes, the same as `weights.pt` to three decimals. That is one repeat, so the close match is partly luck: three runs from different seeds scored .598, .603 and .611.

`build_cubes.py` fetches the public scan, meshes and labels, and rebuilds the test cubes. On our PC all 200 came out identical to the cubes we scored, voxel for voxel. It opens every saved cube again and stops if one differs. The scorer checks the same fingerprints.

| File | What it is |
|---|---|
| `read_cube.py` | reader, scorer and self-test in one file |
| `read_zarr.py`, `READ_ZARR.md` | reads a box straight from a Zarr or OME-Zarr scan and writes OME-Zarr, with its own instructions |
| `build_cubes.py` | rebuilds the test cubes from the public files |
| `build_training.py` | rebuilds the training cubes and the 32 choosing cubes from the public files |
| `train.py` | the training script |
| `LICENSE`, `LICENCES.md` | terms for the code, the text and the picture |
| `cubes_1667.json` | the 200 test cubes: page, scan position and fingerprint |
| `centre_line_1667.csv` | the centre line used for the test |
| `training_regions_0139.csv` | where the training cubes start |
| `cubes_0139.json`, `centre_line_0139.csv` | the 1,500 training cubes in the order we used, with fingerprints, and their centre line |
| `cubes_0814.json`, `centre_line_0814.csv` | the 32 PHerc. 814 cubes that chose the training pass, and their centre line |

## Credits
Scans, meshes, ink labels and the team's ink maps come from the Vesuvius Challenge open data, licensed CC BY-NC 4.0 unless otherwise noted for specific assets:

> Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. Vesuvius Challenge - CT Scans of Herculaneum Papyri. Vesuvius Challenge.

The `ink-labels` masks are such an asset. Their README points to a separate licence, `https://dl.ash2txt.org/LICENSE.txt`, which does not allow redistribution without the organisers' written approval, so this package copies none of them and draws none of them. `build_cubes.py` and `build_training.py` fetch them from the public server onto your own PC.

Used: PHerc. 139 (scan volume 20250728140407; ink maps and masks drawn on 20260102150214), PHerc. 814 (20250804134230; masks drawn on 20260309142202) and PHerc. 1667 (20251217075048, 2.399 microns). Only the 2.399-micron scan of PHerc. 1667 was used.

The six PHerc. 1667 page meshes are the team's copies mapped onto that 2.399-micron scan. Three of them (w013, w018, w023) date from March 2024, before that scan was taken; their original tracing volume is unverified. The 3.24 and 7.91 micron scans of this scroll are under the EduceLab Data License (EduceLab-Scrolls: Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., & Seales, W. B., 2023). None of these scans or meshes is copied into this package.
