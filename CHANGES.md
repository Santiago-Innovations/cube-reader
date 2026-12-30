# What differs from the package with weights

This is the December cube reader package without its weights file (Dec 29, 2026).

1. `weights.pt` is not here. The write-up says why, and the read and score commands name the file that `train.py` makes. The help text in `train.py` still mentions a `weights.pt` in this folder.
2. `LICENSE` and `LICENCES.md` are new.
3. `side_by_side.png` shows the raw scan and the model's answer. The labels are not drawn, because their licence does not allow label images to be made public without consent.
4. Code, lists, fingerprints and the picture are byte-for-byte those of the package with weights.
5. No label file and no labelled cube is in the package. `build_cubes.py` and `build_training.py` fetch the labels from the public server.
