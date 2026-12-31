# Read ink straight from an OME-Zarr scan

`read_zarr.py` goes in the same folder as the cube reader's `read_cube.py`. It uses the same net and the same steps. The difference is what goes in and what comes out:

- **Reads:** one level of a Zarr or OME-Zarr scan on disk, one byte a voxel, in z, y, x order. You name the box you want.
- **Writes:** the reader's answer as OME-Zarr 0.4, one level, one byte a voxel, 0 to 255. The place of the box in the scan is in its metadata, so it can be laid over the scan.

```
python read_zarr.py --scan SCAN.zarr/0 --corner Z Y X --size DZ DY DX --voxel-um 9.362 --centre-line your_centre_line.csv --weights RUN/weights.pt --out ink.zarr
```

`Z Y X` is the first voxel of the box and `DZ DY DX` its size, both on that level's own grid. The centre line must be that scroll's own, on the same grid. The box is read in cubes of 192 voxels, the size the reader was tested with, and the middle 128 of each are kept. It never downloads anything and does not overwrite an existing folder.

It needs a weights file, like `read_cube.py`: train one first, as the cube reader's README describes.

**Checked on December 31, 2026:** on one PHerc. 139 cube, the central 128 x 128 x 128 predictions matched `read_cube.py` after zeroing empty scan voxels and rounding to one byte. That checks the file format, not how well the reader finds ink; for that, see the cube reader's README.

The code is under the MIT License (`LICENSE`).
