"""Read ink in any box of a scan and save it as OME-Zarr, so that it opens beside the scan in the community viewers. Same net and same steps as read_cube.py, which must lie in the same folder.

  python read_zarr.py --scan SCAN.zarr/0 --corner Z Y X --size DZ DY DX --voxel-um 9.362 --centre-line centre_line_0139.csv --out ink.zarr

scan       one level of a Zarr or OME-Zarr scan on disk: one byte a voxel, z y x order
corner     the first voxel of the box, on that level's own grid; the centre line must be on the same grid
ink.zarr   OME-Zarr 0.4, one level, one byte a voxel, 0 to 255: the reader's answer times 255. The place of the box in the scan is in its metadata.

The box is read in cubes of 192 voxels, the size the reader was tested with. The middle 128 of each are kept, so cubes meet without a seam from their faces. It never downloads.
"""
import argparse, itertools, os, sys

import numpy as np
import torch
import zarr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import read_cube

CORE, EDGE = 128, 32


def boxes(size):
    """Pieces of at most 128 voxels a side that fill the box."""
    return list(itertools.product(*[[(a, min(a + CORE, n)) for a in range(0, n, CORE)] for n in size]))


def read_box(scan, corner, size, voxel_um, line, net, device, keep):
    corner, size = np.array(corner), np.array(size)
    if (corner < 0).any() or (size < 1).any() or (corner + size > scan.shape).any():
        raise SystemExit(f'the box does not lie inside the scan, which has {scan.shape} voxels')
    work = boxes(size)
    for n, piece in enumerate(work):
        a, b = (np.array(v) for v in zip(*piece))
        # always a full cube of 192; past the end of the scan it is filled with air
        low = corner + a - EDGE
        cube = np.zeros((CORE + 2 * EDGE,) * 3, 'u1')
        first, last = np.maximum(low, 0), np.minimum(low + cube.shape, scan.shape)
        cube[tuple(slice(p, q) for p, q in zip(first - low, last - low))] = scan[tuple(slice(p, q) for p, q in zip(first, last))]
        if cube.any():
            ink = read_cube.read(net, cube, low.tolist(), voxel_um, line, device)
            ink = np.where(cube > 0, ink, 0)                # no answer where the scan is empty
            keep[tuple(slice(p, q) for p, q in zip(a, b))] = np.rint(ink[tuple(slice(EDGE, EDGE + q - p) for p, q in zip(a, b))] * 255).astype('u1')
        print(n + 1, 'of', len(work), 'cubes read', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--scan', required=True)
    p.add_argument('--corner', type=int, nargs=3, required=True)
    p.add_argument('--size', type=int, nargs=3, required=True)
    p.add_argument('--voxel-um', type=float, required=True)
    p.add_argument('--centre-line', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--weights', default=read_cube.WEIGHTS)
    p.add_argument('--cpu', action='store_true')
    a = p.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f'{a.out} is already there; nothing is overwritten')
    scan = zarr.open_array(a.scan, mode='r')
    if scan.ndim != 3 or scan.dtype != np.uint8:
        raise SystemExit(f'the scan must have three axes and one byte a voxel, this one has {scan.ndim} and {scan.dtype}')
    device = torch.device('cuda' if torch.cuda.is_available() and not a.cpu else 'cpu')
    group = zarr.open_group(a.out, mode='w-', zarr_format=2)
    where = dict(type='translation', translation=[c * a.voxel_um for c in a.corner])
    group.attrs['multiscales'] = [dict(version='0.4', name='ink', axes=[dict(name=k, type='space', unit='micrometer') for k in 'zyx'],
                                       datasets=[dict(path='0', coordinateTransformations=[dict(type='scale', scale=[a.voxel_um] * 3), where])])]
    group.attrs['ink'] = dict(scan=a.scan, corner_zyx=a.corner, voxel_um=a.voxel_um, value='reader answer times 255')
    keep = group.create_array('0', shape=tuple(a.size), chunks=(CORE,) * 3, dtype='u1', fill_value=0, chunk_key_encoding=dict(name='v2', separator='/'))
    read_box(scan, a.corner, a.size, a.voxel_um, read_cube.load_line(a.centre_line), read_cube.load_net(a.weights, device), device, keep)
