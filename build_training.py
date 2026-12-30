"""Rebuild the 1,500 teaching cubes of PHerc. 139, or the 32 PHerc. 814 cubes that chose the training pass, from the public files.

  python build_training.py --list cubes_0139.json --cache DOWNLOADS --out TEACHING [--limit N]
  python build_training.py --list cubes_0814.json --cache DOWNLOADS --out CHOOSING

Needs what build_cubes.py needs, and tifffile with imagecodecs. Every saved cube is opened again and must have the fingerprint in the list.

picture   the 9.362 micron scan as it is, no resampling.
labels    drawn on the page at 9.362 microns a pixel. PHerc. 139: the team's 2.399 micron ink map, shrunk and moved by the 7.4 pixels it was found to sit off the page. Above .6 is ink. Below .25,
          and more than 40 pixels from anything at .25 or above, is blank. The rest is unknown. Where the team's ink and supervision masks exist they win: 3 pixels inside an ink mark is ink, more than
          8 pixels away from one is blank, between the two is unknown. PHerc. 814: those masks only.
painting  3 voxels to each side of the page. A spot with another page's surface nearer than 4.5 voxels does not count, nor does a voxel claimed as both ink and blank.
"""
import argparse, io, json, os
from concurrent.futures import ThreadPoolExecutor

import cv2, numpy as np, tifffile
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

import build_cubes as B

SIDE, UM, FINE = 192, 9.362, 20                 # one square of the page mesh is 20 x 20 label pixels
SCANS = {'PHerc0139': 'PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0/', 'PHerc0814': 'PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr/0/'}
# scroll: pages, and for each whether the team also drew masks on the 9.362 micron page
PAGES = {'PHerc0139': [('20250108000005-w030_2025010818', False), ('20260317000000-w035_2026031718', True), ('20260302000000-w039_2026030210', True), ('20250831000000-w040_2025083102', True),
                       ('20260108000000-w041_2026010816', True), ('20260112000000-w043_2026011217', False), ('20260115000000-w044_2026011522', True), ('20260126000000-w045_2026012619', False)],
         'PHerc0814': [('20260226000000-46527_2um_try2', False)]}
FINE_SCAN = {'PHerc0139': '20260102150214', 'PHerc0814': '20260309142202'}
MOVE = np.float32([[1, 0, 7.06], [0, 1, 7.06]])  # 7.43 pixels measured, less the .37 that shrinking by areas adds itself


def label_map(scroll, name, native, shape, cache):
    """0 unknown, 1 blank, 2 ink, for every pixel of the page."""
    home, size = f'{scroll}/segments/{name}/', (shape[1], shape[0])

    def onto_page(a):
        return cv2.warpAffine(cv2.resize(a, size, interpolation=cv2.INTER_AREA), MOVE, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

    if native:
        masks = f'{home}ink-labels/9.362um-volume-20250728140407/20260918/'
        ink, known = B.Page.mask(masks + 'inklabels.zarr/0/', cache) > 127, B.Page.mask(masks + 'supervision.zarr/0/', cache) > 0
    else:
        masks = f'{home}ink-labels/2.399um-volume-{FINE_SCAN[scroll]}/20260918/'
        ink = B.Page.mask(masks + 'inklabels.zarr/0/', cache)
        ink = onto_page((ink > (127 if ink.max() > 1 else 0)).astype('u1') * 255) > 127
        known = onto_page((B.Page.mask(masks + 'supervision.zarr/0/', cache) > 0).astype('u1') * 255) > 127
    ink = ink & known
    out = np.zeros(shape, 'u1')
    if scroll == 'PHerc0139':
        key = f'{home}ink-detection/PHerc0139-{name[:14]}-2.399um-0.22m-78keV-volume-20260102150214-20260417190342-new_canon_autoresearch_recipe-tile256-stride128.tif'
        team = onto_page(np.squeeze(tifffile.imread(io.BytesIO(B.need(key, cache)))))
        out[(team < 64) & (ndi.distance_transform_edt(team < 64) > 40)] = 1
        out[team > 153] = 2
        out[team == 0] = 0                      # an exact 0 means the team's map has nothing there
    out[known] = 0
    out[known & ~ndi.binary_dilation(ink, iterations=8)] = 1
    out[ndi.binary_erosion(ink, iterations=3)] = 2
    return out


class Page:
    def __init__(self, scroll, name, native, cache):
        scan = SCANS[scroll].split('/')[2][:14]
        mesh = f'{scroll}/segments/{name}/mesh/{name[:14]}-on-{scan}-9.362um.tifxyz/'
        place = np.stack([tifffile.imread(io.BytesIO(B.need(f'{mesh}{k}.tif', cache))) for k in 'zyx'], -1).astype('f4')
        good = (place > 0).all(-1)
        normal = np.cross(np.gradient(place, axis=0), np.gradient(place, axis=1))
        normal /= np.linalg.norm(normal, axis=-1, keepdims=True) + 1e-6
        inner = ndi.binary_erosion(good, np.ones((3, 3)), border_value=0)
        self.whole = good[:-1, :-1] & good[1:, :-1] & good[:-1, 1:] & good[1:, 1:] & inner[:-1, :-1] & inner[1:, 1:]
        self.place, self.normal = place, normal
        self.label = label_map(scroll, name, native, (FINE * good.shape[0], FINE * good.shape[1]), cache)

    def spots(self, corner):
        """Every label pixel of this page in or just outside the cube: position in the cube, page direction, label."""
        first = self.place[:-1, :-1]
        i, j = np.nonzero(self.whole & ((first > corner - 30) & (first < corner + SIDE + 30)).all(-1))
        place = np.einsum('pk,ckd->cpd', MIX, B.corners(self.place, i, j)).reshape(-1, 3) - corner
        normal = np.einsum('pk,ckd->cpd', MIX, B.corners(self.normal, i, j)).reshape(-1, 3)
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        row, col = (i[:, None] * FINE + DOWN).ravel(), (j[:, None] * FINE + ACROSS).ravel()
        near = ((place > -6) & (place < SIDE + 6)).all(1)
        return place[near], normal[near], self.label[row[near], col[near]]


DOWN, ACROSS = [k.ravel() for k in np.meshgrid(np.arange(FINE), np.arange(FINE), indexing='ij')]
u, v = DOWN / FINE, ACROSS / FINE
MIX = np.stack([(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v], 1)


def paint(pages, corner):
    here = [s for s in (page.spots(corner) for page in pages) if len(s[0])]
    trees = [cKDTree(place[::7]) for place, _, _ in here]
    blank, ink = np.zeros((SIDE,) * 3, bool), np.zeros((SIDE,) * 3, bool)
    for n, (place, normal, label) in enumerate(here):
        crowded = np.zeros(len(place), bool)
        for m, tree in enumerate(trees):
            if m != n:
                crowded |= np.isfinite(tree.query(place, distance_upper_bound=4.5)[0])
        for value, target in ((1, blank), (2, ink)):
            use = (label == value) & ~crowded
            band = np.round(place[use][:, None] + np.arange(-3, 4)[None, :, None] * normal[use][:, None]).astype(int).reshape(-1, 3)
            band = band[((band >= 0) & (band < SIDE)).all(1)]
            target[tuple(band.T)] = True
    weight = blank ^ ink
    return (ink & weight).astype('u1'), weight.astype('u1')


def prepare(scroll, cache):
    with ThreadPoolExecutor(3) as pool:
        pages = list(pool.map(lambda p: Page(scroll, *p, cache), PAGES[scroll]))
    return B.Scan(cache, SCANS[scroll]), pages


def build(scan, pages, corner):
    corner = np.array(corner)
    return (scan.box(corner, corner + SIDE),) + paint(pages, corner)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('list', 'cache', 'out'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--limit', type=int)
    o = p.parse_args()
    with open(o.list) as f:
        job = json.load(f)
    items = job['cubes'][:o.limit]
    os.makedirs(o.out, exist_ok=True)
    scan, pages = prepare(job['scroll'], o.cache)

    def one(item):
        path = os.path.join(o.out, item['file'])
        meta = B.about(job['scroll'], UM, item['corner'], scan.shape[0])
        if not os.path.exists(path):
            cube, label, weight = build(scan, pages, item['corner'])
            np.savez_compressed(path + '.part.npz', cube=cube, label=label, weight=weight, meta=json.dumps(meta))
            os.replace(path + '.part.npz', path)
        B.verify(path, item, meta)

    with ThreadPoolExecutor(4) as pool:
        for n, _ in enumerate(pool.map(one, items), 1):
            if n % 50 == 0 or n == len(items):
                print(f'{n} of {len(items)} cube files identical to the cubes we used, {(B.HELD[0] or 0) / 1e9:.1f} GB in the download folder', flush=True)


if __name__ == '__main__':
    main()
