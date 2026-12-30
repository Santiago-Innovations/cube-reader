"""Rebuild the 200 test cubes of PHerc. 1667 from the public files, so that the score can be repeated.

  python build_cubes.py --list cubes_1667.json --cache DOWNLOADS --out FOLDER_WITH_CUBES [--limit N]
  python read_cube.py score --list cubes_1667.json --root FOLDER_WITH_CUBES --centre-line centre_line_1667.csv --out result.json

Needs numpy, scipy, opencv-python, numcodecs and zarr 3. All 200 cubes need about 5.5 GB of downloads, kept in DOWNLOADS so that a second run fetches nothing. It stops at 30 GB.

picture  the 2.399 micron scan, stored four times smaller, resampled to 9.362 microns. Cube corners count voxels of that 9.362 micron grid.
labels   the team's ink and supervision masks on six pages, at 9.6 microns a pixel. Certain ink lies 3 pixels inside an ink mark, certain blank more than 8 pixels away from one.
         Every certain spot is placed in the scan by the page mesh and painted 3 voxels to each side of the page.
overlap  pages can touch or repeat each other. Measured straight across the sheet: 30 to 80 microns apart, the spot does not count. Under 30 microns it is the same sheet: if the
         two pages disagree the spot does not count, if they agree only the first page paints it. A voxel claimed as both ink and blank does not count.
"""
import argparse, hashlib, json, os, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

import cv2, numcodecs, numpy as np, zarr
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

BUCKET = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'
SCAN = 'PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/2/'
PAGES = ['20240304141531-w013_20240304141531_flatboi', '20240304144031-w018_20240304144031_flatboi', '20240304161941-w023_20240304161941_flatboi',
         '20251208130119-w028_20251208130119156_flatboi', '20251212185248-w029_20251212185248662_flatboi', '20251223230000-w031_2025122323_flatboi']
SIDE, GRID_UM, SCAN_UM = 192, 9.362, 2.399
FINE = 6            # every square of the page mesh is split 6 x 6 before it is painted
CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


# ---- downloads: plain public files, each fetched once, never more than the cap in one cache folder
CAP, HELD, GATE = 30e9, [None], threading.Lock()


def reserve(size, cache):
    with GATE:
        if HELD[0] is None:                     # what earlier runs left in the folder counts too
            HELD[0] = sum(os.path.getsize(os.path.join(d, f)) for d, _, files in os.walk(cache) for f in files)
        if HELD[0] + size > CAP:
            raise SystemExit(f'download cap of {CAP / 1e9:.0f} GB reached; nothing more is fetched')
        HELD[0] += size


def get(key, cache):
    path = os.path.join(cache, *key.split('/'))
    if os.path.exists(path):
        with open(path, 'rb') as f:
            return f.read()
    if os.path.exists(path + '.none'):
        return None
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for attempt in range(5):
        try:
            with urllib.request.urlopen(BUCKET + key, timeout=60) as r:
                size = int(r.headers['Content-Length'])
                reserve(size, cache)            # asked before the file is read
                data = r.read()
            if len(data) != size:
                raise OSError('the file came down short')
            break
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):            # the scan stores no file for empty air
                open(path + '.none', 'w').close()
                return None
            if attempt == 4:
                raise
        except OSError:
            if attempt == 4:
                raise
        time.sleep(1 + attempt)
    part = f'{path}.{threading.get_ident()}'
    with open(part, 'wb') as f:
        f.write(data)
    try:
        os.replace(part, path)
    except PermissionError:                     # Windows: another thread fetched the same file and is reading it
        if os.path.getsize(path) != len(data):
            raise
    return data


def need(key, cache):
    data = get(key, cache)
    if data is None:
        raise FileNotFoundError(BUCKET + key)
    return data


# ---- the scan
class Scan:
    def __init__(self, cache, home=SCAN):
        head = json.loads(need(home + '.zarray', cache))
        assert head['dtype'] == '|u1'
        self.home, self.cache, self.shape = home, cache, head['shape']
        self.block, self.sep = np.array(head['chunks']), head.get('dimension_separator', '.')
        self.codec = numcodecs.get_codec(head['compressor']) if head['compressor'] else None
        self.pool = ThreadPoolExecutor(12)

    def one(self, k):
        data = get(self.home + self.sep.join(map(str, k)), self.cache) if min(k) >= 0 else None
        return None if data is None else np.frombuffer(self.codec.decode(data) if self.codec else data, 'u1').reshape(self.block)

    def box(self, low, high):
        out = np.zeros(high - low, 'u1')
        first, last = low // self.block, (high - 1) // self.block
        keys = [tuple(int(v) for v in first + k) for k in np.ndindex(*(last - first + 1))]
        for k, data in zip(keys, self.pool.map(self.one, keys)):
            if data is not None:
                start = np.array(k) * self.block
                a, b = np.maximum(low, start), np.minimum(high, start + self.block)
                out[tuple(map(slice, a - low, b - low))] = data[tuple(map(slice, a - start, b - start))]
        return out

    def picture(self, corner):
        ratio = GRID_UM / (4 * SCAN_UM)
        turn, first = np.eye(3) * ratio, np.full(3, .5 * ratio - .5)
        ends = np.array([corner, corner + SIDE - 1]) @ turn + first
        low, high = np.floor(ends[0]).astype(int) - 14, np.ceil(ends[1]).astype(int) + 15
        grey = ndi.affine_transform(self.box(low, high).astype('f4'), turn, offset=corner @ turn + first - low, output_shape=(SIDE,) * 3, order=1, mode='nearest', output=np.float32)
        return np.clip(np.round(grey), 0, 255).astype('u1')


# ---- the pages
def corners(a, i, j):
    return np.stack([a[i, j], a[i + 1, j], a[i, j + 1], a[i + 1, j + 1]], 1)


u, v = [k.ravel() / FINE for k in np.meshgrid(np.arange(FINE), np.arange(FINE), indexing='ij')]
MIX = np.stack([(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v], 1)


class Page:
    def __init__(self, name, cache):
        home = f'PHerc1667/segments/{name}/'
        mesh = home + f'mesh/{name[:14]}-on-20251217075048-2.399um.tifxyz/'
        masks = home + 'ink-labels/2.399um-volume-20251217075048/20260918/'
        place = np.stack([cv2.imdecode(np.frombuffer(need(f'{mesh}{k}.tif', cache), 'u1'), cv2.IMREAD_UNCHANGED) for k in 'zyx'], -1).astype('f8')
        good = (place > 0).all(-1)
        place = (place + .5) * SCAN_UM / GRID_UM - .5
        normal = np.cross(np.gradient(place, axis=0), np.gradient(place, axis=1))
        normal /= np.linalg.norm(normal, axis=-1, keepdims=True) + 1e-9
        ink, known = [self.mask(f'{masks}{k}.zarr/2/', cache) for k in ('inklabels', 'supervision')]
        known = known > 0
        ink = ((ink > 127) & known).astype('u1')
        spot = np.zeros(known.shape, 'u1')                                                    # 0 not certain, 1 blank, 2 ink
        spot[known & (cv2.dilate(ink, CROSS, iterations=8, borderValue=0) == 0)] = 1
        spot[cv2.erode(ink, CROSS, iterations=3, borderValue=0) > 0] = 2

        inner = ndi.binary_erosion(good, np.ones((3, 3)), border_value=0)
        whole = good[:-1, :-1] & good[1:, :-1] & good[:-1, 1:] & good[1:, 1:] & inner[:-1, :-1] & inner[1:, 1:]
        h, w = good.shape
        row = np.minimum((np.arange((h - 1) * FINE) / FINE * spot.shape[0] / h).astype(int), spot.shape[0] - 1)
        col = np.minimum((np.arange((w - 1) * FINE) / FINE * spot.shape[1] / w).astype(int), spot.shape[1] - 1)
        spot = spot[np.ix_(row, col)].reshape(h - 1, FINE, w - 1, FINE)
        i, j = np.nonzero(whole & (spot.max((1, 3)) > 0))
        self.spot = spot.transpose(0, 2, 1, 3)[i, j].reshape(-1, FINE * FINE)
        self.place, self.normal = corners(place, i, j).astype('f4'), corners(normal, i, j).astype('f4')
        self.middle = corners(place, i, j).mean(1).astype('f4')
        self.nodes, self.node_normal = place[inner].astype('f4'), normal[inner].astype('f4')
        self.tree = cKDTree(place[inner])

    @staticmethod
    def mask(key, cache):
        need(key + 'zarr.json', cache)
        need(key + 'c/0/0', cache)                                                            # the whole mask is one file
        return np.asarray(zarr.open(os.path.join(cache, *key.strip('/').split('/')), mode='r'))

    def spots(self, low, high):
        """Certain spots inside a box: position, page direction, ink (2) or blank (1)."""
        near = np.flatnonzero(((self.middle > low - 6) & (self.middle < high + 6)).all(1))
        place = np.einsum('pk,ckd->cpd', MIX, self.place[near]).reshape(-1, 3)
        normal = np.einsum('pk,ckd->cpd', MIX, self.normal[near]).reshape(-1, 3)
        spot = self.spot[near].ravel()
        keep = (spot > 0) & ((place > low) & (place < high)).all(1)
        return place[keep], normal[keep] / (np.linalg.norm(normal[keep], axis=1, keepdims=True) + 1e-9), spot[keep]

    def gaps(self, points):
        """Which points face this page, and how far away it is straight across the sheet, in microns."""
        far, k = self.tree.query(points, distance_upper_bound=12)
        i = np.flatnonzero(np.isfinite(far))
        k = k[i]
        gap = np.abs(((points[i] - self.nodes[k]) * self.node_normal[k]).sum(1)) * GRID_UM
        aside = np.sqrt(np.maximum((far[i] * GRID_UM) ** 2 - gap ** 2, 0))
        return i[aside < 60], gap[aside < 60]


def paint(pages, corner):
    here = {n: page.spots(corner - 12., corner + SIDE + 12.) for n, page in enumerate(pages)}
    here = {n: s for n, s in here.items() if len(s[0])}
    trees = {n: cKDTree(s[0]) for n, s in here.items()}
    blank, ink, out = [np.zeros((SIDE,) * 3, bool) for _ in range(3)]
    for n, (place, normal, spot) in here.items():
        drop, twin = np.zeros(len(place), bool), np.zeros(len(place), bool)
        for m, other in enumerate(pages):
            if m == n:
                continue
            i, gap = other.gaps(place)
            drop[i[(gap >= 30) & (gap <= 80)]] = True
            if m in here:
                same = i[gap < 30]
                far, k = trees[m].query(place[same], distance_upper_bound=4)
                found = np.isfinite(far)
                same, differ = same[found], here[m][2][k[found]] != spot[same[found]]
                drop[same[differ]] = True
                twin[same[~differ]] |= m < n
        for target, chosen in ((blank, (spot == 1) & ~drop & ~twin), (ink, (spot == 2) & ~drop & ~twin), (out, drop)):
            band = (place[chosen] - corner)[:, None] + np.arange(-3, 4)[None, :, None] * normal[chosen][:, None]
            band = np.round(band).astype(int).reshape(-1, 3)
            band = band[((band >= 0) & (band < SIDE)).all(1)]
            target[tuple(band.T)] = True
    weight = (blank ^ ink) & ~out
    return (ink & weight).astype('u1'), weight.astype('u1')


def fingerprint(cube, label, weight):
    return hashlib.sha256(cube.tobytes() + label.tobytes() + weight.tobytes()).hexdigest()


def about(scroll, voxel_um, corner, height):
    """What a cube file says about itself."""
    corner = [int(v) for v in corner]
    return dict(scroll=scroll, voxel_um=voxel_um, z_lo=corner[0], z_hi=corner[0] + SIDE, corner=corner, vol_height=int(height))


def verify(path, item, expected):
    """Open the saved file and stop unless its contents, and what it says about itself, are those of the cube in the list."""
    with np.load(path, allow_pickle=False) as d:
        found, meta = fingerprint(d['cube'], d['label'], d['weight']), json.loads(str(d['meta']))
    if found != item['sha256'] or any(k not in meta or meta[k] != v for k, v in expected.items()):
        raise SystemExit(f'{path} is not the cube the list describes. If it is an old file, move it away and run again.')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--list', required=True)
    p.add_argument('--cache', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--limit', type=int)
    o = p.parse_args()
    with open(o.list) as f:
        items = json.load(f)['cubes'][:o.limit]
    os.makedirs(o.out, exist_ok=True)
    scan, pages, kept = Scan(o.cache), [Page(n, o.cache) for n in PAGES], 0
    for n, item in enumerate(items):
        path, corner = os.path.join(o.out, item['file']), np.array(item['corner'])
        meta = about('PHerc1667', GRID_UM, item['corner'], scan.shape[0] * 4 * SCAN_UM / GRID_UM)
        if os.path.exists(path):
            kept += 1
        else:
            cube, (label, weight) = scan.picture(corner), paint(pages, corner)
            np.savez_compressed(path + '.part.npz', cube=cube, label=label, weight=weight, meta=json.dumps(meta))
            os.replace(path + '.part.npz', path)
        verify(path, item, meta)                 # always the file on the disk, whether it is new or was already there
        if n % 10 == 9 or n + 1 == len(items):
            print(f'{n + 1} of {len(items)} cube files identical to the cubes we scored ({kept} were already there), {(HELD[0] or 0) / 1e9:.1f} GB in the download folder', flush=True)


if __name__ == '__main__':
    main()
