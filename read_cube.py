"""Read ink from one raw CT cube. No mesh, no segmentation, nothing outside the cube except the scroll's centre line.

  python read_cube.py selftest
  python read_cube.py read  --cube cube.npy --corner Z Y X --voxel-um 9.362 --centre-line PHerc1667.csv --out ink.npy
  python read_cube.py score --list cubes.json --root FOLDER --centre-line PHerc1667.csv --out result.json [--limit N]

cube       (depth, height, width) grey values, z y x order, each side at most 2.5 mm
corner     scan position of cube[0, 0, 0]
centre     csv with header z,y,x: the line the sheet is wound around, on the same grid as corner
ink.npy    same shape as the cube, 0 to 1, higher = more like the ink the model was taught
cubes.json {"cubes": [{"file", "page", "corner": [z, y, x]}, ...]}; each file is an .npz with cube, label (0 or 1) and weight (above 0 where the label counts)
"""
import argparse, hashlib, itertools, json, math, os
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'weights.pt')
LIMIT_UM, TILE, STRIDE = 2500., 128, 64


class Block(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.conv1, self.gn1 = nn.Conv3d(a, b, 3, padding=1, bias=False), nn.GroupNorm(8, b)
        self.conv2, self.gn2 = nn.Conv3d(b, b, 3, padding=1, bias=False), nn.GroupNorm(8, b)
        self.skip = nn.Conv3d(a, b, 1, bias=False) if a != b else nn.Identity()

    def forward(self, x):
        return F.silu(self.gn2(self.conv2(F.silu(self.gn1(self.conv1(x))))) + self.skip(x))


class Net(nn.Module):
    def __init__(self, inputs=4, ch=(24, 48, 96, 192)):
        super().__init__()
        self.enc = nn.ModuleList(Block(a, b) for a, b in zip((inputs,) + ch[:-1], ch))
        self.dec = nn.ModuleList(Block(ch[i] + ch[i - 1], ch[i - 1]) for i in range(len(ch) - 1, 0, -1))
        self.head = nn.Conv3d(ch[0], 1, 1)

    def forward(self, x):
        kept = []
        for i, block in enumerate(self.enc):
            x = block(x if i == 0 else F.max_pool3d(x, 2))
            kept.append(x)
        for block, side in zip(self.dec, kept[-2::-1]):
            x = block(torch.cat([F.interpolate(x, size=side.shape[2:], mode='trilinear', align_corners=False), side], 1))
        return self.head(x)


# ---- turning the cube. A turn is a 3 x 3 matrix of 0, 1 and -1: no resampling, every voxel keeps its value.
def turns_about(axis):
    out = []
    for perm in itertools.permutations(range(3)):
        for sign in itertools.product((-1, 1), repeat=3):
            m = np.zeros((3, 3), int)
            m[range(3), perm] = sign
            if round(np.linalg.det(m)) == 1 and m[axis, axis] == 1:
                out.append(m)
    return out


def turn(a, m):
    perm = np.abs(m).argmax(1)
    return np.ascontiguousarray(np.flip(a.transpose(perm), [i for i in range(3) if m[i, perm[i]] < 0]))


def four_views(outward):
    """The quarter-turn about z that brings outward within 45 degrees of +x, then four spins about +x."""
    best = max(turns_about(0), key=lambda m: tuple(np.round((m @ outward)[[2, 1]], 12)))
    return [spin @ best for spin in turns_about(2)]


# ---- reading
def outward_direction(corner, shape, line):
    z, y, x = [corner[i] + (shape[i] - 1) / 2 for i in range(3)]
    if not line[0, 0] - 500 <= z <= line[-1, 0] + 500:
        raise ValueError(f'the centre line does not reach z = {z:.0f}')
    v = np.array([0., y - np.interp(z, line[:, 0], line[:, 1]), x - np.interp(z, line[:, 0], line[:, 2])], 'f4')
    if np.linalg.norm(v) < 1e-3:
        raise ValueError('the cube sits exactly on the centre line, so outward has no direction')
    return v / np.linalg.norm(v)


def rescale(cube):
    low, mid, high = np.percentile(cube, [5., 50., 95.])
    return np.clip((cube - float(mid)) / max(float(high - low), 1e-3), -5, 5).astype('f4')


def one_view(net, cube, outward, device):
    t = min(TILE, *cube.shape)
    starts = [sorted({*range(0, n - t + 1, STRIDE), n - t}) for n in cube.shape]
    w = np.hanning(t + 2)[1:-1].astype('f4')
    w = w[:, None, None] * w[None, :, None] * w[None, None]
    total, seen = np.zeros(cube.shape, 'f4'), np.zeros(cube.shape, 'f4')
    places = list(itertools.product(*starts))
    direction = torch.from_numpy(outward.astype('f4')).to(device).view(1, 3, 1, 1, 1)
    for k in range(0, len(places), 2):
        part = [tuple(slice(p, p + t) for p in place) for place in places[k:k + 2]]
        x = torch.from_numpy(np.stack([cube[s] for s in part]))[:, None].to(device)
        x = torch.cat([x, direction.expand(len(part), 3, t, t, t)], 1)
        with torch.no_grad(), torch.autocast('cuda', torch.float16, enabled=device.type == 'cuda'):
            y = torch.sigmoid(net(x))[:, 0].float().cpu().numpy()
        for s, v in zip(part, y):
            total[s] += v * w
            seen[s] += w
    return total / np.maximum(seen, 1e-6)


def read(net, cube, corner, voxel_um, line, device):
    if cube.ndim != 3 or max(cube.shape) * voxel_um > LIMIT_UM + 1e-6:
        raise ValueError(f'the cube must have three sides of at most 2.5 mm, got {cube.shape} at {voxel_um} microns')
    outward, x, total = outward_direction(corner, cube.shape, line), rescale(cube.astype('f4')), 0.
    for m in four_views(outward):
        total = total + turn(one_view(net, turn(x, m), m @ outward, device), m.T).astype('f8')
    return (total / 4).astype('f4')


def load_net(path, device):
    net = Net()
    net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return net.to(device).eval()


def load_line(path):
    with open(path) as f:
        if f.readline().strip().lower().replace(' ', '') != 'z,y,x':
            raise ValueError('the centre line file must start with the header z,y,x')
        line = np.loadtxt(f, delimiter=',', ndmin=2)
    line = line[line[:, 0].argsort()]
    if len(line) < 2 or (np.diff(line[:, 0]) <= 0).any():
        raise ValueError('the centre line needs at least two points with different z')
    return line


# ---- scoring: the chance that a labelled ink voxel outranks a labelled blank one, ties count half
def pairs(ink, blank):
    if not (np.isfinite(ink).all() and np.isfinite(blank).all()):
        raise ValueError('an answer is not a finite number, so there is nothing to score')
    blank = np.sort(blank)
    return (np.searchsorted(blank, ink, 'left').sum(dtype='f8') + np.searchsorted(blank, ink, 'right').sum(dtype='f8')) / 2


def score(net, items, root, line, device, limit=None):
    items = items[:limit]
    by_page = {}
    for n, item in enumerate(items):
        with np.load(os.path.join(root, item['file']), allow_pickle=False) as d:
            cube, label, weight, meta = d['cube'], d['label'].astype('f4'), d['weight'].astype('f4'), json.loads(str(d['meta']))
        if [int(v) for v in meta['corner']] != [int(v) for v in item['corner']]:
            raise ValueError(f'{item["file"]} is not the cube the list describes')
        with np.load(os.path.join(root, item['file']), allow_pickle=False) as d:
            if 'sha256' in item and hashlib.sha256(d['cube'].tobytes() + d['label'].tobytes() + d['weight'].tobytes()).hexdigest() != item['sha256']:
                raise ValueError(f'{item["file"]} does not have the contents of the cube we scored')
        use = (weight > 0) & ((label <= .1) | (label >= .9))
        ink = label[use] >= .5
        values = dict(model=read(net, cube, item['corner'], float(meta['voxel_um']), line, device)[use], brightness=cube[use].astype('f4'), rescaled=rescale(cube.astype('f4'))[use])
        store = by_page.setdefault(item['page'], {k: ([], []) for k in values})
        for k, v in values.items():
            store[k][0].append(v[ink])
            store[k][1].append(v[~ink])
        if n % 10 == 9 or n + 1 == len(items):
            print(n + 1, 'of', len(items), 'cubes read', flush=True)
    pages, result = sorted(by_page), dict(cubes=len(items), pages={})
    draws = [np.bincount(c, minlength=len(pages)) for c in itertools.combinations_with_replacement(range(len(pages)), len(pages))]      # every way to draw the pages with replacement
    odds = np.array([math.factorial(len(pages)) / math.prod(math.factorial(v) for v in c) for c in draws])
    draws, drawn = np.array(draws, 'f8'), {}
    for k in ('model', 'brightness', 'rescaled'):
        ink, blank = [[np.concatenate(by_page[p][k][i]) for p in pages] for i in (0, 1)]
        won = np.array([[pairs(a, b) if len(a) and len(b) else 0. for b in blank] for a in ink])
        all_ = np.array([[float(len(a)) * len(b) for b in blank] for a in ink])
        result[k] = won.sum() / all_.sum()
        with np.errstate(invalid='ignore', divide='ignore'):
            drawn[k] = np.einsum('ci,ij,cj->c', draws, won, draws) / np.einsum('ci,ij,cj->c', draws, all_, draws)
            own = np.diag(won) / np.diag(all_)
        for p, v in zip(pages, own):
            result['pages'].setdefault(p, {})[k] = float(v)
    for k in ('brightness', 'rescaled'):
        lead = drawn['model'] - drawn[k]
        ok = np.isfinite(lead)
        order = lead[ok].argsort()
        run = odds[ok][order].cumsum()
        low, high = [float(lead[ok][order][np.searchsorted(run, q * run[-1])]) for q in (.025, .975)]
        result[f'lead over {k}'] = dict(lead=result['model'] - result[k], pages_resampled_95=[low, high])
    return result


def selftest():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(6, 6, 6))
    for degrees in range(0, 360, 5):
        v = np.array([0., np.sin(np.radians(degrees)), np.cos(np.radians(degrees))])
        views = four_views(v)
        assert len({m.tobytes() for m in views}) == 4
        for m in views:
            assert (m @ v)[2] >= math.cos(math.pi / 4) - 1e-6 and np.array_equal(turn(turn(a, m), m.T), a)
    spot = np.zeros((7, 7, 7))
    spot[4, 5, 0] = 1
    for m in four_views(np.array([0., 1., 0.])):
        assert np.array_equal(np.argwhere(turn(spot, m))[0] - 3, m @ [1, 2, -3])
    assert pairs(np.array([1., 2.]), np.array([1., 0.])) == 3.5
    for bad in ((np.array([np.nan]), np.array([0.])), (np.array([1.]), np.array([np.inf]))):
        try:
            pairs(*bad)
        except ValueError:
            continue
        raise AssertionError('an answer that is not a number was scored')
    net, line, cpu = Net().eval(), np.array([[0., 0., 0.], [100., 0., 0.]]), torch.device('cpu')
    cube = rng.integers(0, 255, (16, 16, 16)).astype('u1')
    assert read(net, cube, [10, 50, 50], 9.362, line, cpu).shape == cube.shape
    for bad in (dict(cube=np.zeros((300, 8, 8), 'u1'), corner=[10, 50, 50]), dict(cube=cube, corner=[5000, 50, 50])):
        try:
            read(net, bad['cube'], bad['corner'], 9.362, line, cpu)
        except ValueError:
            continue
        raise AssertionError('a cube that breaks the rules was read')
    print('SELFTEST PASS')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest='what', required=True)
    s.add_parser('selftest')
    r, c = s.add_parser('read'), s.add_parser('score')
    r.add_argument('--cube', required=True)
    r.add_argument('--corner', type=int, nargs=3, required=True)
    r.add_argument('--voxel-um', type=float, required=True)
    c.add_argument('--list', required=True)
    c.add_argument('--root', required=True)
    c.add_argument('--limit', type=int)
    for q in (r, c):
        q.add_argument('--centre-line', required=True)
        q.add_argument('--out', required=True)
        q.add_argument('--weights', default=WEIGHTS)
        q.add_argument('--cpu', action='store_true')
    o = p.parse_args()
    if o.what == 'selftest':
        selftest()
    else:
        if os.path.exists(o.out):
            raise SystemExit(f'{o.out} is already there; nothing is overwritten')
        device = torch.device('cuda' if torch.cuda.is_available() and not o.cpu else 'cpu')
        net, line = load_net(o.weights, device), load_line(o.centre_line)
        if o.what == 'read':
            np.save(o.out, read(net, np.load(o.cube, allow_pickle=False), o.corner, o.voxel_um, line, device))
        else:
            with open(o.list) as f:
                items = json.load(f)['cubes']
            result = score(net, items, o.root, line, device, o.limit)
            with open(o.out, 'w') as f:
                json.dump(result, f, indent=1)
            print(json.dumps(result, indent=1))
