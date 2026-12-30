"""Train the ink reader the way weights.pt was trained: 1,500 cubes, 16 passes, 6,000 steps, about an hour on an RTX 3090 (13 GB of card memory).

  python train.py --list cubes_0139.json --root FOLDER --centre-line centre_line_0139.csv --out RUN
                  --check-list cubes_0814.json --check-root FOLDER --check-centre-line centre_line_0814.csv

list        {"cubes": [{"file": ...}, ...]}. The order counts: the same seed on another order is another run. Each file is an .npz with cube, label (0 or 1), weight (above 0 where the label counts) and meta, a JSON text with corner [z, y, x] and voxel_um.
check       cubes of another scroll, scored after every second pass. The best pass is saved as RUN/weights.pt. weights.pt in this folder is pass 8 of 16, chosen on 32 cubes of PHerc. 814.
            Those cubes helped to choose, so their score is not a clean test. The three check arguments go together. Without them the last pass is saved, which is a different model.

Each step sees four cubes, two at a time. From every cube a random 128-voxel crop is taken and given one of the four turns the reader uses, so outward always points roughly the same way.
Voxels with weight 0 never touch the loss. Runs with the same seed start alike but do not end identical, because the graphics card's own arithmetic varies a little.
"""
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, get_worker_info

import read_cube as R

CROP, BATCH, GROUP = 128, 2, 2          # two batches of two cubes make one step


# Scrolls kept out of teaching: the test and choosing scrolls, and those reserved for a prize.
NEVER = ('PHERC0500', 'PHERC0813', 'PHERC0814', 'PHERC0826', 'PHERC0841', 'PHERC1667')
# On the other Grand Prize scrolls the top third of the scan is reserved.
TOP_THIRD = ('PHERC0125', 'PHERC0191', 'PHERC0211', 'PHERC0257', 'PHERC0268', 'PHERC0358', 'PHERC0800', 'PHERC1203', 'PHERC1218', 'PHERC1447', 'PHERC1545')


def may_teach(name, scroll, z_end, height):
    names = os.path.basename(name).upper(), str(scroll).strip().upper()
    if any(s in n for s in NEVER for n in names):
        raise ValueError(f'{name}: this scroll is never used for teaching')
    if names[1].startswith(TOP_THIRD) and not (height and z_end < 2 * height / 3):
        raise ValueError(f'{name}: the top third of this scan is reserved')


def look_over(paths, tests):
    """Before the first step: read what every cube says about itself, and refuse the whole run if one may not be used."""
    teaching = set()
    for path in paths:
        with np.load(path, allow_pickle=False) as d:
            meta = json.loads(str(d['meta']))
        may_teach(path, meta['scroll'], meta.get('z_hi', float('inf')), meta.get('vol_height'))          # asked again with the real size when the cube is read
        teaching.add(meta['scroll'].strip().upper())
    for path in tests:
        with np.load(path, allow_pickle=False) as d:
            scroll = json.loads(str(d['meta']))['scroll'].strip().upper()
        if scroll in teaching:
            raise ValueError(f'{path}: a check cube comes from a scroll that is taught')


def load_cube(path, teach=False):
    with np.load(path, allow_pickle=False) as d:
        cube, label, weight, meta = d['cube'], d['label'].astype('f4'), d['weight'].astype('f4'), json.loads(str(d['meta']))
    if teach:
        may_teach(path, meta['scroll'], max(meta['corner'][0] + cube.shape[0], meta.get('z_hi', 0)), meta.get('vol_height'))
    if max(cube.shape) * float(meta['voxel_um']) > R.LIMIT_UM + 1e-6 or not cube.shape == label.shape == weight.shape:
        raise ValueError(f'{path}: sides of at most 2.5 mm, and one label and weight for every voxel')
    return cube.astype('f4'), label, weight, meta['corner']


class Crops:
    def __init__(self, paths, line, seed):
        self.paths, self.line, self.seed, self.turn_number = paths, line, seed, 0

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        worker = get_worker_info()
        stream = [self.seed, worker.seed % 2 ** 32 if worker else self.seed, worker.id if worker else 0, self.turn_number, i]
        rng = np.random.default_rng(np.random.SeedSequence(stream))
        cube, label, weight, corner = load_cube(self.paths[i], teach=True)
        cube = R.rescale(cube)
        size = min(CROP, *cube.shape)
        start = [int(rng.integers(0, n - size + 1)) if max(cube.shape) > CROP else 0 for n in cube.shape]
        cut = tuple(slice(s, s + size) for s in start) if max(cube.shape) > CROP else (slice(None),) * 3
        cube, label, weight = cube[cut], label[cut], weight[cut]
        outward = R.outward_direction([c + s for c, s in zip(corner, start)], cube.shape, self.line)
        m = R.four_views(outward)[int(rng.integers(0, 4))]
        return [torch.from_numpy(R.turn(a, m)) for a in (cube, label, weight)] + [torch.from_numpy((m @ outward).astype('f4'))]


def loss_of(answer, label, weight):
    """Half cross-entropy, half Dice, over the voxels that count."""
    counts = weight > 0
    if not counts.any():
        return answer.sum() * 0.
    if not torch.isin(label[counts], torch.tensor([0., 1.], device=label.device)).all():
        raise ValueError('a label that counts must be 0 or 1')
    answer, label = torch.where(counts, answer, 0.), torch.where(counts, label, 0.)
    entropy = (F.binary_cross_entropy_with_logits(answer, label, reduction='none') * weight).sum() / weight.sum().clamp(min=1e-6)
    p = torch.sigmoid(answer)
    dice = 1 - (2 * (p * label * weight).sum() + 1) / (((p + label) * weight).sum() + 1)
    return .5 * entropy + .5 * dice


def inputs(cube, outward):
    return torch.cat([cube[:, None], outward.view(-1, 3, 1, 1, 1).expand(-1, 3, *cube.shape[1:])], 1)


def check(net, paths, line, device):
    """The score of read_cube.py, from one view of each cube in place of four."""
    net.eval()
    ink, blank = [], []
    for path in paths:
        cube, label, weight, corner = load_cube(path)
        outward = R.outward_direction(corner, cube.shape, line)
        m = R.four_views(outward)[0]
        values = R.turn(R.one_view(net, R.turn(R.rescale(cube), m), m @ outward, device), m.T)
        ink.append(values[(weight > 0) & (label >= .9)])
        blank.append(values[(weight > 0) & (label <= .1)])
    net.train()
    ink, blank = np.concatenate(ink), np.concatenate(blank)
    return round(float(R.pairs(ink, blank) / (float(len(ink)) * len(blank))), 4)          # passes are compared at four decimals; of equals the earlier wins


def start(paths, line, seed, passes, workers, device, rate=1e-3):
    """Net, data and optimiser at step 0. The order matters: they draw on one random stream."""
    torch.manual_seed(seed)
    net = R.Net().to(device)
    data = Crops(paths, line, seed)
    loader = DataLoader(data, batch_size=BATCH, shuffle=True, num_workers=workers, pin_memory=device.type == 'cuda')
    steps = passes * -(-len(loader) // GROUP)
    optimiser = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=rate, total_steps=steps, pct_start=.05)
    return net, data, loader, optimiser, schedule, torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')


def one_pass(net, loader, optimiser, schedule, scaler, device, limit=None):
    losses = []
    for n, batch in enumerate(loader, 1):
        cube, label, weight, outward = [a.to(device, non_blocking=True) for a in batch]
        with torch.autocast('cuda', torch.float16, enabled=device.type == 'cuda'):
            answer = net(inputs(cube, outward))[:, 0]
        loss = loss_of(answer.float(), label, weight)
        scaler.scale(loss / GROUP).backward()
        losses.append(float(loss))
        if n % GROUP == 0 or n == len(loader):
            scaler.unscale_(optimiser)
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            scaler.step(optimiser)
            scaler.update()
            optimiser.zero_grad(set_to_none=True)
            schedule.step()
        if n == limit:
            break
    return losses


def paths_of(name, root):
    with open(name) as f:
        return [os.path.join(root, c['file']) for c in json.load(f)['cubes']]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('list', 'root', 'centre-line', 'out'):
        p.add_argument('--' + name, required=True)
    for name in ('check-list', 'check-root', 'check-centre-line'):
        p.add_argument('--' + name)
    p.add_argument('--passes', type=int, default=16)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--workers', type=int, default=4)
    o = p.parse_args()
    if len({bool(v) for v in (o.check_list, o.check_root, o.check_centre_line)}) > 1:
        p.error('give all three check arguments or none')
    if os.path.exists(os.path.join(o.out, 'weights.pt')):
        raise SystemExit('this folder already holds a trained reader; nothing is overwritten')
    os.makedirs(o.out, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = True
    tests = paths_of(o.check_list, o.check_root) if o.check_list else []
    test_line = R.load_line(o.check_centre_line) if tests else None
    paths = paths_of(o.list, o.root)
    look_over(paths, tests)
    steps = o.passes * -(-(-(-len(paths) // BATCH)) // GROUP)
    if steps == 20:                                  # the warm-up is the first 5% of the steps: exactly one step divides by zero
        raise SystemExit(f'{len(paths)} cubes for {o.passes} passes make exactly 20 steps, which the schedule cannot take; '
                         'use more passes or more cubes (a real run has 6,000 steps)')
    net, data, loader, optimiser, schedule, scaler = start(paths, R.load_line(o.centre_line), o.seed, o.passes, o.workers, device)
    best, log, began = -1., [], time.time()
    for n in range(1, o.passes + 1):
        data.turn_number = n
        row = dict(turn=n, loss=float(np.mean(one_pass(net, loader, optimiser, schedule, scaler, device))))
        if tests and (n % 2 == 0 or n == o.passes):
            row['check'] = check(net, tests, test_line, device)
        if row.get('check', -1.) > best or (not tests and n == o.passes):
            best = row.get('check', best)
            torch.save({k: v.cpu() for k, v in net.state_dict().items()}, os.path.join(o.out, 'weights.pt'))
            row['saved'] = True
        log.append(dict(row, minutes=round((time.time() - began) / 60, 1)))
        print(log[-1], flush=True)
        with open(os.path.join(o.out, 'log.json'), 'w') as f:
            json.dump(log, f, indent=1)


if __name__ == '__main__':
    main()
