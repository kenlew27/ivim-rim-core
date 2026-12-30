"""Paired voxel and regional evaluation for an authorized local copy of the data.
See README.md. Inference only. No network calls, downloads or per-slice exports.
"""
import argparse
import os
from pathlib import Path
import sys
import json
from hashlib import sha256
from statistics import NormalDist

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch

CHECKPOINTS = {
    "pia_cnn_best.pt": "612a606230208f0e4e50f4ff00034a9519653a8726736e6757bce6fa4abb0eec",
    "pia_baseline.pt": "1934e8d17198bee8b1c878f78c571ecc0ea36a0b79121e9d02ba5fddd77c4de0",
    "refiner_cnn_e2e_best.pt": "cb247994b33cf9255916eef3f4d913b96bd673d8d89497c0753c3187cb09ff3b",
    "refiner_mlp_e2e_best.pt": "7f5446dfa341bed7371c40529088ab6f8582b800399176448d2d270c498c0559"
}
B = np.array([0, 5, 50, 100, 200, 500, 800, 1000], dtype=float)


def model(cls, filename, folder, refit=False):
    file = folder / filename
    if not refit and sha256(file.read_bytes()).hexdigest() != CHECKPOINTS[filename]:
        raise ValueError(f'Unexpected weights in {filename}')
    network = cls()
    network.load_state_dict(torch.load(file, map_location='cpu', weights_only=True))
    return network.eval()


def simulate(folder, index, avg_s0):
    def read(name):
        return np.load(folder / f'{index:04}_{name}.npy', allow_pickle=False)
    signal = np.abs(read('gtDWIs')).astype(float)
    tumor = read('TissueType') == 8
    params = read('IVIMParam').real.astype(float)
    d = distance_transform_edt(tumor)[tumor]
    if len(d) < 2 or signal.shape != (200, 200, 8):
        raise ValueError(f'Unexpected input for {index}')
    interior = d > np.median(d)
    if not interior.any():
        interior[np.argsort(-d, kind='stable')[:len(d)//2]] = True
    core = np.zeros_like(tumor)
    core[tumor] = interior
    rim = tumor & ~core
    params[core] *= (.50, 1.50, .50)
    params[rim] *= (1.50, .65, 1.50)
    f, dt, ds = np.split(params[tumor], 3, axis=-1)
    signal[tumor] = signal[tumor, :1] * ((1-f)*np.exp(-B*dt) + f*np.exp(-B*ds))
    rng = np.random.RandomState(10000*index + 7)
    real, imag = (rng.normal(0, .05*avg_s0, signal.shape) for _ in range(2))
    magnitude = np.sqrt((signal + real)**2 + imag**2)
    x = magnitude / magnitude[:, :, :1].clip(min=1e-8)
    return x, params[:, :, 2], tumor, rim, core


def estimate(kind, pair, x):
    encoder, refiner = pair
    if kind == 'cnn':
        raw = encoder(torch.from_numpy(x.transpose(2, 0, 1)[None]).float())
    else:
        raw = encoder(torch.from_numpy(x.reshape(-1, 8)).float())[-3:]
    maps = [a.numpy().reshape(200, 200) for a in raw]
    bounds = [refiner.NORM[key] for key in ('f', 'Dt', 'Dstar')]
    normalized = np.stack([(img-p['min'])/p['range'] for img, p in zip(maps, bounds)])
    result = refiner(torch.from_numpy(normalized[None]).float())[0].numpy()
    post = [np.clip(img*p['range'] + p['min'], 0., hi)
            for img, p, hi in zip(result, bounds, (.45, .003, .07))]
    return (maps[1], maps[2]), (post[1], post[2])


def measure(estimate, truth, tumor, rim, core, limits):
    dt, ds = estimate
    error = ds[tumor] - truth[tumor]
    contrast = truth[rim].mean() - truth[core].mean()
    if contrast <= 0 or np.any(truth[tumor] <= 0):
        raise ValueError('Invalid reference')
    ratio = (ds[rim].mean() - ds[core].mean()) / contrast
    lo, hi = limits
    gap = np.minimum(ds[tumor] - lo, hi - ds[tumor])
    return [np.sqrt(np.mean((error/truth[tumor])**2)), np.sqrt(np.mean(error**2)),
            abs(ratio-1)*100, ratio*100, (ds[rim]-truth[rim]).mean()*1000,
            (ds[core]-truth[core]).mean()*1000, min(rim.sum(), core.sum()),
            (gap <= 1e-8).sum(), (gap <= (hi-lo)*.01).sum(),
            (ds[tumor] <= dt[tumor]).sum(), tumor.sum()]


def summarize(rows):
    a, b = np.array(rows, dtype=float).transpose(1, 2, 0)
    n = len(a[0])
    paired = (b[0] < a[0]) & (b[2] > a[2])
    physical = (b[1] < a[1]) & (b[2] > a[2])
    large = a[6] >= 10
    z = NormalDist().inv_cdf(.975)
    p = paired.mean()
    midpoint = (p + z*z/(2*n))/(1+z*z/n)
    spread = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/(1+z*z/n)
    h = np.sqrt(3*np.log(40)/(2*n))
    out = dict(n=n, relative=int(paired.sum()), physical=int(physical.sum()),
               large_n=int(large.sum()), large_relative=int(paired[large].sum()),
               wilson=[midpoint-spread, midpoint+spread],
               bounded_dependence=[max(0., p-h), min(1., p+h)])
    idx = np.random.default_rng(1241).integers(0, n, size=(10000, n))
    for i, key in enumerate(('rrmse', 'rmse', 'absolute_error_pp', 'recovery_pct',
                             'rim_bias_x1000', 'core_bias_x1000')):
        delta = b[i] - a[i]
        ci = np.percentile(delta[idx].mean(axis=1), [2.5, 97.5])
        out[key] = dict(before=a[i].mean(), after=b[i].mean(), change=delta.mean(),
                        bootstrap_ci=ci.tolist())
    for name, stage in [('encoder', a), ('refined', b)]:
        out[name] = dict(limit=int(stage[7].sum()), within_one_percent=int(stage[8].sum()),
                         ordering_failures=int(stage[9].sum()), voxels=int(stage[10].sum()))
    return out


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', type=Path, default=Path(__file__).parent / 'checkpoints')
    parser.add_argument('--refit', action='store_true',
                        help='Evaluate your own trusted refits separately from exact replay.')
    parser.add_argument('--avg-s0', type=float, default=os.getenv("PIA_AVG_S0"),
                        help='Local training reference from the methods or PIA_AVG_S0.')
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--threads', type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.avg_s0 is None or not np.isfinite(args.avg_s0) or args.avg_s0 <= 0:
        parser.error("Set a positive training reference via --avg-s0 or PIA_AVG_S0.")
    if args.refit:
        print("Refit mode. Outputs cannot verify the original checkpoints.", file=sys.stderr)
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
    from PIA import PIA, CNN_PIA, UNetRefiner
    pairs = {
        k: (model(cls, file, args.checkpoints, args.refit),
            model(UNetRefiner, f'refiner_{k}_e2e_best.pt', args.checkpoints, args.refit))
        for k, cls, file in [('cnn', CNN_PIA, 'pia_cnn_best.pt'), ('mlp', PIA, 'pia_baseline.pt')]
    }
    scores = {k: [] for k in pairs}
    for case in range(801, 1001):
        x, *reference = simulate(args.data, case, args.avg_s0)
        for k, pair in pairs.items():
            estimates = estimate(k, pair, x)
            scores[k].append([measure(y, *reference, bounds) for y, bounds in
                              zip(estimates, ((.002, .065), (0., .070)))])
        if case % 25 == 0:
            print(f'{case-800} of 200', file=sys.stderr, flush=True)
    result = {k: summarize(v) for k, v in scores.items()}
    if args.refit:
        result = {"mode": "independent_refit", "estimates": result}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
