"""CPU replay of the exploratory sensitivity experiments in S1 Table J.
Run next to paired_ivim.py. No per-slice exports. See README.md.
"""
import argparse
import os
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, label
import torch
from paired_ivim import B, estimate, model, simulate

LIMITS = np.array([[.005, .0001, .002], [.4, .0025, .065]])
# Multipliers for f, Dt and D* expressed as departures from unmodified tumor.
DELTA = np.array([[.5, -.35, .5], [-.5, .5, -.5]])


def curve(theta):
    f, dt, ds = np.split(theta, 3, axis=-1)
    return (1-f)*np.exp(-B*dt) + f*np.exp(-B*ds)


def check(theta):
    if not (np.isfinite(theta).all() and np.all(theta >= LIMITS[0])
            and np.all(theta <= LIMITS[1]) and np.all(theta[:, 2] > theta[:, 1])):
        raise ValueError("Invalid tissue parameters")


def synthesize(base, tumor, rim, strength, sd, mix):
    """Return S/S0 and D* within the tumor. No extrapolation outside the mask."""
    high, low = base[None] * (1 + strength*DELTA[:, None])
    check(high)
    check(low)
    if sd:
        def smooth(region):
            return gaussian_filter(region.astype(float), sd, mode='constant',
                                   cval=0., truncate=4.)[tumor, None]
        w = np.clip(smooth(rim)/smooth(tumor), 0., 1.)
    else:
        w = rim[tumor, None].astype(float)
    if mix:
        signals = w*curve(high) + (1-w)*curve(low)
        a, b = w[:, 0]*high[:, 0], (1-w[:, 0])*low[:, 0]
        ds = (a*high[:, 2]+b*low[:, 2])/(a+b)
        if not (np.all(ds >= low[:, 2]-1e-15) and np.all(ds <= high[:, 2]+1e-15)):
            raise ValueError("Invalid effective D*")
    else:
        theta = w*high + (1-w)*low
        check(theta)
        signals, ds = curve(theta), theta[:, 2]
    if not (np.allclose(signals[:, 0], 1.) and np.all(np.diff(signals, axis=1) <= 0)):
        raise ValueError("Invalid signal")
    return signals, ds


def conditions(distance):
    yield 'original', None, 1., 0., False, 0
    if distance.max() <= np.median(distance):
        return
    for s in (.25, .50, .75):
        yield f'strength_{int(100*s)}', None, s, 0., False, 0
    if distance.max() > 2:
        for width in (1, 2):
            yield f'width_{width}', width, 1., 0., False, 0
    for sd in (.5, 1.):
        yield f'graded_{sd:g}', None, 1., sd, False, 0
    yield 'mixture', None, 1., 1., True, 0
    for draw in range(5):
        yield f'combined_{draw+1}', None, .5, 1., True, draw


def score(estimates, tumor, binary, truth):
    diff = lambda x: x[binary].mean()-x[~binary].mean()
    reference = diff(truth)
    def metrics(ds):
        pred = ds[tumor]
        return (np.sqrt(np.mean(((pred-truth)/truth)**2)),
                1000*abs(diff(pred)-reference))
    # Match the source routine's map precision when taking regional means.
    result = []
    for _, ds in estimates:
        relative, physical = metrics(ds)
        original_precision = ds[tumor]
        contrast_error = abs(diff(original_precision)/reference-1)*100 if reference else np.nan
        result.extend([relative, physical, contrast_error])
    return result


def aggregate(sample):
    x = np.asarray(sample, dtype=float)
    if not len(sample) or not np.isfinite(x).all():
        raise ValueError("Missing cases or zero reference. Inspect physical errors before reporting.")
    ref = x[:, 0]
    out = dict(n=len(x), reference_min_median_max=np.percentile(ref,[0,50,100]).tolist(),
               nonpositive=int((ref <= 0).sum()), median_rim_core=np.median(x[:,1:3],axis=0).tolist(),
               large_n=int((x[:,1:3].min(axis=1)>=10).sum()))
    for k, a in [('cnn', 3), ('mlp', 9)]:
        pre, post = x[:, a:a+3], x[:, a+3:a+6]
        change = post-pre
        joint = (change[:,0]<0) & (change[:,2]>0)
        joint_abs = (change[:,0]<0) & (change[:,1]>0)
        stats = dict(joint_n=int(joint.sum()), physical_joint_n=int(joint_abs.sum()),
                     lower_voxel_n=int((change[:,0]<0).sum()),
                     higher_contrast_n=int((change[:,2]>0).sum()),
                     large_joint_n=int((joint & (x[:,1:3].min(axis=1)>=10)).sum()))
        for j, key in enumerate(['rrmse','absolute_physical_x1000','absolute_error_pp']):
            stats[key] = dict(before=float(pre[:,j].mean()), after=float(post[:,j].mean()),
                              change=float(change[:,j].mean()), median_change=float(np.median(change[:,j])))
        out[k] = stats
    return out


@torch.inference_mode()
def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--data', required=True, type=Path)
    arg.add_argument('--checkpoints', required=True, type=Path)
    arg.add_argument('--avg-s0', type=float, default=os.getenv('PIA_AVG_S0'))
    arg.add_argument('--threads', type=int, default=8)
    arg.add_argument('--out', required=True, type=Path)
    args = arg.parse_args()
    if args.avg_s0 is None or not np.isfinite(args.avg_s0) or args.avg_s0 <= 0:
        arg.error('Provide a positive authorized training calibration via --avg-s0 or PIA_AVG_S0')
    torch.set_num_threads(args.threads)
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
    from PIA import PIA, CNN_PIA, UNetRefiner
    pairs = [(model(cls, file, args.checkpoints),model(UNetRefiner,f'refiner_{k}_e2e_best.pt',args.checkpoints))
             for k, cls, file in [('cnn', CNN_PIA,'pia_cnn_best.pt'), ('mlp', PIA,'pia_baseline.pt')]]
    results = {}
    start = time.monotonic()
    runs = 0
    for case in range(801,1001):
        def read(kind):
            return np.load(args.data/f'{case:04}_{kind}.npy', allow_pickle=False)
        x0, ds0, tumor, r0, c0 = simulate(args.data, case, args.avg_s0)
        d = distance_transform_edt(tumor)[tumor]
        baseline = np.abs(read('gtDWIs')).astype(float)
        base = read('IVIMParam').real.astype(float)[tumor]
        natural = d.max() > np.median(d)
        connected = all(label(m, np.ones((3,3)))[1]==1 for m in (tumor,c0))
        cache = {}
        last_draw = None
        for name, width, strength, sd, mix, draw in conditions(d):
            rim = r0.copy()
            if width:
                rim[tumor] = d <= width
            binary = rim[tumor]
            if not (binary.any() and (~binary).any()):
                raise ValueError('Invalid mask')
            key = (binary.tobytes(),strength,sd,mix,draw)
            if key not in cache:
                curves, truth = synthesize(base,tumor,rim,strength,sd,mix)
                signal = baseline.copy()
                signal[tumor] = baseline[tumor,:1]*curves
                if last_draw != draw:
                    rng = np.random.RandomState(10000*case + 7 + 100*draw)
                    real, imag = (rng.normal(0,.05*args.avg_s0,signal.shape) for _ in range(2))
                    last_draw = draw
                mag = np.sqrt((signal+real)**2+imag**2)
                x = mag / mag[:,:,:1].clip(min=1e-8)
                if name == 'original':
                    np.testing.assert_array_equal(x, x0)
                    np.testing.assert_array_equal(truth,ds0[tumor])
                row = [1000*(truth[binary].mean()-truth[~binary].mean()),binary.sum(),(~binary).sum()]
                for kind, pair in zip(['cnn','mlp'],pairs):
                    row.extend(score(estimate(kind,pair,x),tumor,binary,truth))
                runs += 1
                cache[key] = row
            row = cache[key]
            results.setdefault(name,[]).append(row)
            if name == 'original' and natural:
                results.setdefault('median_natural',[]).append(row)
                if connected and min(row[1:3])>=10:
                    results.setdefault('connected_large',[]).append(row)
                if d.max()>2:
                    results.setdefault('median_width_subset',[]).append(row)
        if case == 801 or case % 5 == 0:
            print(case-800, 'of 200,', runs, 'inputs,', round(time.monotonic()-start,1),'s',file=sys.stderr,flush=True)
    summary = {k:aggregate(v) for k,v in results.items()}
    if len(summary)!=17 or summary['original']['n']!=200:
        raise ValueError('Check coverage')
    with args.out.open('x', encoding='utf8') as fp:
        print(json.dumps(summary, indent=2, allow_nan=False), file=fp)


if __name__=='__main__':
    main()
