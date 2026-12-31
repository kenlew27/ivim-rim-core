"""Noise sensitivity of the paired rim–core analysis, S1 Table I, panel K.

Run alongside paired_ivim.py. Only aggregate summaries are printed. The models,
slices, reference values and region masks stay fixed across all five draws.
"""
import argparse
import os
import json
from pathlib import Path
import sys

import numpy as np
import torch
from paired_ivim import B, estimate, measure, model, simulate


def inputs(data, case, reference, avg_s0):
    """Regenerate the noiseless signal and use the offsets in repeat_noise.py."""
    original, truth, tumor, rim, core = reference
    signal = np.abs(np.load(data / f'{case:04}_gtDWIs.npy', allow_pickle=False)).astype(float)
    params = np.load(data / f'{case:04}_IVIMParam.npy', allow_pickle=False).real.astype(float)
    params[core] *= (.50, 1.50, .50)
    params[rim] *= (1.50, .65, 1.50)
    np.testing.assert_array_equal(params[:, :, 2], truth)
    f, dt, ds = np.split(params[tumor], 3, axis=-1)
    signal[tumor] = signal[tumor, :1] * ((1-f)*np.exp(-B*dt) + f*np.exp(-B*ds))
    for j in range(5):
        rng = np.random.RandomState(10000*case + 7 + 100*j)
        real, imag = (rng.normal(0, .05*avg_s0, signal.shape) for _ in range(2))
        y = np.sqrt((signal + real)**2 + imag**2)
        x = y / y[:, :, :1].clip(min=1e-8)
        if j == 0:
            np.testing.assert_array_equal(x, original)
        yield x


def aggregate(sample):
    # Order of axes is slice, draw, stage, metric. Each slice enters each draw once.
    values = np.asarray(sample, dtype=np.float64)
    if values.shape != (200, 5, 2, 11) or not np.isfinite(values).all():
        raise ValueError('Incomplete results')
    changes = values[:, :, 1, :] - values[:, :, 0, :]
    event = (changes[:, :, 0] < 0) & (changes[:, :, 2] > 0)
    return dict(slices=len(values), joint_n=event.sum(axis=0).tolist(),
                mean_delta_rrmse=changes[:, :, 0].mean(axis=0).tolist(),
                mean_delta_contrast_pp=changes[:, :, 2].mean(axis=0).tolist(),
                slices_by_number_of_joint_events=np.bincount(event.sum(axis=1), minlength=6).tolist())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', required=True, type=Path)
    parser.add_argument('--avg-s0', type=float, default=os.getenv('PIA_AVG_S0'))
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--threads', type=int, default=5)
    args = parser.parse_args()
    if args.avg_s0 is None or not np.isfinite(args.avg_s0) or args.avg_s0 <= 0:
        parser.error('Provide a positive authorized training calibration via --avg-s0 or PIA_AVG_S0')
    torch.set_num_threads(args.threads)
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
    from PIA import PIA, CNN_PIA, UNetRefiner
    pairs = {
        k: (model(cls, file, args.checkpoints),
            model(UNetRefiner, f'refiner_{k}_e2e_best.pt', args.checkpoints))
        for k, cls, file in [('cnn', CNN_PIA, 'pia_cnn_best.pt'), ('mlp', PIA, 'pia_baseline.pt')]
    }
    scores = {k: [] for k in pairs}
    for case in range(801, 1001):
        ref = simulate(args.data, case, args.avg_s0)
        for k in pairs:
            scores[k].append([])
        for x in inputs(args.data, case, ref, args.avg_s0):
            for k, pair in pairs.items():
                estimates = estimate(k, pair, x)
                row = [measure(y, *ref[1:], bounds) for y, bounds in
                       zip(estimates, ((.002, .065), (0., .070)))]
                scores[k][-1].append(row)
        if case == 801 or case % 20 == 0:
            print(f'{case-800} of 200', file=sys.stderr, flush=True)
    print(json.dumps({k: aggregate(v) for k, v in scores.items()}, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
