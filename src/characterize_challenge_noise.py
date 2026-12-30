"""Characterize the noise in the challenge-provided k-space data.

The noisy image is reconstructed with an orthonormal inverse FFT and the
complex ground-truth image is subtracted, leaving the noise. For each case
the script reports:
  * the per-channel (real/imaginary) noise SD relative to the mean tissue
    b = 0 signal,
  * the tissue-referenced SNR under the per-channel convention used in this
    study (SNR = mean tissue S0 / per-channel SD),
  * the lag-1 spatial autocorrelation and the correlation across b-values.
This analysis tests the claim in the MRM manuscript that the challenge noise
was spatially correlated. It is not: the noise is i.i.d. complex Gaussian
(see results/challenge_noise_characterization.json).

Usage (from src/): python characterize_challenge_noise.py [--cases 1 2 3 ...]
The default reproduces the 224 paired cases in the manuscript. Use --available for discovery.
"""
import argparse
import json
import os

import numpy as np
from pathlib import Path

from evaluation_protocol import DATA_DIR, run_dir, save_json

PAPER_CASES = [*range(1, 24), *range(800, 1001)]


def lag1(a, axis):
    a = a - a.mean()
    return float((a * np.roll(a, 1, axis=axis)).mean() / (a * a).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', default=DATA_DIR)
    selection = ap.add_mutually_exclusive_group()
    selection.add_argument('--cases', type=int, nargs='+')
    selection.add_argument('--available', action='store_true', help="Use all paired files found")
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()
    if args.available:
        args.cases = sorted(
            int(fn[:4]) for fn in os.listdir(args.data_dir)
            if fn.endswith('_NoisyDWIk.npy') and fn[:4].isdigit()
            and os.path.exists(os.path.join(args.data_dir, f"{fn[:4]}_gtDWIs.npy"))
        )
    elif args.cases is None:
        args.cases = PAPER_CASES
    if not args.cases or len(set(args.cases)) != len(args.cases):
        ap.error("Expected a non-empty list of distinct cases")
    name = "challenge_noise_characterization" if args.cases == PAPER_CASES else "challenge_noise_custom"
    output = args.out or run_dir("results") / f"{name}.json"
    rows = []
    for c in args.cases:
        fk = os.path.join(args.data_dir, f"{c:04d}_NoisyDWIk.npy")
        fg = os.path.join(args.data_dir, f"{c:04d}_gtDWIs.npy")
        k, gt = np.load(fk), np.load(fg)
        t = np.load(os.path.join(args.data_dir, f"{c:04d}_TissueType.npy"))
        n = np.fft.ifft2(k, axes=(0, 1), norm='ortho') - gt
        sd = float(np.sqrt((n.real.var() + n.imag.var()) / 2))
        s0 = float(np.abs(gt[:, :, 0])[t != 1].mean())
        corr_b = np.corrcoef(n.real.reshape(-1, 8).T)
        rows.append({'case': c, 'sd_per_channel': sd, 'tissue_mean_S0': s0, 'sd_over_S0': sd / s0,
                     'snr_per_channel': s0 / sd,
                     'lag1_x': float(np.mean([lag1(n.real[:, :, j], 1) for j in range(8)])),
                     'lag1_y': float(np.mean([lag1(n.real[:, :, j], 0) for j in range(8)])),
                     'max_abs_corr_across_b': float(np.abs(corr_b[~np.eye(8, dtype=bool)]).max()),
                     'mean_real': float(n.real.mean()), 'mean_imag': float(n.imag.mean())})
    r = {k: np.array([x[k] for x in rows]) for k in rows[0] if k != 'case'}
    summary = {'n_cases': len(rows), 'cases': [x['case'] for x in rows],
               'sd_over_tissue_S0_mean': float(r['sd_over_S0'].mean()), 'sd_over_tissue_S0_sd': float(r['sd_over_S0'].std()),
               'snr_per_channel_mean': float(r['snr_per_channel'].mean()),
               'snr_per_channel_range': [float(r['snr_per_channel'].min()), float(r['snr_per_channel'].max())],
               'lag1_max_abs': float(max(np.abs(r['lag1_x']).max(), np.abs(r['lag1_y']).max())),
               'max_abs_corr_across_b': float(r['max_abs_corr_across_b'].max()),
               'note': 'Per-channel SD = 0.05/sqrt(2) x tissue-mean S0, i.e., the challenge sets the total complex '
                       'noise SD to 0.05 x S0; under the per-channel convention this is SNR ~28.'}
    save_json(output, {'summary': summary, 'per_case': rows})
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
