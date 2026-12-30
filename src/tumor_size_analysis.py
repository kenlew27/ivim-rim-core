"""Tumor-size-stratified accuracy at the primary benchmark.

Uses the per-case results already in results/evaluation_detailed.json and
results/nlls_subset_results.json; no new inference is required. Test cases
0801-1000 are split into tertiles of tumor area, counted in 1-mm^2 pixels
from the challenge tissue labels (label 8 = tumor). Tumor composite and
per-parameter rRMSE (mean +/- SD) are reported for each method at SNR 20
(sigma = 0.05).

Usage (from src/):  python tumor_size_analysis.py
"""
import json
import os

import numpy as np
from scipy.stats import spearmanr

from evaluation_protocol import CASES, DATA_DIR, run_dir, save_json, scores, validate_pairing

SIGMA = 0.05
METHODS = [('nlls', 'NLLS'), ('mlp', 'MLP-PIA'), ('cnn', 'CNN-PIA'),
           ('mlp_ref', 'MLP-PIA + Refiner'), ('cnn_ref', 'CNN-PIA + Refiner')]
METRICS = ['composite_tumor', 'f_tumor', 'Dt_tumor', 'Dstar_tumor']


def main():
    results = run_dir("results")
    dl = json.loads((results / "evaluation_detailed.json").read_bytes())
    nl = json.loads((results / "nlls_subset_results.json").read_bytes())
    cases = CASES
    validate_pairing(dl, nl)
    area = np.array([int((np.load(os.path.join(DATA_DIR, f"{c:04d}_TissueType.npy")) == 8).sum()) for c in cases])
    q1, q2 = np.percentile(area, [100 / 3, 200 / 3])
    groups = {'small': area <= q1, 'medium': (area > q1) & (area <= q2), 'large': area > q2}
    i = dl['noise_levels'].index(SIGMA)
    out = {'sigma': SIGMA, 'tertile_edges_mm2': [float(q1), float(q2)],
           'area_mm2': {g: [int(area[m].min()), int(np.median(area[m])), int(area[m].max()), int(m.sum())]
                        for g, m in groups.items()},
           'results': {}}
    for key, label in METHODS:
        out['results'][label] = {}
        for met in METRICS:
            if key == 'nlls':
                v = np.array(nl['nlls'][met]['per_patient'][str(SIGMA)], dtype=float)
            else:
                v = np.array(dl['methods'][key][met]['per_patient'][i], dtype=float)
            scores(v, cases, f'{label} {met}')
            out['results'][label][met] = {g: [float(v[m].mean()), float(v[m].std())] for g, m in groups.items()}
            out['results'][label][met]['spearman_vs_area'] = float(spearmanr(area, v).statistic)
    save_json(results / 'tumor_size_analysis.json', out)
    print(json.dumps(out['area_mm2']))
    for label in out['results']:
        r = out['results'][label]['composite_tumor']
        print(f"{label:20s} small {r['small'][0]:.3f}±{r['small'][1]:.3f}  medium {r['medium'][0]:.3f}±{r['medium'][1]:.3f}  "
              f"large {r['large'][0]:.3f}±{r['large'][1]:.3f}  rho={r['spearman_vs_area']:+.2f}")
        rd = out['results'][label]['Dstar_tumor']
        print(f"{'':20s} D*: small {rd['small'][0]:.3f} medium {rd['medium'][0]:.3f} large {rd['large'][0]:.3f}")


if __name__ == '__main__':
    main()
