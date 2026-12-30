"""Out-of-distribution (OOD) generalization & synthetic tumor-type stress test.

Evaluates all five methods (NLLS, MLP-PIA, CNN-PIA, MLP-PIA + Refiner, CNN-PIA + Refiner)
across 200 held-out test cases (0801-1000) at SNR 20 (sigma = 0.05, seed = case*10000 + 7)
under five paired conditions sharing identical noise realizations:
  1. id                : In-distribution SNR 20 baseline
  2. ood_necrotic      : Tumor f*0.50, Dt*1.50, Dstar*0.50 (low perfusion / high diffusivity)
  3. ood_hypervascular : Tumor f*1.50, Dt*0.65, Dstar*1.50 (hypervascular / restricted diffusion)
  4. ood_heterogeneous : Rim-core intratumoral heterogeneity (hypervascular rim, necrotic core)
  5. ood_background    : Shifted non-tumor tissue priors (fat/glandular/skin/ligament f*2.0,
                         duct/vessel f*0.7, all non-tumor Dt*0.8, Dstar*0.8)

Usage:
    PIA_DATA_DIR=path/to/data python ood_evaluation.py
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from scipy.optimize import curve_fit
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIA import CNN_PIA, PIA, UNetRefiner
from utils import fit_biExponential_model, funcBiExp, rRMSE_per_param
from evaluation_protocol import AVG_S0, CASES, noise_components, validate_pairing, save_json

B_VALUES = np.array([0, 5, 50, 100, 200, 500, 800, 1000], dtype=np.float64)
SIGMA = 0.05
PATIENTS = CASES
CONDITIONS = ['id', 'ood_necrotic', 'ood_hypervascular', 'ood_heterogeneous', 'ood_background']
METHODS = ['nlls', 'mlp', 'cnn', 'mlp_ref', 'cnn_ref']

BOUNDS = {
    'f': (0.005, 0.400),
    'Dt': (0.0001, 0.0025),
    'Dstar': (0.002, 0.065),
}


def compute_rim_core_masks(tumor_mask):
    """Split tumor_mask into outer rim and inner core via Euclidean distance transform."""
    dist = distance_transform_edt(tumor_mask)
    ys, xs = np.where(tumor_mask)
    t_dists = dist[ys, xs]
    med = np.median(t_dists)
    core_flag = t_dists > med
    if not np.any(core_flag) or np.all(core_flag):
        order = np.argsort(-t_dists, kind='mergesort')
        core_flag = np.zeros(len(t_dists), dtype=bool)
        core_flag[order[:max(1, len(t_dists) // 2)]] = True
    core_mask = np.zeros_like(tumor_mask, dtype=bool)
    rim_mask = np.zeros_like(tumor_mask, dtype=bool)
    core_mask[ys[core_flag], xs[core_flag]] = True
    rim_mask[ys[~core_flag], xs[~core_flag]] = True
    return rim_mask, core_mask


def make_condition_params(ivim_gt, tissue, cond):
    """Return modified (f, Dt, D*) parameter array (200, 200, 3) for condition."""
    p = ivim_gt.real.astype(np.float64).copy()
    if cond == 'id':
        return p
    tumor_mask = (tissue == 8)
    if cond == 'ood_necrotic':
        p[tumor_mask, 0] *= 0.50
        p[tumor_mask, 1] *= 1.50
        p[tumor_mask, 2] *= 0.50
    elif cond == 'ood_hypervascular':
        p[tumor_mask, 0] *= 1.50
        p[tumor_mask, 1] *= 0.65
        p[tumor_mask, 2] *= 1.50
    elif cond == 'ood_heterogeneous':
        rim_mask, core_mask = compute_rim_core_masks(tumor_mask)
        p[core_mask, 0] *= 0.50
        p[core_mask, 1] *= 1.50
        p[core_mask, 2] *= 0.50
        p[rim_mask, 0] *= 1.50
        p[rim_mask, 1] *= 0.65
        p[rim_mask, 2] *= 1.50
    elif cond == 'ood_background':
        low_f_nt = np.isin(tissue, [2, 3, 4, 5])
        high_f_nt = np.isin(tissue, [6, 7])
        all_nt = (tissue != 1) & (tissue != 8)
        p[low_f_nt, 0] *= 2.00
        p[high_f_nt, 0] *= 0.70
        p[all_nt, 1] *= 0.80
        p[all_nt, 2] *= 0.80
    else:
        raise ValueError(f"Unknown condition: {cond}")
    return p


def forward_ivim_signal(s0_gt, params):
    """Exact Eq. (1) forward signal from baseline magnitude S0 and (f, Dt, D*)."""
    f = params[:, :, 0:1]
    dt = params[:, :, 1:2]
    ds = params[:, :, 2:3]
    b = B_VALUES[None, None, :]
    return s0_gt * ((1.0 - f) * np.exp(-b * dt) + f * np.exp(-b * ds))


def fit_nlls_subset_coords(noisy_img, coords):
    """Run exact segmented-init TRF NLLS (matching utils.fit_biExponential_model) on given (ix, iy) coords."""
    b_fit = B_VALUES[1:] - B_VALUES[0]
    high_b_mask = b_fit >= 200
    high_b = b_fit[high_b_mask]
    out = np.zeros((len(coords), 3), dtype=np.float64)
    for idx, (ix, iy) in enumerate(coords):
        s0 = noisy_img[ix, iy, 0]
        if s0 <= 0:
            continue
        signal_norm = noisy_img[ix, iy, 1:] / s0
        try:
            high_signal = np.clip(signal_norm[high_b_mask], 1e-10, None)
            log_signal = np.log(high_signal)
            coeffs = np.polyfit(high_b, log_signal, 1)
            Dt_init = np.clip(-coeffs[0], 1e-5, 2.9e-3)
            f_init = np.clip(1.0 - np.exp(coeffs[1]), 0.01, 0.99)
            Ds_init = np.clip(Dt_init * 10, 3.0e-3, 0.1)
        except Exception:
            f_init, Dt_init, Ds_init = 0.15, 1.5e-3, 8e-3
        try:
            popt, _ = curve_fit(
                funcBiExp,
                b_fit,
                signal_norm,
                p0=(f_init, Dt_init, Ds_init),
                bounds=([0, 0, 3.0e-3], [1, 2.9e-3, 0.1]),
                method='trf',
            )
        except Exception:
            popt = [f_init, Dt_init, Ds_init]
        out[idx, 0] = popt[0]
        out[idx, 1] = popt[1]
        out[idx, 2] = popt[2]
    return out


def _nlls_case_worker(args):
    """Worker computing NLLS maps for all 5 conditions on a single case."""
    cid, data_dir = args
    prefix = os.path.join(data_dir, f"{cid:04d}")
    gt_dwi = np.load(f"{prefix}_gtDWIs.npy")
    ivim_gt = np.load(f"{prefix}_IVIMParam.npy")
    tissue = np.load(f"{prefix}_TissueType.npy")

    gt_mag = np.abs(gt_dwi).astype(np.float64)
    s0_gt = gt_mag[:, :, 0:1]
    n_re, n_im = noise_components(cid, SIGMA, gt_mag.shape)

    # Full-slice NLLS on 'id' and 'ood_background'
    noisy_id = np.sqrt((gt_mag + n_re) ** 2 + n_im ** 2)
    nlls_id = fit_biExponential_model(noisy_id, B_VALUES)

    p_bg = make_condition_params(ivim_gt, tissue, 'ood_background')
    sig_bg = forward_ivim_signal(s0_gt, p_bg)
    noisy_bg = np.sqrt((sig_bg + n_re) ** 2 + n_im ** 2)
    nlls_bg = fit_biExponential_model(noisy_bg, B_VALUES)

    # Tumor-only conditions share identical non-tumor signal & noise with 'id'
    tumor_mask = (tissue == 8)
    coords = np.argwhere(tumor_mask)
    ys, xs = coords[:, 0], coords[:, 1]
    out = {'id': nlls_id.astype(np.float32), 'ood_background': nlls_bg.astype(np.float32)}
    for cond in ('ood_necrotic', 'ood_hypervascular', 'ood_heterogeneous'):
        p_c = make_condition_params(ivim_gt, tissue, cond)
        sig_c = gt_mag.copy()
        f_t = p_c[ys, xs, 0:1]
        dt_t = p_c[ys, xs, 1:2]
        ds_t = p_c[ys, xs, 2:3]
        sig_c[ys, xs, :] = s0_gt[ys, xs, :] * (
            (1.0 - f_t) * np.exp(-B_VALUES[None, :] * dt_t) + f_t * np.exp(-B_VALUES[None, :] * ds_t)
        )
        noisy_c = np.sqrt((sig_c + n_re) ** 2 + n_im ** 2)
        nlls_c = nlls_id.copy()
        nlls_c[ys, xs, :] = fit_nlls_subset_coords(noisy_c, coords)
        out[cond] = nlls_c.astype(np.float32)

    return cid, out


def summary_dict(arr, include_per_patient=False):
    a = np.asarray(arr, dtype=np.float64)
    d = {
        'mean': float(np.mean(a)),
        'std': float(np.std(a)),
        'median': float(np.median(a)),
        'q25': float(np.percentile(a, 25)),
        'q75': float(np.percentile(a, 75)),
    }
    if include_per_patient:
        d['per_patient'] = [float(x) for x in a]
    return d


def compute_case_metrics(p_f, p_dt, p_ds, gt_f, gt_dt, gt_ds, tissue):
    m = rRMSE_per_param(p_f, p_dt, p_ds, gt_f, gt_dt, gt_ds, tissue)
    m['composite_nontumor'] = float((m['f_nontumor'] + m['Dt_nontumor']) / 2.0)

    t_mask = (tissue == 8)
    nt_mask = (tissue != 8) & (tissue != 1)
    m['bias_f_tumor'] = float(np.mean(p_f[t_mask] - gt_f[t_mask]))
    m['bias_Dt_tumor'] = float(np.mean(p_dt[t_mask] - gt_dt[t_mask]))
    m['bias_Dstar_tumor'] = float(np.mean(p_ds[t_mask] - gt_ds[t_mask]))
    m['bias_f_nontumor'] = float(np.mean(p_f[nt_mask] - gt_f[nt_mask]))
    m['bias_Dt_nontumor'] = float(np.mean(p_dt[nt_mask] - gt_dt[nt_mask]))
    m['rel_bias_Dt_tumor'] = float(np.mean((p_dt[t_mask] - gt_dt[t_mask]) / gt_dt[t_mask]))
    m['rel_bias_Dstar_tumor'] = float(np.mean((p_ds[t_mask] - gt_ds[t_mask]) / gt_ds[t_mask]))
    m['rel_bias_Dt_nontumor'] = float(np.mean((p_dt[nt_mask] - gt_dt[nt_mask]) / gt_dt[nt_mask]))
    return m


def main():
    t_start = time.time()
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.environ.get('PIA_DATA_DIR', os.path.join(base_dir, 'data'))
    if not data_dir.endswith(os.sep) and not data_dir.endswith('/'):
        data_dir += os.sep
    ckpt_dir = os.path.join(base_dir, 'checkpoints')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir",default=os.path.join(base_dir, "results"),
                        help="Read the matched benchmark pair here and write ood_evaluation.json here.")
    parser.add_argument("--workers",type=int,default=min(20, os.cpu_count() or 4))
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    results_dir = args.results_dir
    os.makedirs(results_dir, exist_ok=True)

    device = torch.device(args.device)
    print(f"Device: {device} | Data: {data_dir}")

    dl_ref = json.load(open(os.path.join(results_dir, 'evaluation_detailed.json')))
    nl_ref = json.load(open(os.path.join(results_dir, 'nlls_subset_results.json')))
    validate_pairing(dl_ref, nl_ref)

    # ------------------------------------------------------------ 1. Parameter-bound validation across all 200x5 cases
    print("\n[1/4] Validating OOD parameter bounds across all 200 test cases x 5 conditions...")
    bound_stats = {c: {k: [float('inf'), float('-inf')] for k in ('f', 'Dt', 'Dstar')} for c in CONDITIONS}
    for cid in PATIENTS:
        ivim_gt = np.load(os.path.join(data_dir, f"{cid:04d}_IVIMParam.npy"))
        tissue = np.load(os.path.join(data_dir, f"{cid:04d}_TissueType.npy"))
        non_air = (tissue != 1)
        for cond in CONDITIONS:
            p = make_condition_params(ivim_gt, tissue, cond)
            f_na = p[:, :, 0][non_air]
            dt_na = p[:, :, 1][non_air]
            ds_na = p[:, :, 2][non_air]
            assert np.all((f_na >= BOUNDS['f'][0]) & (f_na <= BOUNDS['f'][1])), f"{cid} {cond} f OOB: [{f_na.min()}, {f_na.max()}]"
            assert np.all((dt_na >= BOUNDS['Dt'][0]) & (dt_na <= BOUNDS['Dt'][1])), f"{cid} {cond} Dt OOB: [{dt_na.min()}, {dt_na.max()}]"
            assert np.all((ds_na >= BOUNDS['Dstar'][0]) & (ds_na <= BOUNDS['Dstar'][1])), f"{cid} {cond} D* OOB: [{ds_na.min()}, {ds_na.max()}]"
            assert np.all(dt_na < ds_na), f"{cid} {cond} Dt >= D*"
            for idx, k in enumerate(('f', 'Dt', 'Dstar')):
                arr = p[:, :, idx][non_air]
                bound_stats[cond][k][0] = min(bound_stats[cond][k][0], float(arr.min()))
                bound_stats[cond][k][1] = max(bound_stats[cond][k][1], float(arr.max()))
    for cond in CONDITIONS:
        b = bound_stats[cond]
        print(f"  {cond:18s}: f=[{b['f'][0]:.4f},{b['f'][1]:.4f}] Dt=[{b['Dt'][0]:.5f},{b['Dt'][1]:.5f}] D*=[{b['Dstar'][0]:.4f},{b['Dstar'][1]:.4f}]")

    # Compare the two fitting paths on one internal check slice
    cid_chk = PATIENTS[2]
    gt_chk = np.abs(np.load(os.path.join(data_dir, f"{cid_chk:04d}_gtDWIs.npy"))).astype(np.float64)
    iv_chk = np.load(os.path.join(data_dir, f"{cid_chk:04d}_IVIMParam.npy"))
    ti_chk = np.load(os.path.join(data_dir, f"{cid_chk:04d}_TissueType.npy"))
    n_re_c, n_im_c = noise_components(cid_chk, SIGMA, gt_chk.shape)
    p_nec = make_condition_params(iv_chk, ti_chk, 'ood_necrotic')
    sig_nec = gt_chk.copy()
    tm_chk = (ti_chk == 8)
    sig_nec[tm_chk] = forward_ivim_signal(gt_chk[:, :, 0:1], p_nec)[tm_chk]
    noisy_nec = np.sqrt((sig_nec + n_re_c) ** 2 + n_im_c ** 2)
    full_nec = fit_biExponential_model(noisy_nec, B_VALUES)
    _, worker_out = _nlls_case_worker((cid_chk, data_dir))
    max_nlls_diff = float(np.max(np.abs(full_nec.astype(np.float32) - worker_out['ood_necrotic'])))
    print(f"  Check slice tumor-only vs full-slice NLLS max diff: {max_nlls_diff:.2e}")
    assert max_nlls_diff == 0.0, f"Unexpected NLLS diff: {max_nlls_diff}"

    # ------------------------------------------------------------ 2. Parallel NLLS across 200 cases
    nlls_preds = {c: np.zeros((len(PATIENTS), 200, 200, 3), dtype=np.float32) for c in CONDITIONS}
    n_workers = args.workers
    print(f"\n[2/4] Running exact parallel NLLS across 200 cases x 5 conditions ({n_workers} workers)...")
    t_nlls = time.time()
    tasks = [(cid, data_dir) for cid in PATIENTS]
    done = 0
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = {ex.submit(_nlls_case_worker, t): t[0] for t in tasks}
        for fut in as_completed(futs):
            cid, out = fut.result()
            j = cid - 801
            for cond in CONDITIONS:
                nlls_preds[cond][j] = out[cond]
            done += 1
            if done % 40 == 0 or done == len(PATIENTS):
                print(f"  NLLS {done}/{len(PATIENTS)} cases ({time.time() - t_nlls:.1f}s)", flush=True)

    # ------------------------------------------------------------ 3. Load DL models & run GPU inference across 200x5
    print("\n[3/4] Running DL models across all 200 cases x 5 conditions...")
    mlp_model = PIA(device=str(device)).to(device)
    mlp_model.load_state_dict(torch.load(os.path.join(ckpt_dir, 'pia_baseline.pt'), map_location=device, weights_only=True))
    mlp_model.eval()

    cnn_model = CNN_PIA(device=str(device)).to(device)
    cnn_model.load_state_dict(torch.load(os.path.join(ckpt_dir, 'pia_cnn_best.pt'), map_location=device, weights_only=True))
    cnn_model.eval()

    mlp_ref = UNetRefiner().to(device)
    ck = torch.load(os.path.join(ckpt_dir, 'refiner_mlp_e2e_best.pt'), map_location=device, weights_only=True)
    mlp_ref.load_state_dict(ck['model_state_dict'] if isinstance(ck, dict) and 'model_state_dict' in ck else ck)
    mlp_ref.eval()

    cnn_ref = UNetRefiner().to(device)
    ck = torch.load(os.path.join(ckpt_dir, 'refiner_cnn_e2e_best.pt'), map_location=device, weights_only=True)
    cnn_ref.load_state_dict(ck['model_state_dict'] if isinstance(ck, dict) and 'model_state_dict' in ck else ck)
    cnn_ref.eval()

    def run_refiner(f, Dt, Ds, refiner):
        f_n = (f - 0.005) / 0.395
        dt_n = (Dt - 0.0001) / 0.0024
        ds_n = (Ds - 0.002) / 0.063
        pin = torch.tensor(np.stack([f_n, dt_n, ds_n]), dtype=torch.float32).unsqueeze(0).to(device)
        out = refiner(pin).squeeze(0).cpu().numpy()
        return (
            np.clip(out[0] * 0.395 + 0.005, 0.0, 0.45),
            np.clip(out[1] * 0.0024 + 0.0001, 0.0, 0.003),
            np.clip(out[2] * 0.063 + 0.002, 0.0, 0.07),
        )

    rrmse_keys = ['composite_total', 'composite_tumor', 'composite_nontumor',
                  'f_tumor', 'Dt_tumor', 'Dstar_tumor', 'f_nontumor', 'Dt_nontumor']
    bias_keys = ['bias_f_tumor', 'bias_Dt_tumor', 'bias_Dstar_tumor', 'bias_f_nontumor', 'bias_Dt_nontumor',
                 'rel_bias_Dt_tumor', 'rel_bias_Dstar_tumor', 'rel_bias_Dt_nontumor']
    all_keys = rrmse_keys + bias_keys

    raw = {c: {m: {k: [] for k in all_keys} for m in METHODS} for c in CONDITIONS}
    het_raw = {m: {p: {'gt_rim': [], 'gt_core': [], 'pred_rim': [], 'pred_core': [], 'gt_diff': [], 'pred_diff': []}
                   for p in ('f', 'Dt', 'Dstar')} for m in METHODS}

    for j, cid in enumerate(PATIENTS):
        prefix = os.path.join(data_dir, f"{cid:04d}")
        gt_dwi = np.load(f"{prefix}_gtDWIs.npy")
        ivim_gt = np.load(f"{prefix}_IVIMParam.npy")
        tissue = np.load(f"{prefix}_TissueType.npy")

        gt_mag = np.abs(gt_dwi).astype(np.float64)
        s0_gt = gt_mag[:, :, 0:1]
        n_re, n_im = noise_components(cid, SIGMA, gt_mag.shape)

        tumor_mask = (tissue == 8)
        rim_mask, core_mask = compute_rim_core_masks(tumor_mask)

        if j%20 == 0:
            print(f"  Inference {j}/{len(PATIENTS)}", flush=True)
        for cond in CONDITIONS:
            p_cond = make_condition_params(ivim_gt, tissue, cond)
            gt_f, gt_dt, gt_ds = p_cond[:, :, 0], p_cond[:, :, 1], p_cond[:, :, 2]
            if cond == 'id':
                sig_mag = gt_mag
            elif cond == 'ood_background':
                sig_mag = forward_ivim_signal(s0_gt, p_cond)
            else:
                sig_mag = gt_mag.copy()
                sig_mag[tumor_mask] = forward_ivim_signal(s0_gt, p_cond)[tumor_mask]
            noisy_img = np.sqrt((sig_mag + n_re) ** 2 + n_im ** 2)

            preds = {}
            nlls_arr = nlls_preds[cond][j]
            preds['nlls'] = (nlls_arr[:, :, 0].astype(np.float64),
                             nlls_arr[:, :, 1].astype(np.float64),
                             nlls_arr[:, :, 2].astype(np.float64))

            with torch.no_grad():
                samples = noisy_img.reshape(-1, 8)
                s0_clip = np.clip(samples[:, 0:1], 1e-8, None)
                samples_t = torch.from_numpy(samples / s0_clip).float().to(device)
                _, _, f_m, dt_m, ds_m = mlp_model(samples_t)
                f_m_np = f_m.cpu().numpy().reshape(200, 200)
                dt_m_np = dt_m.cpu().numpy().reshape(200, 200)
                ds_m_np = ds_m.cpu().numpy().reshape(200, 200)
                preds['mlp'] = (f_m_np, dt_m_np, ds_m_np)

                noisy_norm = noisy_img / np.clip(noisy_img[:, :, 0:1], 1e-8, None)
                in_4d = torch.from_numpy(noisy_norm.transpose(2, 0, 1)).float().unsqueeze(0).to(device)
                f_c, dt_c, ds_c = cnn_model(in_4d)
                f_c_np = f_c.squeeze().cpu().numpy()
                dt_c_np = dt_c.squeeze().cpu().numpy()
                ds_c_np = ds_c.squeeze().cpu().numpy()
                preds['cnn'] = (f_c_np, dt_c_np, ds_c_np)

                preds['mlp_ref'] = run_refiner(f_m_np, dt_m_np, ds_m_np, mlp_ref)
                preds['cnn_ref'] = run_refiner(f_c_np, dt_c_np, ds_c_np, cnn_ref)

            for m in METHODS:
                pf, pdt, pds = preds[m]
                cm = compute_case_metrics(pf, pdt, pds, gt_f, gt_dt, gt_ds, tissue)
                for k in all_keys:
                    raw[cond][m][k].append(cm[k])
                if cond == 'ood_heterogeneous':
                    for pname, parr, gtarr in (('f', pf, gt_f), ('Dt', pdt, gt_dt), ('Dstar', pds, gt_ds)):
                        gr = float(np.mean(gtarr[rim_mask]))
                        gc = float(np.mean(gtarr[core_mask]))
                        pr = float(np.mean(parr[rim_mask]))
                        pc = float(np.mean(parr[core_mask]))
                        het_raw[m][pname]['gt_rim'].append(gr)
                        het_raw[m][pname]['gt_core'].append(gc)
                        het_raw[m][pname]['pred_rim'].append(pr)
                        het_raw[m][pname]['pred_core'].append(pc)
                        het_raw[m][pname]['gt_diff'].append(gr - gc)
                        het_raw[m][pname]['pred_diff'].append(pr - pc)

    # ------------------------------------------------------------ 4. Parity assertions against baseline JSONs
    print("\n[4/4] Verifying ID parity, computing Wilcoxon tests, and saving JSON...")
    idx_20 = dl_ref['noise_levels'].index(0.05)
    for m in ('mlp', 'cnn', 'mlp_ref', 'cnn_ref'):
        exp_m = dl_ref['methods'][m]['composite_total']['mean'][idx_20]
        got_m = float(np.mean(raw['id'][m]['composite_total']))
        diff_m = abs(got_m - exp_m)
        print(f"  ID parity {m:8s}: got={got_m:.6f} exp={exp_m:.6f} diff={diff_m:.2e}")
        assert diff_m < 1e-5, f"ID mismatch for {m}: {diff_m}"
    exp_n = nl_ref['nlls']['composite_total']['mean'][nl_ref['noise_levels'].index(0.05)]
    got_n = float(np.mean(raw['id']['nlls']['composite_total']))
    diff_n = abs(got_n - exp_n)
    print(f"  ID parity {'nlls':8s}: got={got_n:.6f} exp={exp_n:.6f} diff={diff_n:.2e}")
    assert diff_n < 1e-5, f"ID mismatch for nlls: {diff_n}"

    # Build output JSON
    out_json = {
        'description': 'Out-of-distribution generalization and synthetic tumor-type stress test at SNR 20 (sigma=0.05)',
        'noise': {'sigma': SIGMA, 'snr': 20, 'avg_S0': AVG_S0, 'seed_formula': 'case*10000 + 7'},
        'cases': {'start': 801, 'end': 1000, 'n': len(PATIENTS)},
        'parameter_bounds_observed': bound_stats,
        'conditions': {},
        'heterogeneous_rim_core': {},
        'statistical_tests': {},
    }

    for cond in CONDITIONS:
        out_json['conditions'][cond] = {}
        for m in METHODS:
            entry = {}
            for k in rrmse_keys:
                entry[k] = summary_dict(raw[cond][m][k], include_per_patient=True)
            for k in bias_keys:
                entry[k] = summary_dict(raw[cond][m][k], include_per_patient=False)
            out_json['conditions'][cond][m] = entry

        # Paired Wilcoxon tests
        tests = {}
        pairs = [('mlp', 'nlls'), ('cnn', 'nlls'), ('mlp_ref', 'nlls'), ('cnn_ref', 'nlls'),
                 ('cnn_ref', 'cnn'), ('mlp_ref', 'mlp')]
        for a_m, b_m in pairs:
            pkey = f"{a_m}_vs_{b_m}"
            tests[pkey] = {}
            for met in ('composite_total', 'composite_tumor', 'composite_nontumor'):
                a = np.array(raw[cond][a_m][met], dtype=np.float64)
                b = np.array(raw[cond][b_m][met], dtype=np.float64)
                stat, pval = wilcoxon(a, b)
                tests[pkey][met] = {
                    'p_value': float(pval),
                    'wins_out_of_200': int(np.sum(a < b)),
                }
        out_json['statistical_tests'][cond] = tests

    for m in METHODS:
        out_json['heterogeneous_rim_core'][m] = {}
        for pname in ('f', 'Dt', 'Dstar'):
            hr = het_raw[m][pname]
            gt_d = np.array(hr['gt_diff'], dtype=np.float64)
            pr_d = np.array(hr['pred_diff'], dtype=np.float64)
            ratio = pr_d / gt_d
            out_json['heterogeneous_rim_core'][m][pname] = {
                'gt_rim_mean': float(np.mean(hr['gt_rim'])),
                'gt_core_mean': float(np.mean(hr['gt_core'])),
                'pred_rim_mean': float(np.mean(hr['pred_rim'])),
                'pred_core_mean': float(np.mean(hr['pred_core'])),
                'gt_contrast': summary_dict(gt_d),
                'pred_contrast': summary_dict(pr_d),
                'contrast_recovery_ratio': summary_dict(ratio),
            }

    out_path = os.path.join(results_dir, 'ood_evaluation.json')
    save_json(out_path, out_json)
    print(f"\nSaved {out_path} in {time.time() - t_start:.1f}s")

    # Print clean summary table
    print("\n=== OOD EVALUATION SUMMARY (SNR 20, N=200) ===")
    for cond in CONDITIONS:
        print(f"\n--- Condition: {cond} ---")
        print(f"{'Method':10s} | {'CompTot':13s} | {'CompTum':13s} | {'f_T':11s} | {'Dt_T':11s} | {'D*_T':11s} | {'f_NT':11s} | {'Dt_NT':11s}")
        for m in METHODS:
            c = out_json['conditions'][cond][m]
            print(f"{m:10s} | {c['composite_total']['mean']:.3f}±{c['composite_total']['std']:.3f}   "
                  f"| {c['composite_tumor']['mean']:.3f}±{c['composite_tumor']['std']:.3f}   "
                  f"| {c['f_tumor']['mean']:.3f}±{c['f_tumor']['std']:.3f} "
                  f"| {c['Dt_tumor']['mean']:.3f}±{c['Dt_tumor']['std']:.3f} "
                  f"| {c['Dstar_tumor']['mean']:.3f}±{c['Dstar_tumor']['std']:.3f} "
                  f"| {c['f_nontumor']['mean']:.3f}±{c['f_nontumor']['std']:.3f} "
                  f"| {c['Dt_nontumor']['mean']:.3f}±{c['Dt_nontumor']['std']:.3f}")


if __name__ == '__main__':
    main()
