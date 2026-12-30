"""Sensitivity of the Stage 2 refiner to the tumor weight gamma (Eq. 7).

The Stage 1 encoder stays
frozen and Stage 2 is retrained with gamma in {2, 5, 10}. The sweep uses
Adam with lr 1e-4, 200 epochs, seed 42, the same
case order, and checkpoint selection by the lowest validation composite rRMSE
checked every 5 epochs. Each sweep run resets the seed just before building
the refiner. train_refiner.py seeds before Stage 1 construction, so the released
run and the sweep can start from different weights. Stage 1 is frozen, so its outputs
are computed once and cached. The cached outputs are mathematically identical
to recomputing them at every step, as train_refiner.py does.

Each selected checkpoint is evaluated on:
  (a) the validation set (cases 0601-0800) with the challenge-provided noisy
      k-space data. This is the data used for checkpoint selection.
  (b) the held-out test set (cases 0801-1000) at the primary benchmark,
      sigma = 0.05 (SNR 20). The deterministic noise seeds are identical to
      evaluate_comprehensive.py (seed = case * 10000 + 7).
The released gamma = 5 checkpoint is evaluated the same way for reference.

Usage (from src/):
    python gamma_sensitivity.py --stage1 cnn
    python gamma_sensitivity.py --stage1 mlp
Data directory: --data_dir, or the PIA_DATA_DIR environment variable, or ../data/
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from PIA import PIA, CNN_PIA, UNetRefiner
from utils import rRMSE_per_param
from evaluation_protocol import DATA_DIR, noisy_signal, run_dir, save_json

B_VALUES = [0, 5, 50, 100, 200, 500, 800, 1000]
NORM = UNetRefiner.NORM
METRICS = ['composite_total', 'composite_tumor', 'f_tumor', 'Dt_tumor', 'Dstar_tumor',
           'f_nontumor', 'Dt_nontumor']


def load(data_dir, idx, suffix):
    return np.load(os.path.join(data_dir, f"{idx:04d}{suffix}"))


def normalize_params(f, Dt, Ds):
    return torch.cat([(f - NORM['f']['min']) / NORM['f']['range'],
                      (Dt - NORM['Dt']['min']) / NORM['Dt']['range'],
                      (Ds - NORM['Dstar']['min']) / NORM['Dstar']['range']], dim=1)


def denormalize_params(r):
    f = torch.clamp(r[:, 0:1] * NORM['f']['range'] + NORM['f']['min'], 0.0, 0.45)
    Dt = torch.clamp(r[:, 1:2] * NORM['Dt']['range'] + NORM['Dt']['min'], 0.0, 0.003)
    Ds = torch.clamp(r[:, 2:3] * NORM['Dstar']['range'] + NORM['Dstar']['min'], 0.0, 0.07)
    return f, Dt, Ds


def stage1_from_mag(stage1, kind, mag, device, clip_eps=None):
    """Run frozen Stage 1 on a magnitude image (H, W, 8). Returns normalized (1,3,H,W)."""
    if clip_eps is None:  # training-script convention (train_refiner.py)
        s0 = mag[:, :, 0:1].copy()
        s0[s0 == 0] = 1.0
    else:                 # evaluation-script convention (evaluate_comprehensive.py)
        s0 = np.clip(mag[:, :, 0:1], clip_eps, None)
    norm = mag / s0
    H, W = norm.shape[:2]
    with torch.no_grad():
        if kind == 'cnn':
            x = torch.from_numpy(norm.transpose(2, 0, 1)[np.newaxis]).float().to(device)
            f, Dt, Ds = stage1(x)
        else:
            x = torch.from_numpy(norm.reshape(-1, 8)).float().to(device)
            _, _, f, Dt, Ds = stage1(x)
            f, Dt, Ds = f.view(1, 1, H, W), Dt.view(1, 1, H, W), Ds.view(1, 1, H, W)
    return normalize_params(f, Dt, Ds)


def summarize(rows):
    return {k: {'mean': float(np.mean([r[k] for r in rows])),
                'std': float(np.std([r[k] for r in rows])),
                'n': len(rows)} for k in METRICS}


def evaluate(refiner, cache):
    refiner.eval()
    rows = []
    with torch.no_grad():
        for s1n, gt, tissue in cache:
            f, Dt, Ds = denormalize_params(refiner(s1n))
            rows.append(rRMSE_per_param(f[0, 0].cpu().numpy(), Dt[0, 0].cpu().numpy(),
                                        Ds[0, 0].cpu().numpy(), gt[:, :, 0], gt[:, :, 1],
                                        gt[:, :, 2], tissue))
    return rows


def load_encoder(kind, device):
    if kind == 'cnn':
        stage1 = CNN_PIA(b_values=B_VALUES, device=device).to(device)
        stage1.load_state_dict(torch.load(run_dir('checkpoints') / 'pia_cnn_best.pt', map_location=device, weights_only=True))
        released = run_dir('checkpoints') / 'refiner_cnn_e2e_best.pt'
    else:
        stage1 = PIA(b_values=B_VALUES, device=device).to(device)
        stage1.load_state_dict(torch.load(run_dir('checkpoints') / 'pia_baseline.pt', map_location=device, weights_only=True))
        released = run_dir('checkpoints') / 'refiner_mlp_e2e_best.pt'
    stage1.eval()
    for p in stage1.parameters():
        p.requires_grad = False

    return stage1, released


def cache_inputs(stage1, kind, data_dir, device):
    # ---- cache training data (cases 1-600, challenge-provided noisy k-space) ----
    t0 = time.time()
    train = []
    for i in range(1, 601):
        tissue = load(data_dir, i, '_TissueType.npy')
        k = load(data_dir, i, '_NoisyDWIk.npy')
        gt = load(data_dir, i, '_IVIMParam.npy').real
        mag = np.abs(np.fft.ifft2(k, axes=(0, 1), norm='ortho'))
        s1n = stage1_from_mag(stage1, kind, mag, device)
        gt_t = torch.from_numpy(gt.transpose(2, 0, 1)[np.newaxis]).float().to(device)
        gtn = normalize_params(gt_t[:, 0:1], gt_t[:, 1:2], gt_t[:, 2:3])
        body = (tissue != 1).astype(np.float32)
        tumor = (tissue == 8).astype(np.float32)
        train.append((s1n, gtn, body, tumor))
    print(f"cached training set in {time.time() - t0:.0f}s")

    # ---- cache validation data (cases 601-800, challenge-provided noise) ----
    val = []
    for i in range(601, 801):
        tissue = load(data_dir, i, '_TissueType.npy')
        k = load(data_dir, i, '_NoisyDWIk.npy')
        gt = load(data_dir, i, '_IVIMParam.npy').real
        mag = np.abs(np.fft.ifft2(k, axes=(0, 1), norm='ortho'))
        val.append((stage1_from_mag(stage1, kind, mag, device), gt, tissue))

    # ---- cache test data at sigma = 0.05 (identical noise to evaluate_comprehensive.py) ----
    test = []
    for i in range(801, 1001):
        sig = np.abs(load(data_dir, i, '_gtDWIs.npy')).astype(np.float64)
        gt = load(data_dir, i, '_IVIMParam.npy')
        tissue = load(data_dir, i, '_TissueType.npy')
        mag = noisy_signal(sig, i, 0.05)
        test.append((stage1_from_mag(stage1, kind, mag, device, clip_eps=1e-8), gt, tissue))
    print(f"cached val/test in {time.time() - t0:.0f}s")

    return train, val, test


def train_epoch(refiner, opt, train, weights):
    refiner.train()
    losses = []
    for (s1n, gtn, _, _), w in zip(train, weights, strict=True):
        loss = torch.mean(w * (refiner(s1n) - gtn) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.detach())
    # Synchronize once per epoch, preserving case order and one update per case.
    avg = sum(torch.stack(losses).cpu().tolist()) / len(train)
    if not np.isfinite(avg):
        raise ValueError('Non-finite training loss')
    return avg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage1', choices=['cnn', 'mlp'], default='cnn')
    ap.add_argument('--gammas', type=float, nargs='+', default=[2.0, 5.0, 10.0])
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--data_dir', default=DATA_DIR)
    ap.add_argument('--out', default=str(run_dir("results") / "gamma_sensitivity_{stage1}.json"))
    args = ap.parse_args()
    if args.epochs < 5:
        ap.error("At least 5 epochs are needed for checkpoint selection")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"device={device}  stage1={args.stage1}  gammas={args.gammas}")
    ckpt_dir = run_dir('checkpoints') / 'gamma_sweep'
    os.makedirs(ckpt_dir, exist_ok=True)

    stage1, released = load_encoder(args.stage1, device)
    train, val, test = cache_inputs(stage1, args.stage1, args.data_dir, device)

    results = {'stage1': args.stage1, 'epochs': args.epochs, 'lr': args.lr, 'seed': args.seed,
               'initialization': 'reset seed immediately before each sweep refiner',
               'selection': 'lowest validation composite rRMSE, checked every 5 epochs',
               'validation_noise': 'challenge-provided noisy k-space (cases 0601-0800)',
               'test_noise': 'controlled Rician, sigma=0.05 (SNR 20), seeds case*10000+7 (cases 0801-1000)',
               'runs': {}}

    # Released checkpoint (gamma = 5) for reference
    ref = UNetRefiner().to(device)
    ck = torch.load(released, map_location=device, weights_only=False)
    ref.load_state_dict(ck['model_state_dict'] if isinstance(ck, dict) and 'model_state_dict' in ck else ck)
    results['runs']['released_gamma5'] = {'gamma': 5.0, 'checkpoint': os.path.basename(released),
                                          'validation': summarize(evaluate(ref, val)),
                                          'test_snr20': summarize(evaluate(ref, test))}
    print('released:', results['runs']['released_gamma5']['validation']['composite_total'],
          results['runs']['released_gamma5']['test_snr20']['composite_total'])

    for gamma in args.gammas:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        refiner = UNetRefiner().to(device)
        opt = torch.optim.Adam(refiner.parameters(), lr=args.lr)
        best, best_ep, hist = float('inf'), -1, []
        path = os.path.join(ckpt_dir, f"refiner_{args.stage1}_gamma{gamma:g}.pt")
        weights = [torch.from_numpy((b + (gamma - 1.0) * t)[np.newaxis, np.newaxis]).float().to(device)
                   for _, _, b, t in train]
        t1 = time.time()
        for ep in range(args.epochs):
            avg = train_epoch(refiner, opt, train, weights)
            if (ep + 1) % 5 == 0:
                v = float(np.mean([r['composite_total'] for r in evaluate(refiner, val)]))
                hist.append({'epoch': ep + 1, 'train_loss': avg, 'val_composite_total': v})
                if v < best:
                    best, best_ep = v, ep + 1
                    torch.save(refiner.state_dict(), path)
                print(f"gamma={gamma:g} ep {ep + 1}: train {avg:.6f} val {v:.4f} "
                      f"(best {best:.4f} @ {best_ep}) [{time.time() - t1:.0f}s]", flush=True)
        if best_ep == -1:
            raise ValueError(f"No valid validation score for gamma={gamma}")
        refiner.load_state_dict(torch.load(path, map_location=device, weights_only=False))
        results['runs'][f"gamma{gamma:g}"] = {
            'gamma': gamma, 'checkpoint': os.path.basename(path), 'best_epoch': best_ep,
            'validation': summarize(evaluate(refiner, val)),
            'test_snr20': summarize(evaluate(refiner, test)),
            'history': hist}
    out = args.out.format(stage1=args.stage1)
    save_json(out, results)
    print(f"saved {out}")


if __name__ == '__main__':
    main()
