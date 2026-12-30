"""Train MLP-PIA (Stage 1) on 600-case training set with checkpoint/resume.

Self-supervised: physics decoder loss. Auto-resumes from last checkpoint.

Usage:
    python train_pia_mlp.py [--epochs 500] [--lr 3e-4] [--quick]
"""
import argparse
import os
import time
import numpy as np
import torch
from torch import optim
from evaluation_protocol import DATA_DIR, run_dir
from PIA import PIA
from utils import read_data as _read_data


def read_data(file_dir, fname, idx, max_retries=5):
    """Wrapper around utils.read_data with retries for transient file locks."""
    for attempt in range(max_retries):
        try:
            return _read_data(file_dir, fname, idx)
        except PermissionError:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)  # exponential backoff: 1, 2, 4, 8, 16s
            else:
                raise

def save_training_state(model, optimizer, epoch, best_val, path):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_val_loss': best_val,
    }, path)

def main():
    parser = argparse.ArgumentParser(description="Train MLP-PIA (Stage 1)")
    parser.add_argument('--epochs', type=int, default=None, help="Number of training epochs")
    parser.add_argument('--lr', type=float, default=3e-4, help="Learning rate")
    parser.add_argument('--quick', action='store_true', help="Quick mode (20 patients, fewer epochs)")
    parser.add_argument('--seed', type=int, default=42, help="Random seed for reproducibility")
    args = parser.parse_args()
    if args.epochs is None:
        args.epochs = 5 if args.quick else 500
    if args.epochs <= 0:
        parser.error("--epochs must be positive")
    checkpoint_dir = run_dir("checkpoints", args.quick)

    CKPT_BEST = checkpoint_dir / 'pia_baseline.pt'
    CKPT_RESUME = checkpoint_dir / 'pia_baseline_training.pt'

    # Reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    num_train = 20 if args.quick else 600
    num_val = 20 if args.quick else 200

    file_dir = DATA_DIR
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    b_values = [0, 5, 50, 100, 200, 500, 800, 1000]

    model = PIA(b_values=b_values, device=device).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float('inf')
    start_epoch = 0

    # Resume from checkpoint
    if os.path.exists(CKPT_RESUME):
        ckpt = torch.load(CKPT_RESUME, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        start_epoch = ckpt['epoch'] + 1
        best_val_loss = ckpt['best_val_loss']
        print(f"Resumed from epoch {start_epoch} (best_val_loss={best_val_loss:.6f})")

    for ep in range(start_epoch, args.epochs):
        model.train()
        train_loss = 0.0
        train_count = 0

        for case_idx in range(1, num_train + 1):
            tissue = read_data(file_dir, '_TissueType.npy', case_idx)
            k = read_data(file_dir, '_NoisyDWIk.npy', case_idx)
            noisy = np.abs(np.fft.ifft2(k, axes=(0, 1), norm='ortho'))

            coordBody = np.argwhere(tissue != 1)
            if coordBody.shape[0] == 0:
                continue

            ix, jx = coordBody[:, 0], coordBody[:, 1]
            signal = noisy[ix, jx, :]
            S0 = signal[:, 0:1].copy()
            S0[S0 == 0] = 1.0
            signal = signal / S0

            signal_tensor = torch.from_numpy(signal.real).to(device).float()
            S_pred, _, f, Dt, Dstar = model(signal_tensor)
            loss = model.loss_function(S_pred, signal_tensor)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * signal_tensor.shape[0]
            train_count += signal_tensor.shape[0]

        if not train_count or not np.isfinite(train_loss):
            raise ValueError("Training produced no valid loss")
        avg_train = train_loss / train_count if train_count > 0 else 0
        print(f"Epoch {ep+1}/{args.epochs}, Train Loss: {avg_train:.6f}")

        # Validation every 10 epochs
        if (ep + 1) % 10 == 0 or ep + 1 == args.epochs:
            model.eval()
            val_loss = 0.0
            val_count = 0

            with torch.no_grad():
                for case_idx in range(601, 601 + num_val):
                    tissue = read_data(file_dir, '_TissueType.npy', case_idx)
                    k = read_data(file_dir, '_NoisyDWIk.npy', case_idx)
                    noisy = np.abs(np.fft.ifft2(k, axes=(0, 1), norm='ortho'))

                    coordBody = np.argwhere(tissue != 1)
                    if coordBody.shape[0] == 0:
                        continue

                    ix, jx = coordBody[:, 0], coordBody[:, 1]
                    signal = noisy[ix, jx, :]
                    S0 = signal[:, 0:1].copy()
                    S0[S0 == 0] = 1.0
                    signal = signal / S0

                    signal_tensor = torch.from_numpy(signal.real).to(device).float()
                    S_pred, _, f, Dt, Dstar = model(signal_tensor)
                    loss = model.loss_function(S_pred, signal_tensor)

                    val_loss += loss.item() * signal_tensor.shape[0]
                    val_count += signal_tensor.shape[0]

            avg_val = val_loss / val_count if val_count > 0 else float('inf')
            print(f"  Val Loss: {avg_val:.6f}")

            if not np.isfinite(avg_val):
                raise ValueError("Validation produced no valid score")
            if avg_val < best_val_loss:
                best_val_loss = avg_val
                torch.save(model.state_dict(), CKPT_BEST)
                print(f"  Saved new best model (val_loss={avg_val:.6f})")

        # Save training state for resume
        save_training_state(model, optimizer, ep, best_val_loss, CKPT_RESUME)

    if not CKPT_BEST.is_file():
        raise RuntimeError("No validated checkpoint was saved")
    if os.path.exists(CKPT_RESUME):
        os.remove(CKPT_RESUME)
    print("Training complete.")

if __name__ == '__main__':
    main()
