import argparse
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from evaluation_protocol import (BENCHMARK, CASES, DATA_DIR, FULL_NOISE_LEVELS, METHODS,
                                 METRICS, NOISE, QUICK_LEVELS, noisy_signal, require_test_data,
                                 run_dir, save_json, scores, summarize_nlls)
from utils import rRMSE_per_param, fit_biExponential_model
from PIA import PIA, CNN_PIA, UNetRefiner


def get_args():
    parser = argparse.ArgumentParser(description="Evaluate IVIM estimation methods comprehensively")
    parser.add_argument("--quick", action="store_true", help="Use only 20 test patients and 4 noise levels for fast iteration")
    parser.add_argument("--skip-nlls", action="store_true", help="Skip NLLS entirely (it's very slow)")
    parser.add_argument("--nlls-sigmas", type=float, nargs="+", default=BENCHMARK,
                        help="Noise levels at which to run NLLS (default: 0.02 0.05 0.1 0.2)")
    parser.add_argument("--skip-ivim-net", action="store_true", help="Disable the optional IVIM-NET comparator")
    parser.add_argument("--device", type=str, default="auto", help="Device: cpu or cuda (default: auto-detect)")
    parser.add_argument("--output", type=Path, help="Output JSON path")
    parser.add_argument("--checkpoint-dir", type=Path, default=run_dir("checkpoints"))
    args = parser.parse_args()
    args.output = args.output or run_dir("results", args.quick) / "evaluation_detailed.json"
    if args.output.name == "nlls_subset_results.json":
        parser.error("The DL output cannot use the NLLS result name")
    if args.quick and args.output.parent.resolve() == run_dir("results").resolve():
        parser.error("Use a separate results directory for --quick")
    unknown = set(args.nlls_sigmas) - set(FULL_NOISE_LEVELS)
    if unknown:
        parser.error(f"Unknown noise levels: {sorted(unknown)}")
    return args


def evaluate():
    args = get_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    print(f"Using device: {device}")

    b_values = np.array([0, 5, 50, 100, 200, 500, 800, 1000])

    noise_levels = QUICK_LEVELS if args.quick else FULL_NOISE_LEVELS
    patient_indices = CASES[:20] if args.quick else CASES
    require_test_data(DATA_DIR, patient_indices)

    # Load Models
    models = {}

    def _load_ckpt(name):
        path = args.checkpoint_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Required checkpoint not found: {path}")
        return torch.load(path, map_location=device, weights_only=True)

    # MLP
    print("Loading MLP-PIA...")
    mlp_model = PIA(device=str(device)).to(device)
    mlp_model.load_state_dict(_load_ckpt("pia_baseline.pt"))
    mlp_model.eval()
    models["mlp"] = mlp_model

    # CNN
    print("Loading CNN-PIA...")
    cnn_model = CNN_PIA(device=str(device)).to(device)
    cnn_model.load_state_dict(_load_ckpt("pia_cnn_best.pt"))
    cnn_model.eval()
    models["cnn"] = cnn_model

    # MLP Refiner
    print("Loading MLP-Refiner...")
    mlp_refiner = UNetRefiner().to(device)
    ckpt = _load_ckpt("refiner_mlp_e2e_best.pt")
    state = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt
    mlp_refiner.load_state_dict(state)
    mlp_refiner.eval()
    models["mlp_ref"] = mlp_refiner

    # CNN Refiner
    print("Loading CNN-Refiner...")
    cnn_refiner = UNetRefiner().to(device)
    ckpt = _load_ckpt("refiner_cnn_e2e_best.pt")
    state = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt
    cnn_refiner.load_state_dict(state)
    cnn_refiner.eval()
    models["cnn_ref"] = cnn_refiner

    # The paper reports four networks. Never benchmark an untrained optional model.
    ivim_path = args.checkpoint_dir / "ivim_net_best.pt"
    dl_methods = list(METHODS)
    if ivim_path.is_file() and not args.skip_ivim_net:
        from ivim_net import IVIM_NEToptim
        ivim_net = IVIM_NEToptim(device=str(device)).to(device)
        ivim_net.load_state_dict(_load_ckpt(ivim_path.name))
        models["ivim_net"] = ivim_net.eval()
        dl_methods.append("ivim_net")

    selected = [] if args.skip_nlls else [s for s in noise_levels if s in args.nlls_sigmas]
    if not args.skip_nlls and not selected:
        raise ValueError("No requested NLLS noise levels are in the selected sweep")
    all_method_names = (["nlls"] if selected else []) + dl_methods
    results = {
        "noise_levels": noise_levels, "patient_indices": patient_indices, "noise": NOISE,
        "nlls_sigmas": selected,
        "methods": {m: {k: {"mean": [], "std": [], "per_patient": []} for k in METRICS}
                    for m in all_method_names},
        "statistical_tests": {},
    }

    for noise_idx, sigma in enumerate(noise_levels):
        run_nlls = sigma in selected
        active_methods = (["nlls"] if run_nlls else []) + dl_methods
        print(f"\nProcessing noise level {sigma} ({noise_idx+1}/{len(noise_levels)})"
              + (" [+NLLS]" if run_nlls else ""))

        # Temporary storage for this noise level
        level_results = {m: {k: [] for k in METRICS} for m in active_methods}

        for p_idx in tqdm(patient_indices, desc="Patients"):
            prefix = DATA_DIR / f"{p_idx:04d}"
            signal = np.load(f"{prefix}_gtDWIs.npy")
            gt_params = np.load(f"{prefix}_IVIMParam.npy")
            tissue = np.load(f"{prefix}_TissueType.npy")
            gt_f, gt_dt, gt_ds = np.moveaxis(gt_params, -1, 0)
            noisy_img = noisy_signal(signal, p_idx, sigma)

            # --- Inference for each method ---

            preds = {}

            if run_nlls:
                # NLLS (only at selected noise levels)
                pred_nlls = fit_biExponential_model(noisy_img, b_values)
                preds["nlls"] = (pred_nlls[:,:,0], pred_nlls[:,:,1], pred_nlls[:,:,2])

            with torch.no_grad():
                # MLP
                height, width = tissue.shape
                samples = noisy_img.reshape(-1, 8)
                s0 = np.clip(samples[:, 0:1], 1e-8, None)
                samples = samples / s0
                samples_t = torch.from_numpy(samples).float().to(device)

                _, _, f_mlp, Dt_mlp, Dstar_mlp = models["mlp"](samples_t)
                f_mlp_np = f_mlp.cpu().numpy().reshape(height, width)
                Dt_mlp_np = Dt_mlp.cpu().numpy().reshape(height, width)
                Dstar_mlp_np = Dstar_mlp.cpu().numpy().reshape(height, width)
                preds["mlp"] = (f_mlp_np, Dt_mlp_np, Dstar_mlp_np)

                # CNN
                noisy_norm = noisy_img / np.clip(noisy_img[:, :, 0:1], 1e-8, None)
                input_4d = torch.from_numpy(noisy_norm.transpose(2, 0, 1)).float().unsqueeze(0).to(device)
                f_cnn, Dt_cnn, Dstar_cnn = models["cnn"](input_4d)
                f_cnn_np = f_cnn.squeeze().cpu().numpy()
                Dt_cnn_np = Dt_cnn.squeeze().cpu().numpy()
                Dstar_cnn_np = Dstar_cnn.squeeze().cpu().numpy()
                preds["cnn"] = (f_cnn_np, Dt_cnn_np, Dstar_cnn_np)

                # Refiners
                def refine(f, Dt, Ds, refiner):
                    f_norm = (f - 0.005) / 0.395
                    Dt_norm = (Dt - 0.0001) / 0.0024
                    Ds_norm = (Ds - 0.002) / 0.063
                    param_input = torch.tensor(np.stack([f_norm, Dt_norm, Ds_norm]), dtype=torch.float32).unsqueeze(0).to(device)
                    refined = refiner(param_input).squeeze(0).cpu().numpy()
                    f_ref = np.clip(refined[0] * 0.395 + 0.005, 0.0, 0.45)
                    Dt_ref = np.clip(refined[1] * 0.0024 + 0.0001, 0.0, 0.003)
                    Ds_ref = np.clip(refined[2] * 0.063 + 0.002, 0.0, 0.07)
                    return f_ref, Dt_ref, Ds_ref

                preds["mlp_ref"] = refine(f_mlp_np, Dt_mlp_np, Dstar_mlp_np, models["mlp_ref"])
                preds["cnn_ref"] = refine(f_cnn_np, Dt_cnn_np, Dstar_cnn_np, models["cnn_ref"])

                # IVIM-NET
                if "ivim_net" in dl_methods:
                    _, f_ivim, Dt_ivim, Dstar_ivim = models["ivim_net"](samples_t)
                    preds["ivim_net"] = (f_ivim.cpu().numpy().reshape(height, width),
                                         Dt_ivim.cpu().numpy().reshape(height, width),
                                         Dstar_ivim.cpu().numpy().reshape(height, width))

            # Calculate metrics
            for m in active_methods:
                p_f, p_dt, p_ds = preds[m]
                metrics = rRMSE_per_param(p_f, p_dt, p_ds, gt_f, gt_dt, gt_ds, tissue)
                for k in METRICS:
                    level_results[m][k].append(metrics[k])

        for m, metrics in level_results.items():
            for k, values in metrics.items():
                arr = scores(values, patient_indices, f"{m} {k} at {sigma}")
                record = results["methods"][m][k]
                record["per_patient"].append(values)
                record["mean"].append(float(arr.mean()))
                record["std"].append(float(arr.std()))

    if selected:
        subset = {
            "noise_levels": selected, "patient_indices": patient_indices,
            "deterministic_seed": True, "noise": NOISE,
            "nlls": {k: {"per_patient": dict(zip(map(str, selected), metric["per_patient"]))}
                     for k, metric in results["methods"]["nlls"].items()},
        }
        summarize_nlls(subset, results, patient_indices)
        for name, test in subset["wilcoxon_tests"].items():
            results["statistical_tests"][name] = {
                "wilcoxon_p": test["p_values"], "significant_005": test["significant"],
                "noise_levels": selected,
            }
        save_json(args.output.with_name("nlls_subset_results.json"), subset)

    save_json(args.output, results)
    print(f"Evaluation complete. Results saved to {args.output}")


if __name__ == "__main__":
    evaluate()
