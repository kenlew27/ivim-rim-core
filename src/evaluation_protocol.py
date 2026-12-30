"""Shared protocol for the controlled-noise benchmark and paired comparisons."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("PIA_DATA_DIR") or ROOT / "data")
FULL_NOISE_LEVELS = [1e-5, 1e-4, 1e-3, 0.005, 0.01, 0.02, 0.033, 0.05, 0.1, 0.15, 0.2, 0.25]
BENCHMARK = [0.02, 0.05, 0.1, 0.2]
QUICK_LEVELS = [1e-3, 0.01, 0.05, 0.1]
CASES = list(range(801, 1001))
METHODS = ("mlp", "cnn", "mlp_ref", "cnn_ref")
METRICS = ("f_tumor", "f_nontumor", "Dt_tumor", "Dt_nontumor",
           "Dstar_tumor", "Dstar_nontumor", "composite_total", "composite_tumor")
# The calibration is supplied locally. Never infer it from the test split.
def local_s0():
    raw = os.environ.get("PIA_AVG_S0")
    if not raw:
        return None
    mean = float(raw)
    if not np.isfinite(mean) or mean <= 0:
        raise ValueError("PIA_AVG_S0 must be a finite positive signal.")
    return mean


AVG_S0 = local_s0()


def require_s0():
    if AVG_S0 is None:
        raise ValueError("Set PIA_AVG_S0 from the training reference. See README.md.")
    return AVG_S0


NOISE = {"avg_S0": AVG_S0, "generator": "numpy.RandomState",
         "seed": "case * 10000 + full_noise_index", "schedule": FULL_NOISE_LEVELS}


def run_dir(kind, quick=False):
    return ROOT / kind / ("quick" if quick else "")


def require_test_data(data_dir, cases):
    for case in cases:
        for suffix in ("gtDWIs", "IVIMParam", "TissueType"):
            path = Path(data_dir) / f"{case:04d}_{suffix}.npy"
            if not path.is_file():
                raise FileNotFoundError(f"Required case file missing: {path}. Check PIA_DATA_DIR.")


def noise_components(case, sigma, shape):
    """Use the index in the original sweep even for subsets and smoke tests."""
    rng = np.random.RandomState(case * 10000 + FULL_NOISE_LEVELS.index(sigma))
    std = sigma * require_s0()
    return rng.normal(0, std, shape), rng.normal(0, std, shape)


def noisy_signal(signal, case, sigma):
    magnitude = np.abs(signal).astype(np.float64)
    real, imag = noise_components(case, sigma, magnitude.shape)
    return np.sqrt((magnitude + real) ** 2 + imag ** 2)


def save_json(path, data):
    """Keep the last usable file intact if serialization or a long run fails."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False)
    temp_path = Path(tmp.name)
    try:
        with tmp:
            json.dump(data, tmp, indent=2, allow_nan=False)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def validate_pairing(dl, nl, cases=CASES):
    """Only the original full DL export lacks case IDs. It uses ascending test order."""
    if not set(nl["noise_levels"]).issubset(dl["noise_levels"]):
        raise ValueError("The DL sweep is missing NLLS benchmark levels")
    ids = nl.get("patient_indices", nl.get("patients"))
    if ids != cases or nl.get("patients", cases) != cases:
        raise ValueError("NLLS case IDs or order do not match the requested cohort")
    dl_ids = dl.get("patient_indices")
    if dl_ids is None and "noise" not in dl and dl["noise_levels"] == FULL_NOISE_LEVELS:
        dl_ids = CASES
    if dl_ids != cases:
        raise ValueError("Network case IDs or order do not match NLLS")
    if (dl.get("noise") != nl.get("noise") or nl.get("noise", NOISE) != NOISE
            or nl.get("deterministic_seed") is not True):
        raise ValueError("Incompatible noise protocols. Rerun both evaluations together.")


def scores(values, cases, label):
    arr = np.asarray(values, dtype=float)
    if arr.shape != (len(cases),) or not np.isfinite(arr).all():
        raise ValueError(f"{label}: expected {len(cases)} finite case scores")
    return arr


def summarize_nlls(nl, dl=None, cases=CASES):
    """Summarize complete scores and, if supplied, compare aligned DL scores."""
    from scipy.stats import wilcoxon

    levels = nl["noise_levels"]
    if dl is not None:
        validate_pairing(dl, nl, cases)
    metrics = nl["nlls"]
    background = {}
    for sigma in levels:
        key = str(sigma)
        f, dt = (scores(metrics[k]["per_patient"][key], cases, k)
                 for k in ("f_nontumor", "Dt_nontumor"))
        background[key] = ((f + dt) / 2).tolist()
    metrics["composite_nontumor"] = {"per_patient": background}
    for name, metric in metrics.items():
        rows = [scores(metric["per_patient"][str(s)], cases, name) for s in levels]
        metric["mean"] = [float(row.mean()) for row in rows]
        metric["std"] = [float(row.std()) for row in rows]

    nl["wilcoxon_tests"] = {}
    if dl is None:
        return
    for method, data in dl["methods"].items():
        if method == "nlls":
            continue
        p_values = []
        for sigma in levels:
            i = dl["noise_levels"].index(sigma)
            a = scores(data["composite_total"]["per_patient"][i], cases, method)
            b = metrics["composite_total"]["per_patient"][str(sigma)]
            p_values.append(1.0 if np.array_equal(a, b) else float(wilcoxon(a, b).pvalue))
        nl["wilcoxon_tests"][f"{method}_vs_nlls"] = {
            "p_values": p_values, "significant": [p < 0.05 for p in p_values],
            "noise_levels": levels,
        }

def training_mean_s0(data_dir, cases=range(1, 601)):
    """Recompute the non-air voxel-weighted reference without using validation or test data."""
    total, count = 0.0, 0
    for case in cases:
        prefix = Path(data_dir) / f"{case:04d}"
        tissue = np.load(f"{prefix}_TissueType.npy")
        dwi = np.load(f"{prefix}_gtDWIs.npy")
        values = np.abs(dwi[:, :, 0][tissue != 1])
        if not values.size or not np.isfinite(values).all():
            raise ValueError(f"Invalid tissue signal in case {case}")
        total += values.sum(dtype=np.float64)
        count += values.size
    return float(total / count)


if __name__ == "__main__":
    measured = training_mean_s0(DATA_DIR)
    print(f"{measured:.6f}")
    if AVG_S0 is not None and round(measured, 6) != AVG_S0:
        raise SystemExit("Training mean differs from PIA_AVG_S0. Check the input data.")
