"""Standalone implementations of the study interfaces for secondary analyses.

Only the article's data conventions, parameter bounds and mathematical
methods are needed. No organizer software or examples are imported.
"""
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit


def read_data(file_dir, fname, i):
    return np.load(Path(file_dir) / f"{i:04d}{fname}", allow_pickle=False)


def rRMSE(x, y, t, is_f=False):
    """Equation 8, first for tumor and then for non-air tissue outside tumor."""
    tissue = np.asarray(t).ravel()
    residual = np.asarray(x).ravel() - np.asarray(y).ravel()
    if not is_f:
        residual = residual / np.maximum(1e-10, np.abs(np.asarray(y).ravel()))

    def rms(selected):
        values = residual[selected]
        if values.size == 0:
            return 0.0
        return np.sqrt(np.mean(values**2))

    return rms(tissue == 8), rms((tissue != 8) & (tissue != 1))


def rRMSE_per_param(x_f, x_dt, x_ds, y_f, y_dt, y_ds, t):
    scores = {}
    for label, estimate, target in (("f", x_f, y_f), ("Dt", x_dt, y_dt),
                                    ("Dstar", x_ds, y_ds)):
        inside, outside = rRMSE(estimate, target, t, is_f=(label == "f"))
        scores[label + "_tumor"] = inside
        scores[label + "_nontumor"] = outside
    tumor = (scores["f_tumor"] + scores["Dt_tumor"] + scores["Dstar_tumor"]) / 3
    background = (scores["f_nontumor"] + scores["Dt_nontumor"]) / 2
    scores.update(composite_tumor=tumor, composite_total=tumor + background)
    return {key: float(value) for key, value in scores.items()}


def rRMSE_per_case(x_f, x_dt, x_ds, y_f, y_dt, y_ds, t):
    metrics = rRMSE_per_param(x_f, x_dt, x_ds, y_f, y_dt, y_ds, t)
    return metrics["composite_total"], metrics["composite_tumor"]


def funcBiExp(b, f, Dt, Ds):
    """Two independent diffusion components, with b in s/mm²."""
    slow, fast = np.exp(-Dt * b), np.exp(-Ds * b)
    return slow * (1.0 - f) + fast * f


def _start(b, relative_signal):
    keep = b >= 200
    try:
        slope, intercept = np.polyfit(b[keep], np.log(np.maximum(
            relative_signal[keep], 1e-10)), deg=1)
    except (ValueError, FloatingPointError, TypeError, np.linalg.LinAlgError):
        return (0.15, 0.0015, 0.008)
    tissue_d = np.clip(-slope, 0.00001, 0.0029)
    fast_d = np.clip(10 * tissue_d, 0.003, 0.10)
    return (np.clip(1 - np.exp(intercept), 0.01, 0.99), tissue_d, fast_d)


def fit_biExponential_model(arr3D_img, arr1D_b):
    """Return maps in f, Dt, D* order. Keep the segmented start if fitting fails."""
    images = np.asarray(arr3D_img)
    b = np.asarray(arr1D_b)[1:] - arr1D_b[0]
    result = np.zeros((*images.shape[:2], 3), dtype=images.dtype)
    for index in zip(*np.nonzero(images[..., 0] > 0)):
        series = images[index]
        normalized = series[1:] / series[0]
        initial = _start(b, normalized)
        try:
            params, _ = curve_fit(funcBiExp, b, normalized,
                                  method="trf", p0=initial,
                                  bounds=((0., 0., 0.003), (1., 0.0029, 0.1)))
        except (RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError):
            params = initial
        result[index] = params
    return result
