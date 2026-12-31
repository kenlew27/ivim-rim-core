"""Independent, CPU-only IVIM smoothing experiment. No study files or training."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

SEED = 817263
DRAWS = 32
B = np.array([12, 25, 45, 75, 120, 180, 270, 420, 600, 850, 1050], dtype=float)
WIDTHS = (1, 3)
GAPS = (6, 18, 30)  # rim minus core in units of 0.001 mm^2/s
SNRS = (30, 60)
FILTERS = ("whole", "separate")
METRICS = ("voxel", "absolute", "percent")
DT, DS = np.meshgrid(np.arange(6, 19)/10000, np.arange(4, 53)/1000, indexing="ij")
SLOW = np.exp(-DT.reshape(-1, 1)*B)
DIFF = np.exp(-DS.reshape(-1, 1)*B) - SLOW
DEN = np.sum(DIFF**2, axis=1)
CROSS = np.sum(SLOW*DIFF, axis=1)
BASE = np.sum(SLOW**2, axis=1)


def masks():
    y, x = np.mgrid[-15:16, -15:16]
    return {"disk": x*x+y*y <= 81, "ellipse": x*x+4*y*y <= 144,
            "lobed": (np.abs(x)-5)**2+y*y <= 49}


def phantom(mask, width, gap):
    rim = distance_transform_edt(mask)[mask] <= width
    if rim.all() or not rim.any():
        raise ValueError("Empty region")
    truth = .024 + np.where(rim, gap, -gap)/2000
    signal = .82*np.exp(-.0012*B) + .18*np.exp(-truth[:, None]*B)
    return rim, truth, signal


def fit(signal):
    """Minimize unweighted RSS over a grid, profiling out the linear fraction.

    S = slow + f * diff. For each pair, clip the analytic solution for f.
    Omit ||y||^2 from all scores because it is constant for each voxel.
    """
    y = np.asarray(signal, dtype=np.float64)
    if y.ndim != 2 or y.shape[1] != len(B) or not np.isfinite(y).all():
        raise ValueError("Expected finite voxel by b value array")
    result = np.empty(len(y))
    for start in range(0, len(y), 512):
        chunk = y[start:start+512]
        xy = chunk @ DIFF.T - CROSS
        fraction = np.clip(xy / DEN, .04, .40)
        loss = BASE - 2*(chunk @ SLOW.T) + fraction*(fraction*DEN - 2*xy)
        result[start:start+len(chunk)] = DS.ravel()[loss.argmin(axis=1)]
    return result


def smooth(maps, mask, rim, separate):
    """Normalized convolution across the mask or within each known region."""
    a = np.asarray(maps, dtype=float)
    stack = np.zeros((len(a), *mask.shape))
    stack[:, mask] = a
    result = np.zeros_like(stack)
    for select in ((rim, ~rim) if separate else (np.ones_like(rim, dtype=bool),)):
        region = np.zeros_like(mask)
        region[mask] = select
        weight = gaussian_filter(region.astype(float), 1., mode="constant", truncate=4.)
        numerator = gaussian_filter(stack*region, (0., 1., 1.), mode="constant", truncate=4.)
        result[:, region] = numerator[:, region] / weight[region]
    return result[:, mask]


def errors(maps, truth, rim):
    pred = maps[:, rim].mean(axis=1) - maps[:, ~rim].mean(axis=1)
    target = truth[rim].mean() - truth[~rim].mean()
    if target <= 0:
        raise ValueError("A positive reference is required")
    delta = np.abs(pred-target)
    return dict(voxel=np.sqrt(np.mean(((maps-truth)/truth)**2, axis=1)),
                absolute=1000*delta, percent=100*delta/target)


def experiment(draws=DRAWS):
    rows = []
    for index, (shape, mask) in enumerate(masks().items()):
        # Repeat j is paired across the two widths, three contrasts and both
        # noise scales for each geometry. No smoothing between repeats.
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED, index])))
        noise = rng.standard_normal((draws, 2, int(mask.sum()), len(B)))
        for width, gap, snr in product(WIDTHS, GAPS, SNRS):
            rim, truth, signal = phantom(mask, width, gap)
            mag = np.hypot(signal+noise[:, 0]/snr, noise[:, 1]/snr)
            raw = fit(mag.reshape(-1, len(B))).reshape(draws, -1)
            before = errors(raw, truth, rim)
            for kind in FILTERS:
                after = errors(smooth(raw, mask, rim, kind == "separate"), truth, rim)
                for j in range(draws):
                    row = dict(geometry=shape, width=width, gap=gap, snr=snr, draw=j+1,
                               smoothing=kind, rim=int(rim.sum()), core=int((~rim).sum()))
                    for key in METRICS:
                        row[key+"_before"] = float(before[key][j])
                        row[key+"_after"] = float(after[key][j])
                    row["both"] = int(row["voxel_after"] < row["voxel_before"] and
                                      row["absolute_after"] > row["absolute_before"])
                    rows.append(row)
    return rows


def summarize(rows):
    result = []
    for snr, gap, kind in product(SNRS, GAPS, FILTERS):
        group = [r for r in rows if (r["snr"], r["gap"], r["smoothing"]) == (snr, gap, kind)]
        line = dict(snr=snr, gap=gap, smoothing=kind, maps=len(group),
                    both=sum(r["both"] for r in group))
        for metric in METRICS:
            for suffix in ("_before", "_after"):
                key = metric+suffix
                line[key] = float(np.mean([r[key] for r in group]))
            line[metric+"_change"] = line[metric+"_after"]-line[metric+"_before"]
        result.append(line)
    return result


def save(path, rows):
    with path.open("x", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New or empty output directory")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error("Choose an empty output directory")
    rows = experiment()
    save(out/"synthetic_maps.csv", rows)
    save(out/"synthetic_summary.csv", summarize(rows))
    print(f"Generated {len(rows)//len(FILTERS)} fitted maps, each scored with both filters.")


if __name__ == "__main__":
    main()
