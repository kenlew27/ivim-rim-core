"""Run CPU controls and compare the complete synthetic experiment to Table N."""
import argparse
import csv
from pathlib import Path
from math import isclose
from tempfile import TemporaryDirectory
import subprocess
import sys

HERE = Path(__file__).resolve().parent

# Only the analytical experiment. One entry per SNR, difference, and filter.
# Fields: strict count, mean change in voxel rRMSE, absolute error and pp.
REFERENCE = [
    (173, -.339, 1.595, 26.58), (90, -.328, -.003, -.06),
    (192, -.315, 6.495, 36.08), (90, -.393, .002, .01),
    (192, -.349, 10.313, 34.38), (84, -.613, -.009, -.03),
    (181, -.175, 1.828, 30.46), (97, -.179, .001, .02),
    (192, -.076, 6.698, 37.21), (98, -.196, .004, .02),
    (32, .100, 11.919, 39.73), (99, -.281, -.005, -.02),
]


def require(value, label):
    if not value:
        raise ValueError(label)


def run(*args):
    subprocess.run([sys.executable, "-B", *args], cwd=HERE, check=True)


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def validate(folder):
    maps = read(folder/"synthetic_maps.csv")
    totals = read(folder/"synthetic_summary.csv")
    require(len(maps) == 2304 and len(totals) == 12, "Incomplete independent output")
    keys = [(x, g, k) for x in ("30", "60") for g in ("6", "18", "30")
            for k in ("whole", "separate")]
    ordered = [(r["snr"], r["gap"], r["smoothing"]) for r in totals]
    require(ordered == keys, "Summary settings")
    expected = {(m, w, j) for m in ("disk", "ellipse", "lobed") for w in (1, 3)
                for j in range(1, 33)}
    for r, ref, key in zip(totals, REFERENCE, keys, strict=True):
        group = [p for p in maps if (p["snr"], p["gap"], p["smoothing"]) == key]
        ids = {(p["geometry"], int(p["width"]), int(p["draw"])) for p in group}
        require(ids == expected and len(group) == int(r["maps"]) == 192, "Invalid group")
        events = 0
        for p in group:
            for col in ("before", "after"):
                require(isclose(float(p["percent_"+col])*int(p["gap"]),
                                100*float(p["absolute_"+col]), abs_tol=1e-9), "Units")
            event = (float(p["voxel_after"]) < float(p["voxel_before"]) and
                     float(p["absolute_after"]) > float(p["absolute_before"]))
            require(int(p["both"]) == event, "Row classification")
            events += event
        require(events == int(r["both"]) == ref[0], "Event count for "+str(key))
        for i, metric in enumerate(("voxel", "absolute", "percent"), 1):
            for when in ("before", "after"):
                col = metric+"_"+when
                mean = sum(float(p[col]) for p in group)/len(group)
                require(isclose(mean, float(r[col]), abs_tol=1e-10), "Summary mean")
            change = float(r[metric+"_after"])-float(r[metric+"_before"])
            require(isclose(change, float(r[metric+"_change"]), abs_tol=1e-10), "Mean change")
            require(round(change, 2 if i == 3 else 3) == ref[i], "Table N "+str(key))
    print("PASS  All 2,304 synthetic comparisons and 12 Table N rows.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, help="Write synthetic CSVs in a new or empty directory")
    cli.add_argument("--paper", type=Path, help="Local directory containing the manuscript and S1")
    cli.add_argument("--full", action="store_true", help="Also test public neural interfaces with generated inputs")
    args = cli.parse_args()
    with TemporaryDirectory() as tmp:
        out = args.out.resolve() if args.out else Path(tmp)
        run("-m", "unittest", "discover", "-s", "tests", "-p",
            "test_*.py" if args.full else "test_synthetic.py", "-v")
        run("synthetic.py", "--out", str(out))
        validate(out)
        bundled = HERE/"independent"
        if bundled.is_dir():
            validate(bundled)
            for name in ("synthetic_maps.csv", "synthetic_summary.csv"):
                left, right = read(out/name), read(bundled/name)
                for a, b in zip(left, right, strict=True):
                    require(a.keys() == b.keys(), "CSV columns")
                    for k, value in a.items():
                        if k in ("geometry", "smoothing"):
                            require(value == b[k], "CSV label")
                        else:
                            require(isclose(float(value), float(b[k]), rel_tol=1e-9, abs_tol=1e-10),
                                    "Regenerated result differs from the independent reference: "+k)
            print("PASS  Both supplied independent CSVs match the new CPU run within tolerance.")
        if args.paper:
            run("verify_report.py", str(args.paper.resolve()), "--summary",
                str(out/"synthetic_summary.csv"))


if __name__ == "__main__":
    main()
