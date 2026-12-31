"""Cross-check the PLOS ONE report using Manuscript.docx and S1_Appendix.pdf.

Run: python verify_report.py PATH_TO_For_submission
Uses Python 3.12 and pypdf 6.21.4. Offline and read only. No study values are
bundled. A PASS describes agreement of printed summaries within rounding.
It cannot validate model outputs or replace an analysis of individual slices.
"""
from argparse import ArgumentParser
import csv
from math import log, sqrt
from pathlib import Path
import re
from statistics import NormalDist
from xml.etree import ElementTree
from zipfile import ZipFile

from pypdf import PdfReader


def require(condition, location):
    if not condition:
        raise ValueError(location)


def normalize(text):
    return " ".join(text.replace("−", "-").split())


def read_article(path):
    with ZipFile(path) as z:
        tree = ElementTree.fromstring(z.read("word/document.xml"))
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}

    def text(node):
        return normalize("".join(t.text or "" for t in node.findall(".//w:t", ns)))

    tables = tree.findall(".//w:tbl", ns)
    require(len(tables) == 2, "Expected two manuscript tables")
    rows = [[text(c) for c in tr.findall("w:tc", ns)]
            for tr in tables[1].findall("w:tr", ns)][2:]
    paras = [text(p) for p in tree.findall("w:body/w:p", ns)]
    return " ".join(paras), paras[paras.index("Abstract")+1], rows


def pages(path):
    pdf = PdfReader(path)
    result = {}
    for i in (7, 25, 27, 28, 29, 30, 31, 38):
        blocks = pdf.pages[i-1].extract_text(extraction_mode="layout").splitlines()
        lines = [normalize(line) for line in blocks if line.strip()]
        require(lines and lines[0].lower() == f"s{i}", f"Unexpected S1 page {i}")
        result[i] = lines
    return result


def summaries(k, n):
    # Wilson's score interval assumes independent slices. The second bound
    # allows clusters of up to three slices, independent across volumes.
    require(0 <= k <= n and n > 0, "Invalid count")
    p = k/n
    z = NormalDist().inv_cdf(0.975)
    center = (p + z*z/(2*n))/(1 + z*z/n)
    radius = z*sqrt(p*(1-p)/n + z*z/(4*n*n))/(1 + z*z/n)
    margin = sqrt(3*log(2/0.05)/(2*n))
    return [round(100*x, 1) for x in
            (p, center-radius, center+radius, max(0, p-margin), min(1, p+margin))]


def check_recurrence(counts, histogram, n):
    require(len(counts) == 5 and len(histogram) == 6, "I.K draw dimensions")
    require(all(0 <= x <= n for x in counts+histogram), "I.K invalid count")
    require(sum(histogram) == n, "I.K histogram denominator")
    require(sum(counts) == sum(i*m for i, m in enumerate(histogram)), "I.K event total")
    # Binary row/column sums must admit a common slice by draw matrix.
    for t in range(1, len(counts)+1):
        require(sum(sorted(counts, reverse=True)[:t]) <=
                sum(min(i, t)*m for i, m in enumerate(histogram)), "I.K infeasible margins")


def check_noise(p, abstract):
    recurrent = []
    for model in ("CNN", "MLP"):
        intervals = [line for line in p[27] if line.startswith(model+" ") and "RMSE " in line]
        require(len(intervals) == 2, f"I.I {model} missing row")
        for line in intervals:
            parts = line.replace(",", "").split()
            k, n = map(int, parts[-6].split("/"))
            require(summaries(k, n) == list(map(float, parts[-5:])), f"I.I {model} limits")
            if "Relative RMSE" in line:
                primary, size = k, n
        require(sum("Relative RMSE" in x for x in intervals) == 1, "I.I relative row")
        first = [x for x in p[25] if x.startswith(model+" D* ") and "±" in x]
        require(len(first) == 1, "I.E D* row")
        fields = first[0].translate(str.maketrans("", "", "(),")).split()
        low, high, both = map(int, fields[8:11])
        require(max(0, low+high-size) <= both <= min(low, high) <= size, "I.E joint count")
        require(both == primary and list(map(float, fields[11:])) == summaries(both, size)[:3],
                "I.E and I.I disagreement")
        entries = [x.split() for x in p[28] if x.startswith(model+" ") and "(" in x]
        bins = [x for x in p[28] if re.fullmatch(model + r"( \d+){6}", x)]
        require(len(entries) == 5 and len(bins) == 1, "I.K rows")
        counts = []
        for j, row in enumerate(entries):
            _, draw, offset, dv, dc, count, pct = row
            require((int(draw), int(offset)) == (j+1, 100*j), "I.K draw order")
            require(float(dv) < 0 < float(dc), "I.K mean directions")
            require(float(pct.strip("()")) == round(100*int(count)/size, 1), "I.K percentage")
            counts.append(int(count))
        require(counts[0] == primary, "I.K first draw vs I.I")
        require(abs(float(fields[5])-float(fields[2])-float(entries[0][3])) <= .001501,
                "I.K voxel change vs I.E")
        histogram = list(map(int, bins[0].split()[1:]))
        check_recurrence(counts, histogram, size)
        recurrent.append(histogram[-1])
        label = f"{primary} of {size} slices" if model == "CNN" else str(primary)
        require(f"{label} ({100*primary/size:.1f}%)" in abstract, "Abstract first draw")
    require(f"{recurrent[0]} and {recurrent[1]} slices" in abstract, "Abstract all draws")
    print("PASS  Abstract and S1 Table I. Intervals, draw counts and recurrence agree.")


def check_gamma(p, article):
    for model in ("CNN", "MLP"):
        rows = [x.split() for x in p[7] if x.startswith(model+"-PIA ")]
        require(len(rows) == 9, f"Table B {model} rows")
        repeat, control, earlier = rows[:3], rows[3:6], rows[6:]
        for sweep in (earlier, repeat):
            require([int(x[1]) for x in sweep] == [2, 5, 10], "Table B gamma order")
        require(control[1][-7:] == repeat[1][-7:], "Table B repeated fit")
        original, matched, restored = [float(x[-3]) for x in control]
        require(0 < abs(restored-original) < abs(matched-original), "Table B initialization")
        best = [min(rows, key=lambda x: float(x[-3]))[1] for rows in (earlier, repeat)]
        require(f"γ = {best[0]} to {best[1]} for the {model}" in article, "Gamma description")
    print("PASS  S1 Table B. Test score rankings and initialization comparisons agree.")


def check_patterns(p, table):
    rows = {}
    for line in p[29]+p[30]:
        parts = line.split()
        if len(parts) < 11 or not parts[-10].isdigit() or not parts[-1].isdigit():
            continue
        name = " ".join(parts[:-10])
        require(name not in rows, "Table J duplicate row")
        rows[name] = list(map(float, parts[-10:]))
    require(len(rows) == 16 and rows.pop("Sharp edge") == rows["Full strength"],
            "Table J.A and J.C reference row")
    names = {"75% strength": "75%", "50% strength": "50%", "25% strength": "25%",
             "Rim of 1 pixel": "1 pixel", "Rim of 2 pixels": "2 pixels",
             "Gradual, 0.5 pixel": "Graded, 0.5", "Gradual, 1 pixel": "Graded, 1"}
    require(len(table) == 9 and len({r[0] for r in table}) == 9, "Table 2 rows")
    for label, *numbers in table:
        r = rows[names.get(label, label)]
        require(list(map(float, numbers)) == [r[i] for i in (0, 1, 3, 5, 7, 9)],
                "Table 2 vs S1 Table J: "+label)
    seen = set()
    for line in p[31]:
        if line.count(" / ") != 4:
            continue
        parts = re.sub(r"^[A-D]\. ", "", line).replace(" / ", " ").split()
        label = " ".join(parts[:-13])
        before = list(map(float, parts[-13:]))
        r = rows[label]
        n, median = r[:2]
        require(before[0] <= median <= before[1] and 0 <= before[10] <= n,
                f"Table J.E {label} ranges")
        for i in (0, 1):
            j = 2 + 4*i
            # Three separately rounded values (before, after and difference).
            for offset, digits in ((0, 3), (1, 2)):
                b = j + 2*offset
                allowed = 1.5*10**(-digits) + 1e-10
                require(abs(before[b+1]-before[b]-r[j+offset]) <= allowed,
                        f"Table J.E {label} mean difference")
            subset, total, joint = before[11+i], before[10], r[j+3]
            require(0 <= subset <= min(total, joint) and 0 <= joint-subset <= n-total,
                    f"Table J.E {label} subset")
        seen.add(label)
    require(seen == set(rows), "Table J.E incomplete")
    print("PASS  All 54 numeric entries of Table 2 agree with S1 Table J.")
    print("PASS  All 60 mean changes in voxel and physical contrast errors are consistent")
    print("      with rounded before and after means across the 15 settings in Table J.E.")


def check_independent(p, summary):
    pattern = r"(?:30|60) (?:6|18|30) (?:Whole|Separate) (?:[+-]\d+\.\d+ ){3}\d+"
    rows = [line for line in p[38] if re.fullmatch(pattern, line)]
    with summary.open(encoding="utf8", newline="") as f:
        values = list(csv.DictReader(f))
    require(len(rows) == len(values) == 12, "Table N format or row count")
    for row, v in zip(rows, values, strict=True):
        wanted = [v["snr"], v["gap"], v["smoothing"].title()]
        for metric, digits in (("voxel", 3), ("absolute", 3), ("percent", 2)):
            wanted.append(format(float(v[metric+"_change"]), f"+.{digits}f"))
        wanted.append(v["both"])
        require(row.split() == wanted, "Table N vs CPU summary: "+row)
    print("PASS  S1 Table N matches the independent CPU summary.")


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("submission", type=Path)
    cli.add_argument("--summary", type=Path, help="Regenerated synthetic_summary.csv")
    args = cli.parse_args()
    folder = args.submission
    article, abstract, table = read_article(folder/"Manuscript.docx")
    p = pages(folder/"S1_Appendix.pdf")
    check_noise(p, abstract)
    check_gamma(p, article)
    check_patterns(p, table)
    if args.summary:
        check_independent(p, args.summary)
    print("These checks concern reported summaries only. No inference or training was run.")


if __name__ == "__main__":
    main()
