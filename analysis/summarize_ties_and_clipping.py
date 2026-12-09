"""Summaries of the description of ties and clipping (results/ties_and_clipping.json).

    python analysis/summarize_ties_and_clipping.py

Prints the statement of the paper that rests on this file (Appendix A: ranges of the lag difference) and descriptive
quantities that are not reported in the paper (ties among arrival levels, rank correlations with the effects).
Macro-F1 and shares are in percent.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
R = json.loads((REPO / "results" / "ties_and_clipping.json").read_text())
META = json.loads((REPO / "analysis" / "realdata_studies_metadata.json").read_text())


def means(path):
    acc = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            acc[(r["dataset"], r["representation"])].append(100 * float(r["macro_f1"]))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def eff(s, d, a, b):
    return s[(d, a)] - s[(d, b)]


def rho(x, y):
    return float(spearmanr(x, y)[0])


cnn = means(REPO / "results" / "benchmark_scores.csv")
names = META["benchmark"]["order"]
lines = []

lines.append("## Statement of the paper\n")
sign = {n: R["benchmark"][n]["sign"] for n in names}
checked = sum(len([k for k in sign[n] if k != "series_with_both_signs"]) for n in sign)
bad = [(n, k) for n in sign for k, v in sign[n].items() if k != "series_with_both_signs" and v is False]
lines.append("- Ranges of the lag difference (whole training set and three fitting subsets of each of the %d datasets): %d checked, %d do not contain zero." % (len(names), checked, len(bad)))

lines.append("\n## Ties among the clipped arrival levels (all series, constants from the whole training set)\n")
lines.append("| Dataset | T | Short: L, mean ratio, any tie, ratio < 1/2 | Long: L, mean ratio, any tie, ratio < 1/2 | Test levels clipped |")
lines.append("|---|---:|---|---|---:|")
for n in names:
    t = R["benchmark"][n]["ties"]
    f = lambda s: "%d, %.2f, %.0f%%, %.0f%%" % (t[s]["window_length"], t[s]["mean_distinct_ratio"], 100 * t[s]["share_any_tie"], 100 * t[s]["share_ratio_below_half"])
    lines.append("| %s | %d | %s | %s | %.2f%% |" % (n, R["benchmark"][n]["T"], f("0.1"), f("0.3"), 100 * t["test_levels_clipped"]))

lines.append("\n## Spearman correlations (descriptive)\n")
heavy = [R["benchmark"][n]["ties"]["0.3"]["share_ratio_below_half"] for n in names]
c = {"heavy ties (long scale) vs LCDI - MQI": rho(heavy, [eff(cnn, n, "LCDI", "MQI") for n in names]), "heavy ties (long scale) vs LCDI - UDI": rho(heavy, [eff(cnn, n, "LCDI", "UDI") for n in names])}
lines.append("- Share of long windows with a ratio below 1/2 against the effects, %d benchmark datasets: " % len(names) + "; ".join("%s %+.2f" % kv for kv in c.items()))
print("\n".join(lines))
