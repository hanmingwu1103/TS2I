"""Ties and clipping in the datasets of the two studies on real data (descriptive; no network is trained).

  ties         The number of distinct clipped arrival levels in the windows of each scale, relative to the window
               length, and the share of test arrival levels changed by clipping.  Not reported in the paper.
  sign         Whether the range of the lag difference contains zero, for the whole training set and for the three
               fitting subsets of each dataset.  If it does, clipping cannot change the sign of an increment
               (Appendix A of the paper).

    python analysis/ties_and_clipping.py --data <folder of the datasets> [--meta analysis/realdata_studies_metadata.json]
           [--work <folder for one file per dataset>] [--out results/ties_and_clipping.json]

``--meta`` lists the datasets and, relative to ``--data``, their files (see analysis/realdata_logistic_regression.py).
The datasets are not distributed with this repository.  Saved output: results/ties_and_clipping.json;
analysis/summarize_ties_and_clipping.py prints its summaries.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from ts2i.representations import FRACTIONS, TimeSeriesImageEncoder, projections, window_layout  # noqa: E402

SEEDS = (101, 202, 303)
DATA, META = None, None


def load(study, name):
    z = np.load(DATA / META[study]["datasets"][name]["cached_path"], allow_pickle=True)
    return (np.asarray(z["X_train"], dtype=np.float64), np.asarray(z["y_train"]).astype(str),
            np.asarray(z["X_test"], dtype=np.float64), np.asarray(z["y_test"]).astype(str))


def ties(X_train, X_test):
    enc = TimeSeriesImageEncoder("MQI").fit(X_train)
    low, high = enc.ranges_[0]
    out = {}
    X = np.concatenate([X_train, X_test])
    P = projections((X - enc.mean_) / enc.scale_)[:, 0]
    a = np.clip(P, low, high)
    Pt = P[len(X_train):]
    out["test_levels_clipped"] = float(np.mean((Pt < low) | (Pt > high))) if len(Pt) else 0.0
    N = a.shape[1]
    for f in FRACTIONS:
        starts, L = window_layout(N, f)
        idx = starts[:, None] + np.arange(L)[None, :]
        ratio_sum, any_tie, heavy, count = 0.0, 0, 0, 0
        step = max(1, int(2e7 // (32 * L)))
        for i in range(0, len(a), step):
            A = np.sort(a[i:i + step][:, idx], axis=-1)
            distinct = 1 + (np.diff(A, axis=-1) != 0).sum(axis=-1)
            r = distinct / L
            ratio_sum += float(r.sum()); any_tie += int((distinct < L).sum()); heavy += int((r < 0.5).sum()); count += r.size
        out[str(f)] = {"window_length": int(L), "mean_distinct_ratio": ratio_sum / count, "share_any_tie": any_tie / count, "share_ratio_below_half": heavy / count}
    return out


def sign_change(X_train, y_train):
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    d = np.diff(X_train, axis=1); lo, hi = d.min(axis=1), d.max(axis=1)
    y = LabelEncoder().fit_transform(y_train)
    res = {"whole_training_set": bool(lo.min() <= 0.0 <= hi.max())}
    for seed in SEEDS:
        fit_ix, _ = train_test_split(np.arange(len(y)), test_size=0.25, random_state=seed, stratify=y)
        res[f"fitting_subset_seed_{seed}"] = bool(lo[fit_ix].min() <= 0.0 <= hi[fit_ix].max())
    res["series_with_both_signs"] = float(np.mean((lo < 0) & (hi > 0)))
    return res


def main():
    global DATA, META
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--meta", default=str(REPO / "analysis" / "realdata_studies_metadata.json"))
    ap.add_argument("--work", default="ties_and_clipping_work", help="folder for one file per dataset; finished datasets are kept")
    ap.add_argument("--out", default=str(REPO / "results" / "ties_and_clipping.json"))
    ap.add_argument("--datasets", default="", help="comma-separated names (for a trial); the output file is then not written")
    args = ap.parse_args()
    DATA, META = Path(args.data), json.loads(Path(args.meta).read_text())
    work = Path(args.work); work.mkdir(parents=True, exist_ok=True)
    only = set(filter(None, args.datasets.split(",")))
    res = {"benchmark": {}}
    for study, names in (("benchmark", META["benchmark"]["order"]),):
        for name in names:
            if only and name not in only:
                continue
            f = work / f"{study}__{name}.json"
            if f.exists():
                res[study][name] = json.loads(f.read_text()); continue
            Xtr, ytr, Xte, yte = load(study, name)
            r = {"n_train": len(Xtr), "n_test": len(Xte), "T": int(Xtr.shape[1]), "ties": ties(Xtr, Xte), "sign": sign_change(Xtr, ytr)}
            f.write_text(json.dumps(r, indent=1)); res[study][name] = r
            print(study, name, "done", flush=True)
    if not only:
        Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
