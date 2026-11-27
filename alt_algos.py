"""Other algorithm families on the same keypoints and the SAME 7-fold protocol as crossval.py.
Use it to show your guide what happens when the algorithm is changed.

  pip install scikit-learn numba
  python alt_algos.py --features features2

Methods (each fold scales and fits on its training videos only):
  dtw1nn : 1-nearest-neighbour with Dynamic Time Warping distance (compares whole signs frame by frame)
  svm    : RBF support vector machine on each video resampled to 16 frames
  logreg : logistic regression on the same resampled features
Compare with crossval.py (Bi-LSTM classifier, 51.7%).
"""
import os
os.environ["ISL_COMPACT"] = "1"  # 280 selected features per frame (must be set before importing data)
import argparse, csv, random
from collections import defaultdict
from statistics import mean, pstdev
import numpy as np

from data import read_manifest, to_features, resample


def make_folds(rows, k, seed):
    """Same fold assignment as crossval.py."""
    rng = random.Random(seed)
    by = defaultdict(list)
    for r in rows:
        by[r[1]].append(r)
    fold_of, skipped = {}, []
    for s, items in sorted(by.items()):
        if len(items) < 2:
            skipped.append(s)
            continue
        items = items[:]
        rng.shuffle(items)
        off = rng.randrange(k)
        for j, r in enumerate(items):
            fold_of[r[0]] = (j + off) % k
    return fold_of, skipped


def make_dtw():
    from numba import njit

    @njit
    def accumulate(C):
        n, m = C.shape
        D = np.full((n + 1, m + 1), np.inf)
        D[0, 0] = 0.0
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                D[i, j] = C[i - 1, j - 1] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
        return D[n, m] / (n + m)

    def dtw(a, b):
        d = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None, :] - 2 * a @ b.T
        return accumulate(np.sqrt(np.maximum(d, 0)))
    return dtw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features2")
    ap.add_argument("--folds", type=int, default=7)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--length", type=int, default=16, help="frames per video for svm / logreg")
    ap.add_argument("--methods", default="dtw1nn,svm,logreg")
    a = ap.parse_args()
    from sklearn.svm import SVC
    from sklearn.linear_model import LogisticRegression
    methods = a.methods.split(",")
    dtw = make_dtw() if "dtw1nn" in methods else None

    rows = read_manifest(os.path.join(a.features, "manifest.csv"))
    fold_of, skipped = make_folds(rows, a.folds, a.seed)
    if skipped:
        print("skipped (fewer than 2 videos):", skipped)
    ids = [i for i, r in enumerate(rows) if r[0] in fold_of]
    X = {i: to_features(np.load(rows[i][0])) for i in ids}
    y = {i: rows[i][1].strip().lower() for i in ids}
    print(f"{len(ids)} videos, {len(set(y.values()))} sentences, {X[ids[0]].shape[1]} features per frame\n")

    acc = {m: [] for m in methods}
    hit = {m: 0 for m in methods}
    total = 0
    for k in range(a.folds):
        te = [i for i in ids if fold_of[rows[i][0]] == k]
        tr = [i for i in ids if fold_of[rows[i][0]] != k]
        frames = np.concatenate([X[i] for i in tr])
        mu, sd = frames.mean(0), frames.std(0) + 1e-6
        Z = {i: ((X[i] - mu) / sd).astype(np.float64) for i in tr + te}
        ytr = [y[i] for i in tr]
        yte = [y[i] for i in te]
        preds = {}
        if "dtw1nn" in methods:
            preds["dtw1nn"] = [ytr[int(np.argmin([dtw(Z[t], Z[i]) for i in tr]))] for t in te]
        if "svm" in methods or "logreg" in methods:
            F = {i: resample(Z[i], a.length).reshape(-1) for i in tr + te}
            Ftr, Fte = np.stack([F[i] for i in tr]), np.stack([F[i] for i in te])
            if "svm" in methods:
                preds["svm"] = SVC(kernel="rbf", C=10, gamma="scale").fit(Ftr, ytr).predict(Fte).tolist()
            if "logreg" in methods:
                preds["logreg"] = LogisticRegression(C=0.1, max_iter=3000).fit(Ftr, ytr).predict(Fte).tolist()
        line = f"fold {k + 1}/{a.folds} ({len(te)} test videos):"
        for m in methods:
            c = sum(p == t for p, t in zip(preds[m], yte))
            acc[m].append(c / len(te)); hit[m] += c
            line += f"  {m} {100 * c / len(te):.1f}%"
        total += len(te)
        print(line, flush=True)

    print("\n=== 7-fold cross-validation, same folds as crossval.py ===")
    with open("alt_algos_results.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["method", "pooled_exact_acc", "fold_mean", "fold_std"])
        for m in methods:
            p = 100 * hit[m] / total
            print(f"{m:8s} pooled {p:5.1f}%   folds {100 * mean(acc[m]):.1f} +/- {100 * pstdev(acc[m]):.1f}")
            w.writerow([m, round(p, 1), round(100 * mean(acc[m]), 1), round(100 * pstdev(acc[m]), 1)])
    print("Bi-LSTM classifier (crossval.py): 51.7%")


if __name__ == "__main__":
    main()