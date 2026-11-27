"""Quick estimate (no training): how would the 100-sentence cross-validation results look
if only the sentences in public_phrases.txt existed?

  python subset_estimate.py --phrases public_phrases.txt --preds runs\\cv_cls\\cv_predictions.csv

LOWER bound: videos of these sentences that were already predicted correctly.
UPPER bound: lower bound + videos whose wrong prediction was a sentence OUTSIDE the list
             (with only your phrases available, some of those could become correct).
A model retrained on just these phrases can land anywhere near or beyond this range; this is a guide, not a result.
"""
import argparse, csv, re


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()


ap = argparse.ArgumentParser()
ap.add_argument("--phrases", default="public_phrases.txt")
ap.add_argument("--preds", default="runs/cv_cls/cv_predictions.csv")
a = ap.parse_args()

keep = {norm(l) for l in open(a.phrases, encoding="utf-8") if l.strip()}
rows = [(norm(r["reference"]), norm(r["prediction"])) for r in csv.DictReader(open(a.preds, encoding="utf-8"))]
sub = [(r, p) for r, p in rows if r in keep]
if not sub:
    raise SystemExit("None of your phrases appear in the predictions file. Check spelling / paths.")
correct = sum(r == p for r, p in sub)
wrong_outside = sum(r != p and p not in keep for r, p in sub)
wrong_inside = len(sub) - correct - wrong_outside
n = len(sub)
print(f"{len({r for r, _ in sub})} sentences, {n} test videos (each video tested once in cross-validation)")
print(f"  predicted correctly              : {correct:3d}  ({100 * correct / n:.1f}%)   <- lower bound")
print(f"  wrong, predicted another phrase  : {wrong_inside:3d}  (stays wrong)")
print(f"  wrong, predicted a sentence outside your list: {wrong_outside:3d}  (might become correct)")
print(f"  upper bound                      : {100 * (correct + wrong_outside) / n:.1f}%")
print(f"  for comparison, all 100 sentences: {100 * sum(r == p for r, p in rows) / len(rows):.1f}%")