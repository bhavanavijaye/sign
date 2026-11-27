"""Combine several feature folders (each with its own manifest.csv) into one manifest.

  python merge_manifests.py --inputs features_inc features_inc2 --out features_inc_all

The .npy files are not copied: the new manifest points at the original files, so run everything from the
same folder as before (D:\\train_model). Then use:  python crossval.py --features features_inc_all ...
"""
import argparse, csv, os, re
from collections import Counter

ap = argparse.ArgumentParser()
ap.add_argument("--inputs", nargs="+", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

rows = []
for d in a.inputs:
    path = os.path.join(d, "manifest.csv")
    if not os.path.exists(path):
        raise SystemExit(f"No manifest.csv in {d}")
    with open(path, newline="", encoding="utf-8") as f:
        part = list(csv.DictReader(f))
    print(f"{d}: {len(part)} videos, {len({r['sentence'] for r in part})} words")
    for r in part:  # same cleaning everywhere, e.g. "12. Loud" -> "loud"
        r["sentence"] = re.sub(r"\s+", " ", re.sub(r"^\d+\.\s*", "", r["sentence"]).strip().lower())
    rows += part

os.makedirs(a.out, exist_ok=True)
with open(os.path.join(a.out, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["feature_path", "sentence", "source"])
    w.writeheader()
    w.writerows({k: r[k] for k in ["feature_path", "sentence", "source"]} for r in rows)

c = Counter(r["sentence"] for r in rows)
print(f"\nmerged: {len(rows)} videos, {len(c)} words, clips per word min/median/max "
      f"{min(c.values())}/{sorted(c.values())[len(c) // 2]}/{max(c.values())}")
few = [w for w, n in c.items() if n < 4]
if few:
    print("words with fewer than 4 clips (weak):", few)
print("saved", os.path.join(a.out, "manifest.csv"))