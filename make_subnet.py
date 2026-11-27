"""Keep only the sentences listed in a text file (one sentence per line) and write a new manifest.

  python make_subset.py --features features2 --sentences public_phrases.txt --out features2_pub
  python crossval.py --features features2_pub --out runs\\cv_pub

Choose the sentences for the application (public services) BEFORE you look at accuracy.
Picking the sentences the model already gets right would make the result meaningless.
The keypoint .npy files are not copied; the new manifest points at the same files.
"""
import argparse, csv, os, re


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()


ap = argparse.ArgumentParser()
ap.add_argument("--features", default="features2")
ap.add_argument("--sentences", required=True)
ap.add_argument("--out", default="features2_pub")
a = ap.parse_args()

wanted = [norm(l) for l in open(a.sentences, encoding="utf-8") if l.strip()]
rows = list(csv.DictReader(open(os.path.join(a.features, "manifest.csv"), encoding="utf-8")))
keep = [r for r in rows if norm(r["sentence"]) in set(wanted)]
found = {norm(r["sentence"]) for r in keep}
missing = [w for w in wanted if w not in found]

os.makedirs(a.out, exist_ok=True)
with open(os.path.join(a.out, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["feature_path", "sentence", "source"])
    w.writeheader()
    w.writerows({k: r[k] for k in ["feature_path", "sentence", "source"]} for r in keep)

print(f"kept {len(keep)} videos for {len(found)} sentences -> {a.out}/manifest.csv")
if missing:
    print("NOT FOUND in dataset (check spelling):")
    for m in missing:
        print("  ", m)