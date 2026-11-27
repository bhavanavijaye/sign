"""Convert the INCLUDE landmark tensors (IEEE DataPort 'Silent Voice ... 261 Indian Sign Language Words')
to this project's feature format, so crossval.py / train_bilstm.py / alt_algos.py work on them unchanged.

  python convert_include_npy.py --src D:\\include_npy --out features_inc

Input files: <label>__<id>.npy, shape (60, 225): columns 0-62 left hand, 63-125 right hand, 126-224 pose,
each landmark as x, y, z (zeros when not detected).
Output: features_inc\\00001.npy of shape (60, 75, 3) (pose, left hand, right hand), shoulder-normalised
exactly like features2, plus features_inc\\manifest.csv (feature_path, sentence = the word, source).
"""
import argparse, csv, os
from pathlib import Path
import numpy as np

from keypoints import normalize

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True, help="folder with the downloaded .npy files (searched recursively)")
ap.add_argument("--out", default="features_inc")
a = ap.parse_args()

files = sorted(Path(a.src).rglob("*.npy"))
os.makedirs(a.out, exist_ok=True)
rows, skipped, shoulder_ok, lo, hi = [], 0, [], np.inf, -np.inf
for f in files:
    x = np.load(f)
    if x.ndim != 2 or x.shape[1] != 225:
        skipped += 1
        continue
    T = len(x)
    left = x[:, 0:63].reshape(T, 21, 3)
    right = x[:, 63:126].reshape(T, 21, 3)
    pose = x[:, 126:225].reshape(T, 33, 3)
    raw = np.concatenate([pose, left, right], 1).astype(np.float32)
    nz = raw[raw != 0]
    if nz.size:
        lo, hi = min(lo, float(nz.min())), max(hi, float(nz.max()))
    shoulder_ok.append(float(((raw[:, 11] != 0).any(-1) & (raw[:, 12] != 0).any(-1)).mean()))
    feats = normalize(raw)
    label = f.stem.split("__")[0].replace("_", " ").strip().lower()
    out_path = Path(a.out) / f"{len(rows):05d}.npy"
    np.save(out_path, feats)
    rows.append((str(out_path), label, str(f)))

with open(Path(a.out) / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["feature_path", "sentence", "source"])
    w.writerows(rows)

labels = {r[1] for r in rows}
print(f"converted {len(rows)} files, {len(labels)} words, skipped {skipped} (wrong shape)")
if rows:
    per = [sum(1 for r in rows if r[1] == l) for l in labels]
    print(f"clips per word: min {min(per)}, median {int(np.median(per))}, max {max(per)}")
    print(f"coordinate range of detected landmarks: {lo:.2f} to {hi:.2f}  (about 0 to 1 means raw image coordinates, as expected)")
    print(f"frames with both shoulders detected: {100 * np.mean(shoulder_ok):.0f}%  (low values would make normalisation fail)")
print("next:  python crossval.py --features", a.out, "--out runs\\cv_include")