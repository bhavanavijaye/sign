"""Was this video used for training, validation or testing in a given run?  Also lists held-out test videos.

  python which_split.py --features features2 --seed 3 --video "bring water for me (1).MP4"
  python which_split.py --features features2 --seed 3 --list-test 10

--seed must be the seed of the run (cls_f2_s3 -> --seed 3). Uses the same split code as train_bilstm.py.
Test videos were never seen during training, so they are the honest ones to show in a demo.
"""
import argparse, csv, os
from data import make_splits

ap = argparse.ArgumentParser()
ap.add_argument("--features", default="features2")
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--split", default="seen")
ap.add_argument("--video", default="")
ap.add_argument("--list-test", type=int, default=0)
a = ap.parse_args()

man = list(csv.DictReader(open(os.path.join(a.features, "manifest.csv"), encoding="utf-8")))
source = {r["feature_path"]: r["source"] for r in man}
rows = [(r["feature_path"], r["sentence"]) for r in man]
train, val, test = make_splits(rows, a.split, a.seed)
print(f"seed {a.seed}: train {len(train)} | val {len(val)} | test {len(test)}")

if a.video:
    name = a.video.lower()
    found = False
    for label, part in (("TRAIN", train), ("VAL", val), ("TEST", test)):
        for fp, sent in part:
            if os.path.basename(source[fp]).lower() == os.path.basename(name) or name in source[fp].lower():
                print(f"{label}: {source[fp]}  (sentence: {sent})")
                found = True
    if not found:
        print("video not found in the manifest (check the file name)")

if a.list_test:
    print(f"\n{a.list_test} held-out TEST videos for this seed:")
    for fp, sent in test[:a.list_test]:
        print(f"  [{sent}]  {source[fp]}")