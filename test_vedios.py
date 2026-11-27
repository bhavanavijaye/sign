"""Run the trained Bi-LSTM classifier on held-out TEST videos (real files) and show right / wrong for each.

  python test_videos.py --ckpt runs\\cls_f2_s3\\best.pt --n 10

The split (seed, seen/unseen) is read from the checkpoint, so these videos were never used for training.
Same MediaPipe settings as the training features (complexity 2, conf 0.3, static).
"""
import argparse, csv, os
from pathlib import Path
import numpy as np
import torch

from keypoints import frame_to_raw, normalize
from data import make_splits, to_features, resample, fill_gaps, FILL_MAX_GAP, EMB_DIR, MAX_T


def main():
    import mediapipe as mp
    from extract_keypoints import iter_frames
    from model_bilstm import build_classifier
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--features", default="features2")
    ap.add_argument("--n", type=int, default=10, help="how many test videos to run (evenly spaced)")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--max-frames", type=int, default=160)
    ap.add_argument("--complexity", type=int, default=2)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--no-static", action="store_true")
    a = ap.parse_args()
    if EMB_DIR:
        raise SystemExit("RGB-embedding models are not supported here. Run: Remove-Item Env:ISL_EMB_DIR")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location=dev)
    args = ck["args"]
    if args.get("mode") != "classify":
        raise SystemExit("This script needs a classifier checkpoint (train_bilstm.py --mode classify).")
    if args.get("full"):
        print("WARNING: this is a FULL-data demo model, the 'test' videos were used for training.\n")
    sents = ck["train_sents"]
    model = build_classifier(len(sents), args.get("arch", "bilstm"), args.get("hid", 256), args.get("layers", 2), args.get("dropout", 0.3)).to(dev)
    model.load_state_dict(ck["model"]); model.eval()

    man = list(csv.DictReader(open(os.path.join(a.features, "manifest.csv"), encoding="utf-8")))
    source = {r["feature_path"]: r["source"] for r in man}
    rows = [(r["feature_path"], r["sentence"]) for r in man]
    _, _, test = make_splits(rows, args["split"], args["seed"], n_unseen=args.get("n_unseen", 10))
    step = max(1, len(test) // a.n)
    chosen = test[::step][:a.n]
    print(f"{len(test)} test videos for this checkpoint, running {len(chosen)}\n")

    right = 0
    for fp, truth in chosen:
        holistic = mp.solutions.holistic.Holistic(static_image_mode=not a.no_static, model_complexity=a.complexity,
                                                  min_detection_confidence=a.conf, min_tracking_confidence=a.conf)
        res = [frame_to_raw(holistic, f) for f in iter_frames("video", Path(source[fp]), a.stride, a.max_frames)]
        holistic.close()
        if len(res) < 4:
            print(f"could not read: {source[fp]}")
            continue
        x = normalize(np.stack([r for r, _ in res]))
        if FILL_MAX_GAP:
            x = fill_gaps(x, FILL_MAX_GAP)
        if len(x) > MAX_T:
            x = resample(x, MAX_T)
        kp = torch.from_numpy(to_features(x))[None].to(dev)
        mask = torch.ones(1, kp.shape[1], dtype=torch.long, device=dev)
        with torch.no_grad():
            p = torch.softmax(model(kp, mask), -1)[0]
        i = int(p.argmax())
        ok = sents[i].lower() == truth.lower()
        right += ok
        print(f"{'OK   ' if ok else 'WRONG'}  true: {truth:38s} predicted: {sents[i]} ({p[i] * 100:.0f}%)")
    print(f"\n{right}/{len(chosen)} correct on held-out videos")


if __name__ == "__main__":
    main()