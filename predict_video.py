"""Run a trained model on a video FILE (no webcam) with exactly the same processing as training.

  python predict_video.py --ckpt runs\\cls_f2_s3\\best.pt --video "D:\\...\\bring water for me (1).MP4"

Prints the top 5 answers with confidence (classifier checkpoints) or the generated sentence.
Use this to check the model on a dataset video. Filming a phone/laptop screen with the webcam makes the
signer small and adds glare, which is a much harder test than the file itself.
"""
import argparse
from pathlib import Path
import numpy as np
import torch

from keypoints import frame_to_raw, normalize
from data import to_features, resample, fill_gaps, FILL_MAX_GAP, EMB_DIR, MAX_T


def main():
    import mediapipe as mp
    from extract_keypoints import iter_frames
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--max-frames", type=int, default=160)
    ap.add_argument("--complexity", type=int, default=2)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--no-static", action="store_true")
    ap.add_argument("--topk", type=int, default=5)
    a = ap.parse_args()
    if EMB_DIR:
        raise SystemExit("RGB-embedding models are not supported here. Run: Remove-Item Env:ISL_EMB_DIR")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location=dev)
    args = ck["args"]

    holistic = mp.solutions.holistic.Holistic(static_image_mode=not a.no_static, model_complexity=a.complexity,
                                              min_detection_confidence=a.conf, min_tracking_confidence=a.conf)
    res = [frame_to_raw(holistic, f) for f in iter_frames("video", Path(a.video), a.stride, a.max_frames)]
    if len(res) < 4:
        raise SystemExit("Could not read enough frames from the video.")
    hands = float(np.mean([h for _, h in res]))
    x = normalize(np.stack([r for r, _ in res]))
    if FILL_MAX_GAP:
        x = fill_gaps(x, FILL_MAX_GAP)
    if len(x) > MAX_T:
        x = resample(x, MAX_T)
    kp = torch.from_numpy(to_features(x))[None].to(dev)
    mask = torch.ones(1, kp.shape[1], dtype=torch.long, device=dev)
    print(f"{len(res)} frames used, hands detected in {hands * 100:.0f}% of them "
          f"(training videos averaged about 76%)")

    if args.get("mode") == "classify":
        from model_bilstm import build_classifier
        sents = ck["train_sents"]
        model = build_classifier(len(sents), args.get("arch", "bilstm"), args.get("hid", 256), args.get("layers", 2), args.get("dropout", 0.3)).to(dev)
        model.load_state_dict(ck["model"]); model.eval()
        with torch.no_grad():
            p = torch.softmax(model(kp, mask), -1)[0]
        top = torch.topk(p, min(a.topk, len(sents)))
        for rank, (v, i) in enumerate(zip(top.values.tolist(), top.indices.tolist()), 1):
            print(f"  {rank}. {sents[i]}   ({v * 100:.1f}%)")
    else:
        from infer_live import load_model
        text, _ = load_model(a.ckpt, dev)(kp, mask)
        print("translation:", text)


if __name__ == "__main__":
    main()