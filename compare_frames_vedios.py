"""Are the pictures in Frames_Sentence_Level just frames of the videos in Videos_Sentence_Level?

  python compare_frames_videos.py --root "D:\\sign lang dataset\\archive\\ISL_CSLRT_Corpus\\ISL_CSLRT_Corpus"

For every frame folder (e.g. 'are you free today\\3') it compares a few pictures with the videos of the same
sentence and finds the closest video. If every frame folder has one clearly matching video, the frame folders
are the same recordings and add no new training data (and mixing them with the videos would leak test data).
Writes frame_video_map.csv (which folder matches which video).
"""
import argparse, csv, re
from pathlib import Path
import numpy as np
import cv2

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".mpg", ".mpeg", ".webm", ".m4v"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
POS = (0.1, 0.5, 0.9)


def nat(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]


def thumb(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return cv2.resize(g, (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def video_thumbs(path):
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out = []
    for p in POS:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(p * max(n - 1, 0)))
        ok, fr = cap.read()
        out.append(thumb(fr) if ok else None)
    cap.release()
    return n, out


def folder_thumbs(folder):
    files = sorted([f for f in folder.iterdir() if f.suffix.lower() in IMG_EXT], key=nat)
    out = []
    for p in POS:
        if not files:
            out.append(None); continue
        img = cv2.imread(str(files[int(p * (len(files) - 1))]))
        out.append(thumb(img) if img is not None else None)
    return len(files), out


def dist(a, b):
    ds = [np.abs(x - y).mean() for x, y in zip(a, b) if x is not None and y is not None]
    return float(np.mean(ds)) if ds else np.inf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    a = ap.parse_args()
    root = Path(a.root)
    vdir, fdir = root / "Videos_Sentence_Level", root / "Frames_Sentence_Level"
    vsent = {d.name.strip().lower(): d for d in vdir.iterdir() if d.is_dir()}
    rows, clear, total, nofit = [], 0, 0, 0
    d1s, d2s, ratios = [], [], []
    for fd in sorted([d for d in fdir.iterdir() if d.is_dir()], key=lambda p: p.name.lower()):
        vd = vsent.get(fd.name.strip().lower())
        if vd is None:
            print("no matching video folder for:", fd.name)
            continue
        vids = sorted([v for v in vd.iterdir() if v.suffix.lower() in VIDEO_EXT], key=nat)
        vinfo = [(v,) + video_thumbs(v) for v in vids]
        for sub in sorted([d for d in fd.iterdir() if d.is_dir()], key=nat):
            n_img, ft = folder_thumbs(sub)
            if n_img == 0 or not vinfo:
                continue
            ds = np.array([dist(ft, t) for _, _, t in vinfo])
            order = np.argsort(ds)
            d1 = ds[order[0]]
            d2 = ds[order[1]] if len(ds) > 1 else np.inf
            total += 1
            if not np.isfinite(d1):
                nofit += 1; continue
            d1s.append(d1)
            if np.isfinite(d2):
                d2s.append(d2)
            is_clear = d1 < 0.5 * d2
            clear += is_clear
            v, nfr, _ = vinfo[order[0]]
            if is_clear:
                ratios.append(nfr / n_img)
            rows.append([fd.name, sub.name, n_img, v.name, nfr, round(d1, 4), round(d2, 4), int(is_clear)])
    with open("frame_video_map.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sentence", "frame_folder", "n_images", "best_video", "video_frames", "dist_best", "dist_second", "clear_match"])
        w.writerows(rows)
    print(f"\n{total} frame folders compared")
    if d1s:
        print(f"median distance to the closest video: {np.median(d1s):.3f}   to the second closest: {np.median(d2s):.3f}" if d2s
              else f"median distance to the closest video: {np.median(d1s):.3f}")
    print(f"frame folders with ONE clearly matching video: {clear}/{total} ({100 * clear / max(total, 1):.0f}%)")
    if ratios:
        print(f"for those, video frames / images in folder: median {np.median(ratios):.1f} (so the folder holds about every {np.median(ratios):.0f}th frame)")
    print("saved frame_video_map.csv")


if __name__ == "__main__":
    main()