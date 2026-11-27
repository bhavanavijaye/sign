"""Live webcam demo: ISL -> English text (+ optional speech).

  python infer_live.py --ckpt runs\\cls_f2_s3\\best.pt            # Bi-LSTM classifier (best accuracy)
  python infer_live.py --ckpt runs\\seq_f2_s3\\best.pt --speak     # Bi-LSTM + Transformer, with voice
  python infer_live.py --ckpt runs\\t5_f2_s3\\best.pt               # T5

Works with checkpoints from train.py (T5) and train_bilstm.py (classifier / seq2seq).
Use the same feature settings as training (ISL_COMPACT / ISL_EMB_DIR must be the same as when you trained).
How it works: frames are collected while hands are visible; when the hands drop out of view for about
--pause seconds the clip is translated and the English text is shown. Press q to quit.
Voice needs:  pip install pyttsx3
"""
import argparse, collections, threading
import numpy as np
import torch

from keypoints import normalize
from data import to_features, resample, fill_gaps, FILL_MAX_GAP, EMB_DIR, MAX_T


class ClipSegmenter:
    """Cuts the stream of frames into signing clips using 'hands visible / not visible'."""

    def __init__(self, eff_fps, pause=0.7, max_seconds=8.0, min_frames=8):
        self.eff_fps, self.pause, self.max_seconds, self.min_frames = eff_fps, pause, max_seconds, min_frames
        self.raws, self.no_hand = [], 0

    @property
    def active(self):
        return bool(self.raws)

    def push(self, raw, hands):
        if hands:
            self.raws.append(raw); self.no_hand = 0
        elif self.raws:
            self.raws.append(raw); self.no_hand += 1
        else:
            return None
        ended = self.no_hand / self.eff_fps >= self.pause
        too_long = len(self.raws) / self.eff_fps >= self.max_seconds
        if not (ended or too_long):
            return None
        sign_len = len(self.raws) - self.no_hand
        clip = self.raws[:sign_len] if ended else self.raws
        self.raws, self.no_hand = [], 0
        return clip if sign_len >= self.min_frames else None


def speak(text):
    def run():
        try:
            import pyttsx3
            e = pyttsx3.init(); e.say(text); e.runAndWait()
        except Exception as ex:
            print("voice error:", ex)
    threading.Thread(target=run, daemon=True).start()


def load_model(path, dev):
    ck = torch.load(path, map_location=dev)
    args = ck["args"]
    if "mode" not in args:  # T5 checkpoint from train.py
        from transformers import AutoTokenizer
        from model import SLT
        tok = AutoTokenizer.from_pretrained(args["model"])
        model = SLT(args["model"]).to(dev)
        model.load_state_dict(ck["model"]); model.eval()

        def predict(kp, mask):
            return model.translate(kp, mask, tok, num_beams=4)[0], None
        return predict
    from model_bilstm import build_classifier, BiLSTMTransformer
    hid, layers, drop = args.get("hid", 256), args.get("layers", 2), args.get("dropout", 0.3)
    if args["mode"] == "classify":
        sents = ck["train_sents"]
        model = build_classifier(len(sents), args.get("arch", "bilstm"), hid, layers, drop).to(dev)
        model.load_state_dict(ck["model"]); model.eval()

        def predict(kp, mask):
            with torch.no_grad():
                p = torch.softmax(model(kp, mask), -1)[0]
            i = int(p.argmax())
            return sents[i], float(p[i])
        return predict
    itos = ck["itos"]
    model = BiLSTMTransformer(len(itos), hid=hid, d_model=hid).to(dev)
    model.load_state_dict(ck["model"]); model.eval()

    def predict(kp, mask):
        ids = model.greedy(kp, mask)[0].tolist()
        words = []
        for t in ids:
            if t == 2:
                break
            if t > 3:
                words.append(itos[t])
        return " ".join(words), None
    return predict


def main():
    import cv2
    import mediapipe as mp
    from keypoints import frame_to_raw
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--pause", type=float, default=0.7, help="seconds without hands = end of sentence")
    ap.add_argument("--max-seconds", type=float, default=8.0)
    ap.add_argument("--stride", type=int, default=2, help="must match extraction stride")
    ap.add_argument("--min-conf", type=float, default=0.0, help="classifier only: show '?' below this confidence")
    ap.add_argument("--speak", action="store_true", help="read the translation aloud")
    # features2 (the training features) was extracted with complexity 2, conf 0.3 and static mode on.
    # The demo must use the same settings, otherwise the model sees differently-detected hands.
    ap.add_argument("--complexity", type=int, default=2, choices=[0, 1, 2])
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--no-static", action="store_true", help="faster tracking mode (but differs from training)")
    a = ap.parse_args()
    if EMB_DIR:
        raise SystemExit("The live demo does not support RGB-embedding models. Run: Remove-Item Env:ISL_EMB_DIR")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        predict = load_model(a.ckpt, dev)
    except RuntimeError as e:
        raise SystemExit(f"Could not load the checkpoint (feature settings may differ from training, e.g. ISL_COMPACT): {e}")

    holistic = mp.solutions.holistic.Holistic(static_image_mode=not a.no_static, model_complexity=a.complexity,
                                              min_detection_confidence=a.conf, min_tracking_confidence=a.conf)
    cap = cv2.VideoCapture(a.cam)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    seg = ClipSegmenter(fps / a.stride, a.pause, a.max_seconds)
    history = collections.deque(maxlen=4)
    i = 0

    def translate(clip):
        x = normalize(np.stack(clip))
        if FILL_MAX_GAP:
            x = fill_gaps(x, FILL_MAX_GAP)
        if len(x) > MAX_T:
            x = resample(x, MAX_T)
        kp = torch.from_numpy(to_features(x))[None].to(dev)
        mask = torch.ones(1, kp.shape[1], dtype=torch.long, device=dev)
        return predict(kp, mask)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        if i % a.stride == 0:
            raw, hands = frame_to_raw(holistic, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            clip = seg.push(raw, hands)
            if clip is not None:
                text, conf = translate(clip)
                if conf is not None and conf < a.min_conf:
                    text = "?"
                elif a.speak and text:
                    speak(text)
                history.append(text if conf is None else f"{text} ({conf * 100:.0f}%)")
        y = 30
        for line in history:
            cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            y += 32
        if seg.active:
            cv2.putText(frame, "signing...", (10, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
        cv2.imshow("ISL -> English", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()