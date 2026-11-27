"""Browser demo: upload an ISL video -> English text + top-5 + spoken audio.

  pip install gradio pyttsx3
  python app.py --ckpt runs\\demo_full\\best.pt
  python app.py --ckpt runs\\demo_full\\best.pt --word-ckpt runs\\inc_s1\\best.pt    # adds a Words tab

Then open the address it prints (usually http://127.0.0.1:7860). Works with Bi-LSTM classifier checkpoints.
Same processing as training (MediaPipe complexity 2, conf 0.3, static), so one video takes about 20 to 60 seconds on CPU.
"""
import argparse, os, tempfile
from pathlib import Path
import numpy as np
import torch

from keypoints import frame_to_raw, normalize
from data import to_features, resample, fill_gaps, FILL_MAX_GAP, EMB_DIR, MAX_T


def speak_to_file(text):
    """Save the sentence as a .wav with the offline Windows voice. Returns None if pyttsx3 is missing."""
    try:
        import pyttsx3
        path = os.path.join(tempfile.mkdtemp(), "speech.wav")
        e = pyttsx3.init(); e.save_to_file(text, path); e.runAndWait()
        return path if os.path.exists(path) else None
    except Exception as ex:
        print("voice error:", ex)
        return None


def build_interface(ckpt_path, a, dev, title, description):
    import gradio as gr
    import mediapipe as mp
    from extract_keypoints import iter_frames
    from model_bilstm import build_classifier

    ck = torch.load(ckpt_path, map_location=dev)
    args = ck["args"]
    if args.get("mode") != "classify":
        raise SystemExit(f"{ckpt_path}: app.py needs a classifier checkpoint (train_bilstm.py --mode classify).")
    sents = ck["train_sents"]
    model = build_classifier(len(sents), args.get("arch", "bilstm"), args.get("hid", 256), args.get("layers", 2), args.get("dropout", 0.3)).to(dev)
    model.load_state_dict(ck["model"]); model.eval()

    def translate(video_path):
        if not video_path:
            return "Please upload a video.", None, None
        holistic = mp.solutions.holistic.Holistic(static_image_mode=not a.no_static, model_complexity=a.complexity,
                                                  min_detection_confidence=a.conf, min_tracking_confidence=a.conf)
        res = [frame_to_raw(holistic, f) for f in iter_frames("video", Path(video_path), a.stride, a.max_frames)]
        holistic.close()
        if len(res) < 4:
            return "Could not read enough frames from this video.", None, None
        x = normalize(np.stack([r for r, _ in res]))
        if FILL_MAX_GAP:
            x = fill_gaps(x, FILL_MAX_GAP)
        if len(x) > MAX_T:
            x = resample(x, MAX_T)
        kp = torch.from_numpy(to_features(x))[None].to(dev)
        mask = torch.ones(1, kp.shape[1], dtype=torch.long, device=dev)
        with torch.no_grad():
            p = torch.softmax(model(kp, mask), -1)[0]
        top = torch.topk(p, min(5, len(sents)))
        scores = {sents[i]: float(v) for v, i in zip(top.values.tolist(), top.indices.tolist())}
        best = sents[int(top.indices[0])]
        hands = float(np.mean([h for _, h in res]))
        text = f"{best}\n\n(confidence {scores[best] * 100:.0f}%, hands detected in {hands * 100:.0f}% of frames)"
        return text, scores, speak_to_file(best)

    return gr.Interface(
        fn=translate,
        inputs=gr.Video(label="Indian Sign Language video"),
        outputs=[gr.Textbox(label="English output"),
                 gr.Label(num_top_classes=5, label="Top 5 predictions"),
                 gr.Audio(label="Speech", type="filepath")],
        title=title, description=description, flagging_mode="never")


def main():
    import gradio as gr
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="sentence model (trained on ISL-CSLRT)")
    ap.add_argument("--word-ckpt", default="", help="optional word model (trained on INCLUDE words) shown in a second tab")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--max-frames", type=int, default=160)
    ap.add_argument("--complexity", type=int, default=2)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--no-static", action="store_true")
    ap.add_argument("--share", action="store_true", help="make a temporary public link")
    a = ap.parse_args()
    if EMB_DIR:
        raise SystemExit("RGB-embedding models are not supported. Run: Remove-Item Env:ISL_EMB_DIR")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sent = build_interface(
        a.ckpt, a, dev, "Real-Time Indian Sign Language to Text: Sentences",
        "Upload a short ISL video of one of the 100 trained sentences (ISL-CSLRT). "
        "Closed-set demo: cross-validated accuracy is about 52% on unseen videos.")
    if a.word_ckpt:
        word = build_interface(
            a.word_ckpt, a, dev, "Real-Time Indian Sign Language to Text: Words",
            "Upload a short ISL video of one isolated word (INCLUDE subset). Closed-set demo.")
        demo = gr.TabbedInterface([sent, word], ["Sentences (ISL-CSLRT)", "Words (INCLUDE)"])
    else:
        demo = sent
    demo.launch(inbrowser=True, share=a.share)


if __name__ == "__main__":
    main()