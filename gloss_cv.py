"""Gloss-based continuous pipeline on ISL-CSLRT, 7-fold cross-validation (same folds as crossval.py):

    keypoints --Bi-LSTM + CTC--> gloss sequence --> English sentence

CTC needs no word boundaries: the model is only told which glosses occur in a video (e.g. YOU FREE TODAY).
Three ways to turn the model output into a sentence are reported:
  lookup  : greedy CTC glosses, then the training sentence whose gloss sequence is closest (closed set)
  rescore : for every training sentence compute how likely the CTC model finds its gloss sequence for this
            video (CTC likelihood) and pick the most likely one (uses the full probabilities, closed set)
  t5      : a Transformer (t5-small) trained on the gloss -> English pairs of the training sentences (--t5)

  python gloss_cv.py --features features2 --glosses "D:\\...\\corpus_csv_files\\ISL Corpus sign glosses.csv" --t5
Takes roughly an hour (7 CTC models; the T5 part adds a few minutes per fold).
Compare with the direct classifier on the same folds: 51.7%.
"""
import argparse, csv, json, math, os, random
import numpy as np
import torch, torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import read_manifest, SignDataset, collate, FEAT_DIM
from model_bilstm import KpEncoder
from crossval import make_folds
from gloss_utils import (norm, load_glosses, edit_distance, ctc_greedy, nearest_sentence,
                         train_t5, t5_translate)


class CTCGloss(nn.Module):
    def __init__(self, n_gloss, hid=256, layers=2, dropout=0.3):
        super().__init__()
        self.enc = KpEncoder(FEAT_DIM, hid, layers, dropout)
        self.out = nn.Linear(2 * hid, n_gloss + 1)  # index 0 = CTC blank

    def forward(self, kp, mask):
        return self.out(self.enc(kp, mask))        # (B, T, n_gloss + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features2")
    ap.add_argument("--glosses", required=True, help="path of 'ISL Corpus sign glosses.csv'")
    ap.add_argument("--folds", type=int, default=7)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hid", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--blocked", action="store_true")
    ap.add_argument("--t5", action="store_true", help="also translate glosses with a fine-tuned t5-small")
    ap.add_argument("--t5-epochs", type=int, default=40)
    ap.add_argument("--init-enc", default="", help="start the encoder from a word-level checkpoint (e.g. runs\\inc_all_s1\\best.pt)")
    ap.add_argument("--out", default="runs/gloss_cv")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(a.seed); np.random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)

    G = load_glosses(a.glosses)
    manifest = list(csv.DictReader(open(os.path.join(a.features, "manifest.csv"), encoding="utf-8")))
    source = {r["feature_path"]: r["source"] for r in manifest}
    rows = [(r["feature_path"], r["sentence"]) for r in manifest if norm(r["sentence"]) in G]
    missing = sorted({norm(r["sentence"]) for r in manifest} - set(G))
    print(f"{len(rows)} videos with a gloss sequence; sentences without glosses (skipped): {missing}")

    itos = ["<blank>"] + sorted({t for toks in G.values() for t in toks})
    stoi = {t: i for i, t in enumerate(itos)}
    print(f"gloss vocabulary: {len(itos) - 1} glosses | device {dev}")

    fold_of, skipped = make_folds(rows, a.folds, a.seed, a.blocked, source)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    tot_edits = tot_ref = n = gloss_exact = look_ok = resc_ok = t5_ok = oracle_ok = 0
    out_rows = []

    for k in range(a.folds):
        test = [r for r in rows if fold_of.get(r[0]) == k]
        train = [r for r in rows if r[0] in fold_of and fold_of[r[0]] != k]
        if not test:
            continue
        train_sents = sorted({norm(s) for _, s in train})
        cand = {s: G[s] for s in train_sents}
        print(f"fold {k + 1}/{a.folds}: train {len(train)} | test {len(test)}", flush=True)

        torch.manual_seed(a.seed + k)
        model = CTCGloss(len(itos) - 1, hid=a.hid).to(dev)
        if a.init_enc:
            sd = torch.load(a.init_enc, map_location=dev)["model"]
            model.enc.load_state_dict({kk[4:]: v for kk, v in sd.items() if kk.startswith("enc.")})
        tr = DataLoader(SignDataset(train, True), batch_size=a.bs, shuffle=True, collate_fn=collate, num_workers=0)
        te = DataLoader(SignDataset(test, False), batch_size=a.bs, shuffle=False, collate_fn=collate, num_workers=0)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
        total = a.epochs * len(tr)
        warm = max(1, int(0.05 * total))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
        for ep in range(1, a.epochs + 1):
            model.train()
            run = 0.0
            for kp, mask, sents in tr:
                logits = model(kp.to(dev), mask.to(dev))
                lp = F.log_softmax(logits, -1).transpose(0, 1)            # (T, B, C)
                tg = [[stoi[t] for t in G[norm(s)]] for s in sents]
                targets = torch.tensor([i for t in tg for i in t], dtype=torch.long, device=dev)
                tl = torch.tensor([len(t) for t in tg], dtype=torch.long, device=dev)
                il = mask.sum(1).to(dev)
                loss = ctc(lp, targets, il, tl)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step(); sched.step(); opt.zero_grad()
                run += loss.item()
            if ep % 50 == 0 or ep == a.epochs:
                print(f"  fold {k + 1} ep {ep:03d} ctc loss {run / len(tr):.4f}", flush=True)

        model.eval()
        cand_list = list(cand)
        cand_tg = [[stoi[t] for t in cand[s_]] for s_ in cand_list]
        cand_targets = torch.tensor([i for t in cand_tg for i in t], dtype=torch.long, device=dev)
        cand_tl = torch.tensor([len(t) for t in cand_tg], dtype=torch.long, device=dev)
        preds, refs, rescored = [], [], []
        with torch.no_grad():
            for kp, mask, sents in te:
                logits = model(kp.to(dev), mask.to(dev))
                best = logits.argmax(-1).cpu()
                logp = F.log_softmax(logits, -1)
                lens = mask.sum(1).tolist()
                for b in range(len(sents)):
                    ids = ctc_greedy(best[b, :lens[b]].tolist())
                    preds.append([itos[i] for i in ids])
                    refs.append(norm(sents[b]))
                    T_ = lens[b]
                    lp = logp[b, :T_].unsqueeze(1).expand(T_, len(cand_list), logp.shape[-1]).contiguous()
                    il = torch.full((len(cand_list),), T_, dtype=torch.long, device=dev)
                    nll = F.ctc_loss(lp, cand_targets, il, cand_tl, blank=0, reduction="none", zero_infinity=False)
                    rescored.append(cand_list[int(torch.argmin(nll))])

        t5_out, oracle_out = {}, {}
        if a.t5:
            model_t5, tok = train_t5([(" ".join(G[s]), s) for s in train_sents], dev, epochs=a.t5_epochs, seed=a.seed + k)
            glosses_needed = sorted({" ".join(p) for p in preds} | {" ".join(G[r]) for r in refs})
            for g_, s_ in zip(glosses_needed, t5_translate(model_t5, tok, glosses_needed, dev)):
                t5_out[g_] = norm(s_)
            del model_t5

        for pred, ref, resc in zip(preds, refs, rescored):
            truth = G[ref]
            e = edit_distance(pred, truth)
            tot_edits += e; tot_ref += len(truth); n += 1
            gloss_exact += pred == truth
            look = nearest_sentence(pred, cand)
            look_ok += look == ref
            resc_ok += resc == ref
            row = [ref, " ".join(truth), " ".join(pred), look, resc]
            if a.t5:
                t5_ok += t5_out[" ".join(pred)] == ref
                oracle_ok += t5_out[" ".join(truth)] == ref
                row.append(t5_out[" ".join(pred)])
            out_rows.append(row)
        print(f"  fold {k + 1}: sentence accuracy so far: lookup {100 * look_ok / n:.1f}% | rescore {100 * resc_ok / n:.1f}%", flush=True)

    print("\n=== GLOSS PIPELINE, cross-validation ===")
    print(f"videos tested: {n}")
    print(f"gloss error rate (CTC)            : {100 * tot_edits / tot_ref:.1f}%")
    print(f"gloss sequence exactly right      : {100 * gloss_exact / n:.1f}%")
    print(f"sentence accuracy via lookup      : {100 * look_ok / n:.1f}%")
    print(f"sentence accuracy via CTC rescore : {100 * resc_ok / n:.1f}%")
    res = {"videos": n, "gloss_error_rate": tot_edits / tot_ref, "gloss_exact": gloss_exact / n,
           "sentence_acc_lookup": look_ok / n, "sentence_acc_rescore": resc_ok / n}
    if a.t5:
        print(f"sentence accuracy via Transformer : {100 * t5_ok / n:.1f}%")
        print(f"Transformer fed the TRUE glosses  : {100 * oracle_ok / n:.1f}%  (its own accuracy, closed set)")
        res.update({"sentence_acc_t5": t5_ok / n, "t5_with_true_glosses": oracle_ok / n})
    print("direct Bi-LSTM classifier on the same task: 51.7%")
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=2)
    with open(os.path.join(a.out, "predictions.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["reference", "true_glosses", "predicted_glosses", "lookup_sentence", "rescore_sentence"] + (["t5_sentence"] if a.t5 else []))
        w.writerows(out_rows)
    print("saved:", a.out)


if __name__ == "__main__":
    main()