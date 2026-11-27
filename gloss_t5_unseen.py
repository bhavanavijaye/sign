"""Can the Transformer translate gloss sequences of sentences it has NEVER seen?
5-fold cross-validation over SENTENCES (no videos needed, takes a few minutes).

  python gloss_t5_unseen.py --glosses "D:\\sign lang dataset\\archive\\ISL_CSLRT_Corpus\\ISL_CSLRT_Corpus\\corpus_csv_files\\ISL Corpus sign glosses.csv"

Input: the TRUE gloss sequence (e.g. YOU FREE TODAY). Output: English. Exact match is checked after lower-casing
and removing punctuation. This measures the gloss -> English half of the pipeline on its own.
"""
import argparse, random
import torch

from gloss_utils import load_glosses, norm, train_t5, t5_translate

ap = argparse.ArgumentParser()
ap.add_argument("--glosses", required=True)
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()

G = load_glosses(a.glosses)
sents = sorted(G)
random.Random(a.seed).shuffle(sents)
dev = "cuda" if torch.cuda.is_available() else "cpu"
print(f"{len(sents)} sentences with glosses | device {dev}")

ok_total, n_total, shown = 0, 0, 0
all_out, all_ref = [], []
for k in range(a.folds):
    test = sents[k::a.folds]
    train = [s for s in sents if s not in set(test)]
    model, tok = train_t5([(" ".join(G[s]), s) for s in train], dev, epochs=a.epochs, seed=a.seed + k)
    out = t5_translate(model, tok, [" ".join(G[s]) for s in test], dev)
    ok = sum(norm(o) == s for o, s in zip(out, test))
    ok_total += ok; n_total += len(test)
    all_out += [norm(o) for o in out]; all_ref += test
    print(f"fold {k + 1}/{a.folds}: {ok}/{len(test)} unseen sentences translated exactly")
    for o, s in list(zip(out, test))[:3]:
        if shown < 12:
            print(f"   {' '.join(G[s]):32s} -> {o}   (true: {s})")
            shown += 1
print(f"\nunseen-sentence gloss -> English exact match: {ok_total}/{n_total} = {100 * ok_total / n_total:.1f}%")
try:
    import sacrebleu
    print(f"BLEU (partial credit for close wording): {sacrebleu.corpus_bleu(all_out, [all_ref]).score:.1f}")
except ImportError:
    print("pip install sacrebleu to also get BLEU")
print("Exact match is strict: 'you are free today' counts as wrong for 'are you free today'.")