"""Helpers for the gloss-based pipeline (video -> glosses -> English)."""
import csv, random, re

PREFIX = "translate gloss to English: "


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(s).lower())).strip()


def gloss_tokens(s):
    return re.sub(r"[^\w\s]", " ", str(s).upper()).split()


def load_glosses(path):
    """'ISL Corpus sign glosses.csv' -> {normalised sentence: [GLOSS, GLOSS, ...]}"""
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig", errors="replace", newline="")))
    if not rows:
        raise SystemExit(f"{path} is empty")
    cols = list(rows[0].keys())
    sc = next((c for c in cols if "sentence" in c.lower()), None)
    gc = next((c for c in cols if "gloss" in c.lower()), None)
    if sc is None or gc is None:
        raise SystemExit(f"Could not find a sentence and a gloss column in {cols}")
    out = {}
    for r in rows:
        s, g = norm(r[sc]), gloss_tokens(r[gc] or "")
        if s and g:
            out[s] = g
    return out


def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return d[len(b)]


def ctc_greedy(ids, blank=0):
    """Collapse repeated frame labels and drop blanks."""
    out, last = [], None
    for i in ids:
        if i != last and i != blank:
            out.append(i)
        last = i
    return out


def nearest_sentence(pred_tokens, candidates):
    """candidates: {sentence: [gloss tokens]}. Returns the sentence whose gloss sequence is closest."""
    best, best_score = None, None
    for sent, toks in candidates.items():
        e = edit_distance(pred_tokens, toks)
        score = (e / max(len(toks), len(pred_tokens), 1), e)
        if best_score is None or score < best_score:
            best, best_score = sent, score
    return best


def train_t5(pairs, dev, epochs=40, bs=16, lr=3e-4, seed=0):
    """pairs: [(gloss string, English sentence)]. Fine-tunes t5-small (a Transformer encoder-decoder)."""
    import torch
    from transformers import AutoTokenizer, T5ForConditionalGeneration
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained("t5-small")
    model = T5ForConditionalGeneration.from_pretrained("t5-small").to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    data = list(pairs)
    for ep in range(epochs):
        random.Random(seed + ep).shuffle(data)
        model.train()
        for i in range(0, len(data), bs):
            b = data[i:i + bs]
            enc = tok([PREFIX + g for g, _ in b], padding=True, return_tensors="pt").to(dev)
            lab = tok([s for _, s in b], padding=True, return_tensors="pt").input_ids.to(dev)
            lab[lab == tok.pad_token_id] = -100
            loss = model(**enc, labels=lab).loss
            loss.backward(); opt.step(); opt.zero_grad()
    model.eval()
    return model, tok


def t5_translate(model, tok, gloss_strings, dev, beams=4):
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(gloss_strings), 32):
            b = gloss_strings[i:i + 32]
            enc = tok([PREFIX + g for g in b], padding=True, return_tensors="pt").to(dev)
            ids = model.generate(**enc, num_beams=beams, max_new_tokens=32)
            out += tok.batch_decode(ids, skip_special_tokens=True)
    return out