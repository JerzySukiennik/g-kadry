"""Pack the interview dialogues into token, mask and offset binaries for fine-tuning. Loss is scored only on Pani Grazyna's turns; candidate turns also get speech-to-text style noise."""

import argparse
import json
import random
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bible

U, A, EOT, CTX = "<|user|>", "<|assistant|>", "<|endoftext|>", "<|context|>"
HERE = Path(__file__).resolve().parent
NOISE_STYLES = ["stt", "stt", "nodia", "sttnodia"]
IDENTITY_REPEATS = 10
EXAMPLE_REPEATS = 3


def strip_diacritics(text):
    text = text.replace("ł", "l").replace("Ł", "L")
    return "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))


def stt(text):
    out = re.sub(r"[^\w\s]", " ", text.lower())
    out = " ".join(out.split())
    return out or text


def noisy(text, style):
    if style == "stt":
        return stt(text)
    if style == "nodia":
        return strip_diacritics(text)
    if style == "sttnodia":
        return strip_diacritics(stt(text))
    return text


def opening_prompt(position, form):
    ctx = bible.CONTEXT_OPEN.format(position=position, form=form)
    return f"{CTX}\n{ctx}\n\n{A}\n"


def verdict_text(farewell, decision, score, reason):
    return f"{farewell} {bible.TAG_VERDICT} Decyzja: {decision}. Ocena: {score} na 10. Uzasadnienie: {reason}"


def dialogue_segments(rec, style):
    turns = rec["turns"]
    segs = [(opening_prompt(rec["position"], rec["form"]), turns[0][1] + EOT)]
    pairs = [(turns[i][1], turns[i + 1][1]) for i in range(1, len(turns) - 1, 2)]
    for n, (cand, graz) in enumerate(pairs):
        cand = noisy(cand, style)
        if n < len(pairs) - 1:
            segs.append((f"\n{U}\n{cand}\n{A}\n", graz + EOT))
        elif rec["ending"] == "werdykt":
            reply = verdict_text(graz, rec["decision"], rec["score"], rec["reason"])
            segs.append((f"\n{CTX}\n{bible.CONTEXT_VERDICT}\n\n{U}\n{cand}\n{A}\n", reply + EOT))
        else:
            segs.append((f"\n{U}\n{cand}\n{A}\n", f"{graz} {bible.TAG_HANGUP}{EOT}"))
    return segs


def swap_form(text, form):
    if form == "Pani":
        for a, b in bible.FORM_SWAPS:
            text = text.replace(a, b)
    return text


def identity_segments(rng, records):
    out = []
    for question, answer in bible.IDENTITY:
        variants = {question, strip_diacritics(question), stt(question), strip_diacritics(stt(question))}
        for variant in sorted(variants):
            for _ in range(IDENTITY_REPEATS):
                base = rng.choice(records)
                reply = swap_form(answer, base["form"]) + " " + rng.choice(bible.RETURN_QUESTIONS)
                segs = [(opening_prompt(base["position"], base["form"]), base["turns"][0][1] + EOT)]
                depth = rng.choice([0, 0, 1, 2])
                pairs = [(base["turns"][i][1], base["turns"][i + 1][1]) for i in range(1, len(base["turns"]) - 2, 2)]
                for cand, graz in pairs[:depth]:
                    segs.append((f"\n{U}\n{cand}\n{A}\n", graz + EOT))
                segs.append((f"\n{U}\n{variant}\n{A}\n", reply + EOT))
                out.append(segs)
    return out


def example_records():
    out = []
    for ex in bible.EXAMPLES:
        rec = {k: ex[k] for k in ("position", "form", "type", "ending", "turns")}
        if ex["ending"] == "werdykt":
            rec.update({"decision": ex["decision"], "score": ex["score"], "reason": ex["reason"]})
        out.append(rec)
    return out


def encode(tok, segs, max_len):
    ids, mask = [], []
    for prompt, reply in segs:
        p = tok.encode(prompt).ids
        r = tok.encode(reply).ids
        ids.extend(p + r)
        mask.extend([0] * len(p) + [1] * len(r))
    if len(ids) > max_len:
        return None
    return np.asarray(ids, dtype=np.uint16), np.asarray(mask, dtype=np.uint8)


def build(args):
    tok = Tokenizer.from_file(str(args.tokenizer))
    a_id = tok.token_to_id(A)
    rng = random.Random(args.seed)
    records = [json.loads(line) for line in args.dialogues.open(encoding="utf-8") if line.strip()]
    print(f"dialogues: {len(records):,}  types: {dict(Counter(r['type'] for r in records))}", flush=True)
    print(f"endings: {dict(Counter(r['ending'] for r in records))}  decisions: {dict(Counter(r.get('decision') for r in records))}", flush=True)

    examples = []
    for rec in records:
        examples.append(dialogue_segments(rec, "asis"))
        examples.append(dialogue_segments(rec, rng.choice(NOISE_STYLES)))
    for rec in example_records():
        for _ in range(EXAMPLE_REPEATS):
            examples.append(dialogue_segments(rec, "asis"))
            examples.append(dialogue_segments(rec, rng.choice(NOISE_STYLES)))
    identity = identity_segments(rng, records)
    examples.extend(identity)
    print(f"identity examples: {len(identity):,}", flush=True)

    packed, dropped = [], 0
    for segs in examples:
        made = encode(tok, segs, args.max_len)
        if made is None:
            dropped += 1
            continue
        packed.append(made)
    rng.shuffle(packed)

    bad = 0
    for ids, mask in packed:
        starts = np.flatnonzero(np.diff(np.concatenate(([0], mask))) == 1)
        for s in starts:
            if s < 2 or int(ids[s - 2]) != a_id:
                bad += 1
    assert bad == 0, f"{bad} reply spans do not start right after {A}"

    tokens = np.concatenate([p[0] for p in packed])
    masks = np.concatenate([p[1] for p in packed])
    offsets = np.zeros(len(packed), dtype=np.int64)
    np.cumsum([len(p[0]) for p in packed[:-1]], out=offsets[1:])
    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    tokens.tofile(f"{args.out_prefix}_tokens.bin")
    masks.tofile(f"{args.out_prefix}_mask.bin")
    offsets.tofile(f"{args.out_prefix}_offsets.bin")

    lengths = [len(p[0]) for p in packed]
    print(f"kept {len(packed):,} examples, dropped {dropped:,} over {args.max_len} tokens", flush=True)
    print(f"{len(tokens) / 1e6:.2f}M tokens, {masks.mean() * 100:.1f}% scored, "
          f"mean {np.mean(lengths):.0f}, max {max(lengths)} tokens per example", flush=True)
    print("--- sample ---", flush=True)
    print(tok.decode([int(t) for t in packed[0][0]], skip_special_tokens=False), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dialogues", type=Path, default=HERE / "dialogues.jsonl")
    ap.add_argument("--tokenizer", type=Path, default=HERE / "tokenizer.json")
    ap.add_argument("--out-prefix", type=Path, default=HERE / "kadry_sft")
    ap.add_argument("--max-len", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    build(ap.parse_args())
