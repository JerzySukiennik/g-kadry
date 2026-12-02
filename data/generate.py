"""Generate synthetic job interviews with Pani Grazyna through the Gemini API (free tier, key rotation) and append validated dialogues to a JSONL file. Run: keys run gemini -- python3 data/generate.py --target 7000"""

import argparse
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bible

API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
KEYS = [k for k in os.environ.get("GEMINI_API_KEYS", os.environ.get("GEMINI_API_KEY", "")).split(",") if k]

SCHEMA = {
    "type": "object",
    "properties": {
        "dialogi": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "nr": {"type": "integer"},
                    "tury": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "kto": {"type": "string", "enum": ["G", "K"]},
                                "tekst": {"type": "string"},
                            },
                            "required": ["kto", "tekst"],
                        },
                    },
                    "decyzja": {"type": "string"},
                    "ocena": {"type": "integer"},
                    "uzasadnienie": {"type": "string"},
                },
                "required": ["nr", "tury"],
            },
        }
    },
    "required": ["dialogi"],
}

BAD_CHARS = re.compile(r"[\[\]\*#_<>{}|\n\r\t]|[\U0001F000-\U0001FAFF]|[☀-➿]")
lock = threading.Lock()
cooldown = {}
stats = {"ok": 0, "bad": 0, "calls": 0, "errors": 0, "reasons": {}}


def make_card(rng, nr):
    ctype = rng.choices(bible.CANDIDATE_TYPES, weights=[t["weight"] for t in bible.CANDIDATE_TYPES])[0]
    hangup = rng.random() < ctype["hangup"]
    card = {
        "nr": nr,
        "position": rng.choice(bible.POSITIONS),
        "form": "Pan" if rng.random() < 0.7 else "Pani",
        "type": ctype["id"],
        "type_desc": ctype["desc"],
        "ending": "rozlaczenie" if hangup else "werdykt",
        "answers": rng.randint(2, 5) if hangup else rng.randint(3, 7),
        "obsession": rng.choice(bible.OBSESSIONS),
        "lore": rng.choice(bible.LORE) if rng.random() < 0.6 else None,
        "absurd": rng.sample(bible.ABSURD_TOPICS, 2),
        "opening": rng.choice(bible.OPENING_TOPICS),
    }
    if not hangup:
        card["decision"] = rng.choices(bible.DECISIONS, weights=bible.DECISION_WEIGHTS)[0]
    return card


def card_text(card):
    lines = [
        f"Rozmowa nr {card['nr']}",
        f"- stanowisko: {card['position']}",
        f"- forma zwracania się do kandydata: {card['form']}",
        f"- typ kandydata: {card['type_desc']}",
        f"- liczba odpowiedzi kandydata: dokładnie {card['answers']}",
        f"- dzisiejsza obsesja Grażyny: {card['obsession']}",
    ]
    if card["lore"]:
        lines.append(f"- fakt o firmie, który Grażyna może wpleść: {card['lore']}")
    lines.append(f"- pierwsze pytanie Grażyny dotyczy: {card['opening']}")
    lines.append("- tematy na własne pytania absurdalne: " + ", ".join(card["absurd"]))
    if card["ending"] == "rozlaczenie":
        lines.append("- zakończenie: rozlaczenie (Grażyna się obraża i kończy rozmowę po ostatniej odpowiedzi kandydata)")
    else:
        lines.append(f"- zakończenie: werdykt, decyzja: {card['decision']}")
    return "\n".join(lines)


def example_json(ex):
    out = {"nr": 0, "tury": [{"kto": w, "tekst": t} for w, t in ex["turns"]]}
    if ex["ending"] == "werdykt":
        out.update({"decyzja": ex["decision"], "ocena": ex["score"], "uzasadnienie": ex["reason"]})
    return out


def build_prompt(rng, cards):
    examples = rng.sample(bible.EXAMPLES, 3)
    parts = [bible.STYLE, "\nPRZYKŁADY (tylko dla wyczucia tonu i formatu):"]
    for ex in examples:
        head = f"stanowisko: {ex['position']}, forma: {ex['form']}, zakończenie: {ex['ending']}"
        parts.append(head + "\n" + json.dumps(example_json(ex), ensure_ascii=False))
    parts.append(
        "\nZADANIE\nNapisz poniższe rozmowy. Każda zaczyna się kwestią Grażyny (G), potem na zmianę kandydat (K) i Grażyna, "
        "a kończy kwestią Grażyny. Pole decyzja, ocena i uzasadnienie wypełnij tylko przy zakończeniu werdykt "
        "(decyzja dokładnie taka, jak podano). Zwróć JSON z polem dialogi, w tej samej kolejności i z tymi samymi numerami.\n"
    )
    parts.extend(card_text(c) + "\n" for c in cards)
    return "\n".join(parts)


def words(text):
    return len(text.split())


def check(dialog, card):
    turns = dialog.get("tury") or []
    if len(turns) < 5 or len(turns) % 2 == 0:
        return "shape"
    for i, turn in enumerate(turns):
        want = "G" if i % 2 == 0 else "K"
        text = (turn.get("tekst") or "").strip()
        if turn.get("kto") != want or not text:
            return "order"
        if BAD_CHARS.search(text):
            return "chars"
        if want == "G" and words(text) > 60:
            return "g_long"
        if want == "K" and words(text) > 45:
            return "k_long"
    answers = len(turns) // 2
    if not 2 <= answers <= 8:
        return "count"
    if sum("?" not in turn["tekst"] for turn in turns[0:-1:2]) > 1:
        return "no_question"
    if turns[-1]["tekst"].strip().endswith("?"):
        return "final_question"
    if card["ending"] == "werdykt":
        decision = (dialog.get("decyzja") or "").strip().lower().rstrip(".")
        if decision not in bible.DECISIONS:
            return "decision"
        score = dialog.get("ocena")
        if not isinstance(score, int) or not 0 <= score <= 10:
            return "score"
        reason = (dialog.get("uzasadnienie") or "").strip()
        if not reason or words(reason) > 35 or BAD_CHARS.search(reason):
            return "reason"
    return None


def to_record(dialog, card, model):
    rec = {
        "position": card["position"],
        "form": card["form"],
        "type": card["type"],
        "ending": card["ending"],
        "turns": [[t["kto"], " ".join(t["tekst"].split())] for t in dialog["tury"]],
        "model": model,
    }
    if card["ending"] == "werdykt":
        reason = " ".join(dialog["uzasadnienie"].split())
        rec.update({
            "decision": dialog["decyzja"].strip().lower().rstrip("."),
            "score": dialog["ocena"],
            "reason": reason if reason.endswith((".", "!")) else reason + ".",
        })
    return rec


def pick_slot(models):
    while True:
        now = time.time()
        with lock:
            free = [(m, k) for m in models for k in KEYS if cooldown.get((m, k), 0) <= now]
            if free:
                best_model = free[0][0]
                choices = [s for s in free if s[0] == best_model]
                slot = random.choice(choices)
                return slot
            wake = min(cooldown.values())
        time.sleep(max(1.0, min(60.0, wake - now)))


def call(models, prompt, temperature):
    model, key = pick_slot(models)
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": 12000,
            "responseMimeType": "application/json",
            "responseSchema": SCHEMA,
        },
    }
    req = urllib.request.Request(
        API.format(model=model), data=json.dumps(body).encode(),
        headers={"x-goog-api-key": key, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            data = json.load(resp)
    except urllib.error.HTTPError as err:
        text = err.read().decode(errors="ignore")
        wait = 20.0
        match = re.search(r'"retryDelay":\s*"(\d+)', text)
        if match:
            wait = float(match.group(1)) + 2
        if err.code == 429 and re.search(r"PerDay|per day|daily", text, re.I):
            wait = 3600.0
        if err.code in (400, 401, 403, 404):
            wait = 86400.0
        with lock:
            if err.code >= 500 and model != models[-1]:
                for k in KEYS:
                    cooldown[(model, k)] = time.time() + 600
            elif err.code >= 500:
                cooldown[(model, key)] = time.time() + 8
            else:
                cooldown[(model, key)] = time.time() + wait
            stats["errors"] += 1
        return model, None, f"http {err.code} {text[:160]!r}"
    except Exception as err:
        with lock:
            if model != models[-1]:
                for k in KEYS:
                    cooldown[(model, k)] = time.time() + 600
            else:
                cooldown[(model, key)] = time.time() + 8
            stats["errors"] += 1
        return model, None, f"net {err!r}"
    try:
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        return model, json.loads(text), data.get("usageMetadata")
    except Exception as err:
        return model, None, f"parse {err!r} {json.dumps(data)[:200]}"


def worker(args, out_path, counter, rng):
    while True:
        with lock:
            if stats["ok"] >= args.target:
                return
            base = counter[0]
            counter[0] += args.per_call
        cards = [make_card(rng, i + 1) for i in range(args.per_call)]
        prompt = build_prompt(rng, cards)
        model, result, info = call(args.models, prompt, args.temperature)
        with lock:
            stats["calls"] += 1
        if result is None:
            print(f"[{time.strftime('%H:%M:%S')}] fail {model}: {info}", flush=True)
            continue
        by_nr = {}
        for dialog in result.get("dialogi") or []:
            by_nr[dialog.get("nr")] = dialog
        good = []
        for card in cards:
            dialog = by_nr.get(card["nr"])
            reason = "missing" if dialog is None else check(dialog, card)
            with lock:
                if reason:
                    stats["bad"] += 1
                    stats["reasons"][reason] = stats["reasons"].get(reason, 0) + 1
                else:
                    good.append(to_record(dialog, card, model))
        with lock:
            with out_path.open("a", encoding="utf-8") as f:
                for rec in good:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats["ok"] += len(good)
            print(f"[{time.strftime('%H:%M:%S')}] {model} +{len(good)}/{len(cards)}  total {stats['ok']}/{args.target}  "
                  f"bad {stats['bad']} {stats['reasons']}  usage {info}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "dialogues.jsonl")
    ap.add_argument("--target", type=int, default=7000)
    ap.add_argument("--per-call", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=1.1)
    ap.add_argument("--models", type=lambda s: s.split(","), default=["gemini-3.8-flash", "gemini-3.5-flash-lite"])
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    if not KEYS:
        raise SystemExit("no GEMINI_API_KEYS in env, run through: keys run gemini -- ...")
    if args.out.exists():
        with args.out.open(encoding="utf-8") as f:
            stats["ok"] = sum(1 for _ in f)
    print(f"start: {stats['ok']} dialogues on disk, target {args.target}, keys {len(KEYS)}, models {args.models}", flush=True)
    counter = [0]
    seed = args.seed if args.seed is not None else int(time.time())
    with ThreadPoolExecutor(args.workers) as pool:
        for i in range(args.workers):
            pool.submit(worker, args, args.out, counter, random.Random(seed + i))
    print(f"done: {stats}", flush=True)


if __name__ == "__main__":
    main()
