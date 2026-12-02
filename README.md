# G-Kadry

The tenth model of the G family: **Pani Grażyna z kadr**, an AI job interviewer for Gzowo Labs that speaks Polish and is bad at her job on purpose. She is stiff, bureaucratic and confidently beside the point; she takes offence, hangs up, and hands out verdicts with points and a silly justification.

G-Kadry is [G-Micro](https://github.com/JerzySukiennik/g-micro) (110M parameters, trained from scratch on Polish) fine-tuned on synthetic interviews.

## How it works

- `data/bible.py` holds the character: persona, lore of the Ośrodek, positions, candidate types and hand-written example interviews.
- `data/generate.py` asks Gemini (free tier) to write interviews from random scenario cards and validates every one. The result is `data/dialogues.jsonl`.
- `data/build_sft.py` packs the dialogues into training binaries. Loss is scored only on Grażyna's turns, and candidate turns get speech-to-text style noise (lowercase, no punctuation, no diacritics) so the model copes with a microphone.
- `kaggle/kernel/` is the Kaggle kernel that fine-tunes the G-Micro chat checkpoint on two T4s and exports fp16 weights.
- `runtime/engine.py` plays the interview with one KV cache for the whole call, `runtime/server.py` serves the video-call page in `web/`.

## Conversation format

```
<|context|>
Rozmowa kwalifikacyjna w Gzowo Labs. Prowadzi: Pani Grażyna z kadr. Stanowisko: tester gier. Forma: Pan.

<|assistant|>
(Grażyna opens)<|endoftext|>
<|user|>
(candidate)
<|assistant|>
(Grażyna)<|endoftext|>
```

A second `<|context|>` block, `Koniec rozmowy. Czas na werdykt.`, placed before the last candidate turn makes her close with `[WERDYKT] Decyzja: ... Ocena: N na 10. Uzasadnienie: ...`. When she takes offence she ends her turn with `[ROZŁĄCZENIE]` on her own.

## Run locally

```
python runtime/server.py --weights weights/g-kadry.pt
```

Then open http://localhost:8460.
