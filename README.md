# G-Kadry

The tenth model of the G family: **Pani Grażyna z kadr**, an AI job interviewer for Gzowo Labs that speaks Polish and is bad at her job on purpose. She is stiff, bureaucratic and confidently beside the point; she takes offence, hangs up, and hands out verdicts with points and a silly justification.

G-Kadry is [G-Micro](https://github.com/JerzySukiennik/g-micro) (110M parameters, trained from scratch on Polish) fine-tuned on 7036 synthetic interviews. You talk to her in a fake video call: she is a photoreal talking head, you answer by voice, and the call ends with a stamped interview protocol.

## How it works

- `data/bible.py` holds the character: persona, lore of the Ośrodek, positions, candidate types and hand-written example interviews.
- `data/generate.py` asks Gemini (free tier) to write interviews from random scenario cards and validates every one. The result is `data/dialogues.jsonl`.
- `data/build_sft.py` packs the dialogues into training binaries. Loss is scored only on Grażyna's turns, and candidate turns get speech-to-text style noise (lowercase, no punctuation, no diacritics) so the model copes with a microphone.
- `kaggle/kernel/` is the Kaggle kernel that fine-tunes the G-Micro chat checkpoint on two T4s and exports fp16 weights.
- `kaggle/face/` is the Kaggle kernel that makes her face: SDXL portraits, then a looping "mouth atlas" rendered with LivePortrait retargeting. Every frame of the loop exists in six mouth shapes laid out in a 3x2 grid, with shared blinks, glances and head sway.
- `runtime/engine.py` plays the interview with one KV cache for the whole call. `runtime/server.py` serves the page in `web/`, streams her replies, speaks them and transcribes the microphone when the browser cannot.
- `web/` is the call itself. The page draws one tile of the atlas per frame and picks the mouth shape from the loudness and brightness of her voice, so her lips follow what she says.

## Voice

Her voice is tried in this order: Gemini TTS (natural, free tier, 3 requests per minute per model), the local Piper voice `pl_PL-gosia-medium` (instant, no limits), macOS `say -v Zosia`. A call that falls back stays on the fallback voice until it ends. Speech recognition uses the browser's Web Speech API, then a recorded clip sent to Gemini, then the keyboard.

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
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch "numpy<2" tokenizers piper-tts
.venv/bin/python -m piper.download_voices pl_PL-gosia-medium --data-dir voices
.venv/bin/python runtime/server.py --weights weights/g-kadry.pt
```

Then open http://localhost:8460. Put `GEMINI_API_KEYS=key1,key2` in `.env` for the natural voice and the speech-to-text fallback; without it she speaks with Piper. Add `?mute=1` to the address for a silent run and `?type=1` to answer from the keyboard only. Keys 1, 2 and 3 switch the three call layouts.
