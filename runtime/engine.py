"""Inference engine for G-Kadry: loads the fine-tuned weights and plays Pani Grazyna turn by turn, keeping one KV cache for the whole interview."""

import re
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data"))
from model.gpt import GPT, GPTConfig, KVCache
import bible

U, A, EOT, CTX, PAD = "<|user|>", "<|assistant|>", "<|endoftext|>", "<|context|>", "<|pad|>"
VERDICT_RE = re.compile(r"Decyzja:\s*([^.]+)\.\s*Ocena:\s*(\d+)\s*na\s*10\.?\s*(?:Uzasadnienie:\s*(.*))?", re.S)
SENTENCE_END = re.compile(r"[.!?…](?=\s|$)")


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    fields = GPTConfig.__dataclass_fields__
    cfg = GPTConfig(**{k: v for k, v in (ck.get("config") or {}).items() if k in fields})
    model = GPT(cfg)
    model.load_state_dict({k: v.float() for k, v in ck["model"].items()})
    model.to(device).eval()
    return model, {"step": ck.get("step"), "best_val": ck.get("best_val")}


class Engine:
    def __init__(self, weights, tokenizer=ROOT / "data" / "tokenizer.json", device="cpu", threads=4):
        if device == "cpu":
            torch.set_num_threads(threads)
        self.device = device
        self.tok = Tokenizer.from_file(str(tokenizer))
        self.model, self.info = load_model(weights, device)
        self.cfg = self.model.config
        self.eot = self.tok.token_to_id(EOT)
        self.banned = [self.tok.token_to_id(t) for t in (U, A, CTX, PAD)]
        size = self.tok.get_vocab_size()
        wordy = [i for i in range(size) if sum(c.isalpha() for c in self.tok.decode([i])) >= 3]
        self.wordy = torch.zeros(size, dtype=torch.bool, device=device)
        self.wordy[torch.tensor(wordy, device=device)] = True

    def interview(self, position, form="Pan", **sampling):
        return Interview(self, position, form, **sampling)


class Interview:
    def __init__(self, engine, position, form, temperature=0.75, top_k=40, top_p=0.92, penalty=1.15, max_new=150):
        self.e = engine
        self.position, self.form = position, form
        self.temperature, self.top_k, self.top_p, self.penalty, self.max_new = temperature, top_k, top_p, penalty, max_new
        self.kv = KVCache(engine.cfg.n_layer)
        self.pending = []
        self.answers = 0
        self.ended = None
        self.transcript = []

    def open(self):
        ctx = bible.CONTEXT_OPEN.format(position=self.position, form=self.form)
        self.pending = self.e.tok.encode(f"{CTX}\n{ctx}\n\n{A}\n").ids
        return self._speak(False)

    def answer(self, text, verdict=False):
        text = " ".join(str(text).split())[:400] or "..."
        self.answers += 1
        self.transcript.append(["K", text])
        if self.kv.length > self.e.cfg.block_size - 280:
            verdict = True
        head = f"\n{CTX}\n{bible.CONTEXT_VERDICT}\n\n" if verdict else "\n"
        self.pending += self.e.tok.encode(f"{head}{U}\n{text}\n{A}\n").ids
        return self._speak(verdict)

    def _pick(self, logits, generated):
        logits = logits.float().clone()
        logits[self.e.banned] = float("-inf")
        if len(generated) < 3:
            logits[self.e.eot] = float("-inf")
        if generated and self.penalty != 1.0:
            seen = torch.unique(torch.tensor(generated, device=logits.device))
            seen = seen[self.e.wordy[seen]]
            vals = logits[seen]
            logits[seen] = torch.where(vals > 0, vals / self.penalty, vals * self.penalty)
        logits = logits / max(self.temperature, 1e-5)
        if self.top_k:
            kth = torch.topk(logits, min(self.top_k, logits.numel())).values[-1]
            logits[logits < kth] = float("-inf")
        probs = torch.softmax(logits, dim=-1)
        if self.top_p < 1.0:
            order = torch.argsort(probs, descending=True)
            cum = torch.cumsum(probs[order], dim=0)
            probs[order[cum - probs[order] > self.top_p]] = 0
            probs = probs / probs.sum()
        return int(torch.multinomial(probs, 1))

    @torch.no_grad()
    def _speak(self, forced_verdict):
        e = self.e
        room = e.cfg.block_size - self.kv.length - len(self.pending) - 2
        budget = max(8, min(self.max_new, room))
        step = torch.tensor([self.pending], dtype=torch.long, device=e.device)
        self.pending = []
        generated, shown = [], ""
        for _ in range(budget):
            logits, _ = e.model(step, kv=self.kv)
            nxt = self._pick(logits[0, -1], generated)
            if nxt == e.eot:
                break
            generated.append(nxt)
            step = torch.tensor([[nxt]], dtype=torch.long, device=e.device)
            text = e.tok.decode(generated)
            if text.endswith("�"):
                continue
            visible = text.split("[", 1)[0]
            if len(visible) > len(shown):
                yield {"type": "delta", "text": visible[len(shown):]}
                shown = visible
        else:
            self.pending = [generated[-1]]
        self.pending.append(e.eot)
        yield self._finish(e.tok.decode(generated).strip(), forced_verdict)

    def _finish(self, raw, forced_verdict):
        spoken, verdict, hangup = raw, None, False
        if bible.TAG_VERDICT in raw:
            spoken, _, tail = raw.partition(bible.TAG_VERDICT)
            verdict = self._verdict(tail)
        elif forced_verdict and "Decyzja:" in raw:
            spoken, _, tail = raw.partition("Decyzja:")
            verdict = self._verdict("Decyzja:" + tail)
        elif "[" in raw:
            spoken, hangup = raw.split("[", 1)[0], True
        spoken = spoken.strip()
        if not verdict and not hangup and spoken and not SENTENCE_END.search(spoken[-1:]):
            ends = [m.end() for m in SENTENCE_END.finditer(spoken)]
            if ends:
                spoken = spoken[:ends[-1]]
        if forced_verdict and not verdict and not hangup:
            verdict = {"decision": "", "score": None, "reason": ""}
        self.ended = "verdict" if verdict else "hangup" if hangup else None
        self.transcript.append(["G", spoken])
        return {"type": "end", "text": spoken, "raw": raw, "verdict": verdict, "hangup": hangup,
                "answers": self.answers, "tokens": self.kv.length}

    @staticmethod
    def _verdict(tail):
        tail = tail.split("[", 1)[0].strip()
        m = VERDICT_RE.search(tail)
        if not m:
            return {"decision": "", "score": None, "reason": tail}
        return {"decision": m.group(1).strip().lower(), "score": max(0, min(10, int(m.group(2)))),
                "reason": (m.group(3) or "").strip()}
