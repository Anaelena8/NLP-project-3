"""The model as a 20-way classifier, built on common.load_model / common.next_token_logits.

Two ways to get a label out of the model (the "framing" question):

  score     No decoding: rank the 20 answers by log P(answer | prompt). Never unparseable.
            Letters are one token each, so this is exactly common.score (one forward pass, next-token
            logits of the 20 letters). Emoji/name answers have several tokens: each candidate is
            scored separately (teacher forcing), summing (or averaging) its token log-probs.
  generate  The model writes an answer (greedy or sampled) that is parsed (labels.parse_answer);
            off-list answers are counted wrong and their rate is reported. Sampling: temperature,
            top_p, and n_samples > 1 with a majority vote (self-consistency).

Same autocast (fp16 on GPU), same left padding with position ids from the mask, as common.py.
"""
from __future__ import annotations

from collections import Counter

import torch

from p3 import common as C
from p3.prompting.labels import NUM_LABELS, UNPARSEABLE, answer_string, parse_answer

# Short names -> Hugging Face ids. Qwen 0.5B is the shared model (common.MODEL_ID) and the LoRA base.
# Llama is gated on Hugging Face: accept the licence and set an HF token first (Colab: Secrets -> HF_TOKEN).
MODELS = {
    "qwen-0.5b": C.MODEL_ID,
    "smollm2-360m": "HuggingFaceTB/SmolLM2-360M-Instruct",
    "llama-1b": "meta-llama/Llama-3.2-1B-Instruct",
    "qwen-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
}


def _autocast(device: torch.device):
    return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda")


class LLM:
    def __init__(self, model: str = "qwen-0.5b", adapter: str | None = None, hf_model=None, tok=None):
        """`hf_model`/`tok` can be passed directly (tests, or a model already loaded)."""
        self.name = model
        if hf_model is None:
            hf_model, tok = C.load_model(MODELS.get(model, model), adapter=adapter)
        self.model, self.tok = hf_model.eval(), tok
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def prompt_ids(self, messages: list[dict]) -> list[int]:
        """Same tokenisation as common.encode: chat template as text, then tokenize."""
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def _left_pad(self, seqs: list[list[int]]) -> dict:
        batch = self.tok.pad({"input_ids": seqs}, padding=True, return_tensors="pt")
        return {k: v.to(self.device) for k, v in batch.items()}

    # ---------- score ----------
    def candidate_ids(self, fmt: str) -> list[list[int]]:
        return [self.tok.encode(answer_string(l, fmt), add_special_tokens=False) for l in range(NUM_LABELS)]

    @torch.no_grad()
    def score(self, batch_ids: list[list[int]], fmt: str, norm: str = "sum", max_seqs: int = 8) -> torch.Tensor:
        """(batch, 20) log P(answer_l | prompt)."""
        cands = self.candidate_ids(fmt)
        firsts = [c[0] for c in cands]
        if all(len(c) == 1 for c in cands) and len(set(firsts)) == NUM_LABELS:
            # One token per answer (letters): exactly common.score's computation.
            logits = C.next_token_logits(self.model, self._left_pad(batch_ids))
            return torch.log_softmax(logits, -1)[:, firsts].cpu()

        # Several tokens per answer: score every prompt+candidate sequence (right-padded).
        seqs, spans = [], []
        for p in batch_ids:
            for c in cands:
                seqs.append(p + c)
                spans.append((len(p), len(c)))
        scores = torch.empty(len(seqs))
        pad = self.tok.pad_token_id
        for start in range(0, len(seqs), max_seqs):
            chunk = seqs[start:start + max_seqs]
            width = max(map(len, chunk))
            ids = torch.full((len(chunk), width), pad, dtype=torch.long)
            mask = torch.zeros_like(ids)
            for i, s in enumerate(chunk):
                ids[i, :len(s)] = torch.tensor(s)
                mask[i, :len(s)] = 1
            with _autocast(self.device):
                logits = self.model(input_ids=ids.to(self.device), attention_mask=mask.to(self.device)).logits
            # log-softmax only at the answer positions: over the whole sequence x 150k vocabulary it needs
            # ~15 GB for 64 sequences (that ran out of memory on a T4)
            for i, s in enumerate(chunk):
                plen, clen = spans[start + i]
                logp = torch.log_softmax(logits[i, plen - 1:plen + clen - 1].float(), -1)
                tok_lp = logp[torch.arange(clen), torch.tensor(s[plen:], device=logp.device)]
                scores[start + i] = (tok_lp.sum() if norm == "sum" else tok_lp.mean()).item()
            del logits
        return scores.view(len(batch_ids), NUM_LABELS)

    # ---------- generate ----------
    @torch.no_grad()
    def generate(self, batch_ids: list[list[int]], max_new_tokens: int = 10, do_sample: bool = False,
                 temperature: float = 1.0, top_p: float = 1.0, n_samples: int = 1, seed: int = 0) -> list[list[str]]:
        """Per prompt, a list of n_samples generated strings."""
        batch = self._left_pad(batch_ids)
        kw = dict(max_new_tokens=max_new_tokens, pad_token_id=self.tok.pad_token_id, num_return_sequences=n_samples)
        if do_sample:
            torch.manual_seed(seed)
            kw.update(do_sample=True, temperature=temperature, top_p=top_p, top_k=0)
        else:
            kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        with _autocast(self.device):
            out = self.model.generate(**batch, **kw)
        texts = self.tok.batch_decode(out[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
        return [texts[i * n_samples:(i + 1) * n_samples] for i in range(len(batch_ids))]


def majority_vote(labels: list[int]) -> int:
    """Most common valid label; ties -> the one seen first; all invalid -> -1."""
    valid = [l for l in labels if l != UNPARSEABLE]
    if not valid:
        return UNPARSEABLE
    counts = Counter(valid)
    top = max(counts.values())
    return next(l for l in valid if counts[l] == top)


def parse_all(samples: list[str], fmt: str) -> list[int]:
    return [parse_answer(s, fmt) for s in samples]
