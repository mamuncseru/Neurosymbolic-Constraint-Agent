"""HuggingFace backend. The only place a GPU is touched.

Three details here are load-bearing rather than incidental:

**Left padding.** Decoder-only generation with right padding produces quiet
garbage — the model continues from pad tokens instead of from the prompt — and
it does not raise, it just lowers every score a little. The tokenizer is forced
to left-pad on construction rather than trusting the checkpoint's default.

**Per-sequence token accounting.** Counts come from the attention mask, not
from the padded tensor width, so a short prompt batched next to a long one is
not charged for the padding. Getting this wrong would inflate the arms with
heterogeneous prompt lengths — which is exactly the neurosymbolic arms, whose
repair prompts carry a whole failed program.

**Seed grouping.** Sampling RNG is process-global, so a batch containing mixed
seeds cannot honour all of them. The batch is therefore split into homogeneous
seed groups and the generator is re-seeded per group. Reproducibility still
depends on batch *composition* being stable, which the runner guarantees by
sorting; this is a real limitation and is recorded in the roadmap rather than
papered over.
"""

from __future__ import annotations

import os
from typing import Sequence

from ..ledger import TokenLedger
from .base import Generation, LLMBackend


def resolve_local(name: str) -> str:
    """Map a repo id to its on-disk snapshot, or return `name` unchanged.

    Compute nodes have no DNS, and `transformers` reaches the network even in
    offline mode: `_patch_mistral_regex` calls `model_info()` for any path it
    does not consider local, raising `ConnectionError` before the cached
    weights are consulted. Handing it a real directory short-circuits that on
    `_is_local`.
    """
    if os.path.isdir(name):
        return name
    try:
        from huggingface_hub import snapshot_download

        return snapshot_download(name, local_files_only=True)
    except Exception:  # noqa: BLE001 - fall back and let HF report the problem
        return name


class HFBackend(LLMBackend):
    """Batched generation from a local HuggingFace checkpoint."""

    def __init__(
        self,
        model_name: str,
        ledger: TokenLedger | None = None,
        *,
        batch_size: int = 8,
        device: str = "cuda",
        dtype: str = "bfloat16",
    ) -> None:
        super().__init__(ledger)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.model_name = model_name
        self.batch_size = batch_size

        path = resolve_local(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(path, padding_side="left")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            path, dtype=getattr(torch, dtype), device_map=device
        )
        self.model.eval()

    @property
    def name(self) -> str:
        return f"hf:{self.model_name}"

    def _chat(self, prompt: str) -> str:
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

    def _generate_batch(
        self,
        prompts: Sequence[str],
        *,
        seeds: Sequence[int],
        max_new_tokens: int,
        temperature: float,
    ) -> list[Generation]:
        results: list[Generation | None] = [None] * len(prompts)

        # One group per distinct seed, since the sampling RNG is global.
        groups: dict[int, list[int]] = {}
        for i, s in enumerate(seeds):
            groups.setdefault(s, []).append(i)

        for seed, indices in sorted(groups.items()):
            for start in range(0, len(indices), self.batch_size):
                chunk = indices[start : start + self.batch_size]
                for idx, gen in zip(
                    chunk,
                    self._run_chunk(
                        [prompts[i] for i in chunk], seed, max_new_tokens, temperature
                    ),
                ):
                    results[idx] = gen

        missing = [i for i, r in enumerate(results) if r is None]
        if missing:
            raise RuntimeError(f"generation produced no result for indices {missing}")
        return [r for r in results if r is not None]

    def _run_chunk(
        self,
        prompts: list[str],
        seed: int,
        max_new_tokens: int,
        temperature: float,
    ) -> list[Generation]:
        torch = self._torch
        torch.manual_seed(seed)

        texts = [self._chat(p) for p in prompts]
        enc = self.tokenizer(
            texts, return_tensors="pt", padding=True, add_special_tokens=False
        ).to(self.model.device)

        with torch.no_grad():
            out = self.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=temperature if temperature > 0 else None,
                top_p=0.95 if temperature > 0 else None,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        width = enc["input_ids"].shape[1]
        eos = self.tokenizer.eos_token_id
        gens: list[Generation] = []
        for row in range(len(prompts)):
            # Real prompt length excludes left padding.
            prompt_tokens = int(enc["attention_mask"][row].sum().item())
            completion_ids = out[row][width:]
            # Strip trailing pad, then decide whether the cap was hit.
            keep = [int(t) for t in completion_ids.tolist() if t != self.tokenizer.pad_token_id]
            hit_eos = eos in keep or (
                len(completion_ids) < max_new_tokens
            )
            if eos in keep:
                keep = keep[: keep.index(eos)]
            gens.append(
                Generation(
                    text=self.tokenizer.decode(keep, skip_special_tokens=True),
                    prompt_tokens=prompt_tokens,
                    completion_tokens=len(keep),
                    finish_reason="stop" if hit_eos else "length",
                )
            )
        return gens
