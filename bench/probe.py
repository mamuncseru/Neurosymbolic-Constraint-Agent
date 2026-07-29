"""Phase 0 probe: is the operating point viable at all?

The repair loop is only measurable inside a narrow band of model capability.
Too weak and every spec fails for the same shallow reason, so the loop has
nothing to repair and both arms floor at zero. Too strong and the first spec
always works, so the loop never fires and the experiment has no dynamic range.
This script measures where Qwen2.5-Coder-7B actually sits by handing it three
pilot problems and reading what comes back — before any of the real 25 are
touched.

It answers three questions, in order of how badly a wrong guess would hurt:

1. Does the model emit *runnable* Z3Py at all, or does it need the repair loop
   just to clear the syntax bar?
2. When a spec runs, is the answer right — and when it is wrong, does it fail
   loudly (crash/unsat) or silently (clean `sat`, wrong answer)? The silent
   rate here is the first estimate of the ceiling the whole project is about.
3. Is the direct-answer baseline non-trivial on the same problems? If the
   baseline already scores 3/3 on pilots, the real set is too easy.

Usage:  python bench/probe.py [--model NAME] [--max-new-tokens N]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from nsa import dataset, grading, prompts, solver  # noqa: E402
from nsa.extract import extract_code, strip_thinking  # noqa: E402

DEFAULT_MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"


def resolve_local(name: str) -> str:
    """Map a repo id to its on-disk snapshot, or return `name` unchanged.

    Compute nodes have no DNS, and `transformers` reaches the network even in
    offline mode: `_patch_mistral_regex` calls `model_info()` for any path it
    does not consider local, which raises `ConnectionError` before the cached
    weights are ever consulted. Handing it a real directory makes the check
    short-circuit on `_is_local`.
    """
    if os.path.isdir(name):
        return name
    try:
        from huggingface_hub import snapshot_download

        return snapshot_download(name, local_files_only=True)
    except Exception:  # noqa: BLE001 - fall back to the id and let HF report
        return name


def load_model(name: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = resolve_local(name)
    print(f"[probe] loading {name}\n[probe]   from {path}", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()
    print(f"[probe] loaded in {time.time() - t0:.1f}s", flush=True)
    return tok, model


def generate(tok, model, prompt: str, max_new_tokens: int, seed: int = 0) -> str:
    import torch

    torch.manual_seed(seed)
    messages = [{"role": "user", "content": prompt}]
    text = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,  # greedy: the probe measures capability, not spread
            pad_token_id=tok.pad_token_id or tok.eos_token_id,
        )
    completion = out[0][inputs["input_ids"].shape[1] :]
    return tok.decode(completion, skip_special_tokens=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-new-tokens", type=int, default=1200)
    ap.add_argument("--data", default=str(ROOT / "data" / "pilot.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "bench" / "probe_results.json"))
    args = ap.parse_args()

    problems = dataset.load(args.data)
    print(f"[probe] {len(problems)} pilot problems", flush=True)

    tok, model = load_model(args.model)
    records = []

    for p in problems:
        print(f"\n{'=' * 70}\n[probe] {p.id}  ({p.family})\n{'=' * 70}", flush=True)
        rec: dict = {"id": p.id, "family": p.family}

        # --- neurosymbolic path: translate, then run -----------------------
        t0 = time.time()
        reply = strip_thinking(
            generate(tok, model, prompts.translation_prompt(p), args.max_new_tokens)
        )
        gen_s = time.time() - t0
        code = extract_code(reply)
        rec["gen_seconds"] = round(gen_s, 1)
        rec["reply_chars"] = len(reply)
        rec["code_chars"] = len(code)

        if not code:
            rec["spec_outcome"] = "no_code"
            rec["spec_correct"] = False
            print("[probe] no code block in reply", flush=True)
            print(reply[:600], flush=True)
        else:
            res = solver.run_spec(code, p.answer_keys, timeout_seconds=20)
            g = grading.grade(res.answer, p.expected, p.answer_keys)
            rec["spec_outcome"] = res.outcome
            rec["spec_correct"] = g.correct
            rec["spec_reason"] = g.reason
            rec["spec_feedback"] = res.feedback[:400]
            print(f"[probe] gen {gen_s:.1f}s | outcome={res.outcome} "
                  f"| correct={g.correct} | {g.reason}", flush=True)
            if res.feedback:
                print(f"[probe] feedback: {res.feedback[:400]}", flush=True)
            rec["code"] = code

        # --- baseline path: answer directly --------------------------------
        t0 = time.time()
        direct = strip_thinking(
            generate(tok, model, prompts.direct_prompt(p), args.max_new_tokens)
        )
        payload, err = solver.extract_answer(direct)
        dg = grading.grade(payload, p.expected, p.answer_keys)
        rec["direct_seconds"] = round(time.time() - t0, 1)
        rec["direct_parsed"] = payload is not None
        rec["direct_correct"] = dg.correct
        rec["direct_reason"] = dg.reason if payload is not None else err
        print(f"[probe] direct: parsed={payload is not None} "
              f"correct={dg.correct} | {rec['direct_reason'][:200]}", flush=True)

        records.append(rec)

    # --- verdict ----------------------------------------------------------
    n = len(records)
    ran = sum(r["spec_outcome"] in solver.ANSWERING for r in records)
    spec_ok = sum(bool(r["spec_correct"]) for r in records)
    silent = sum(
        1
        for r in records
        if r["spec_outcome"] in solver.ANSWERING and not r["spec_correct"]
    )
    direct_ok = sum(bool(r["direct_correct"]) for r in records)
    direct_parsed = sum(bool(r["direct_parsed"]) for r in records)

    print(f"\n{'=' * 70}\n[probe] VERDICT over {n} pilot problems\n{'=' * 70}")
    print(f"  spec produced a gradable answer : {ran}/{n}")
    print(f"  spec correct                    : {spec_ok}/{n}")
    print(f"  silent mis-formalisation        : {silent}/{n}  (ran clean, wrong)")
    print(f"  direct answer parsed            : {direct_parsed}/{n}")
    print(f"  direct answer correct           : {direct_ok}/{n}")
    print("\n  outcome distribution:")
    counts: dict[str, int] = {}
    for r in records:
        counts[r["spec_outcome"]] = counts.get(r["spec_outcome"], 0) + 1
    for k, v in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"    {k:<18} {v}")

    Path(args.out).write_text(json.dumps(records, indent=2))
    print(f"\n[probe] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
