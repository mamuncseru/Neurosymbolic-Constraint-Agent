# Running on a GPU cluster

All tests, dataset verification, and mock-backend arm runs work on a CPU.
Only `HFBackend` (`src/nsa/backends/hf.py`) and the Phase 0 capability probe
(`bench/probe.py`) require a GPU.

---

## Site-specific Slurm configuration

The Slurm wrapper in `bench/probe.sh` is written for the authors' cluster
(`gpu` partition, node `nedc_012` with 4× A40 48 GB). Adapt `#SBATCH` headers
and `NSA_ROOT` for your own cluster:

```bash
sbatch --export=ALL,NSA_ROOT=$PWD bench/probe.sh
```

`bench/probe.sh` passes any extra arguments straight through to `bench/probe.py`
(for example `--model` or `--max-new-tokens`).

---

## Offline compute nodes and `resolve_local`

Many HPC compute nodes have no DNS or outbound internet. Setting
`HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` avoids a ~25-second retry
storm, and both `bench/probe.py` and `src/nsa/backends/hf.py` call
`resolve_local(model_name)` before `from_pretrained`:

- If `model_name` is already a local directory, it is used directly.
- Otherwise `huggingface_hub.snapshot_download(model_name, local_files_only=True)`
  maps the repo ID (such as `Qwen/Qwen2.5-Coder-7B-Instruct`) to its cached
  snapshot directory on disk, so `transformers` treats the path as local and
  never attempts a `model_info()` network request.

Pre-download the model weights once from a login node that has network access:

```bash
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen2.5-Coder-7B-Instruct')
"
```

---

## Using `HFBackend` directly

```python
from nsa import dataset
from nsa.arms import NeurosymbolicArm
from nsa.backends.hf import HFBackend
from nsa.ledger import TokenLedger

ledger = TokenLedger()
backend = HFBackend(
    "Qwen/Qwen2.5-Coder-7B-Instruct",
    ledger=ledger,
    batch_size=8,
    device="cuda",
    dtype="bfloat16",
)
pilots = dataset.load("data/pilot.jsonl")
results = NeurosymbolicArm(max_repairs=3).run(pilots, seeds=[0], backend=backend)
print(ledger.summary())
```

Three implementation details in `HFBackend` worth knowing:

- **Left padding** is forced on the tokenizer so batched decoder-only
  generation does not continue from pad tokens.
- **Attention-mask token counts** ensure short prompts batched alongside long
  repair prompts are never billed for padding.
- **Seed grouping** splits each batch by seed and re-seeds PyTorch per chunk
  so sampling stays reproducible for a fixed batch composition.
