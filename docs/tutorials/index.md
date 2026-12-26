# Tutorials

All four tutorials run on a laptop CPU, offline, with no GPU and no model
download. Every snippet below was executed against the repository with
`PYTHONPATH=src` and shows its real output.

| Tutorial | What you do | Time |
| --- | --- | --- |
| [01 · The 25 problems and the answer contract](dataset.md) | Load `data/problems.jsonl`, inspect a zebra and an UNSAT problem, and test `extract_answer` and `grading.grade`. | 10 min |
| [02 · The sandbox and the outcome taxonomy](sandbox.md) | Feed escape attempts, crashes, timeouts and valid Z3 specs to `solver.run_spec` and inspect all nine outcomes. | 15 min |
| [03 · The repair loop on a mock backend](repair-loop.md) | Script a model that fails twice then succeeds, a silent mis-formalisation, and Arm C (no repair) on `MockBackend`. | 15 min |
| [04 · Fair baselines and the token ledger](baselines.md) | Run Arms A, B and D side by side on a shared `TokenLedger` and read the token accounting. | 15 min |

Before starting, make sure `src/` is on your Python path:

```bash
export PYTHONPATH="$PWD/src:$PYTHONPATH"
```
