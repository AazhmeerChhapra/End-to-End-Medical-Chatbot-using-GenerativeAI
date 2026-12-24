# Results for CV

Every number here comes from a run on my own machine, with the command that produced it. Anything not yet run is marked as such.

**Machine:** Windows 11, Lenovo Legion, RTX 5060 8 GB, 32 GB RAM.

## Task 1: repo clean-up

| What | Status | How it was checked |
|---|---|---|
| README with architecture, setup, limitations | done | `README.md` |
| Hard-coded `F:\` paths replaced with `.env` settings | done | `src/config.py`, `.env.example` |
| Packages updated to LangChain 0.3 (pinned in `requirements.txt`) | done, install on Windows not yet run | `pip install -r requirements.txt` |
| Chatbot starts and answers a question | not yet run | `python scripts\smoke_test.py` |
| Copyrighted PDF removed from the current files, `data/` in `.gitignore` | done | `git show --stat` |
| PDF and old API key removed from git history | waiting for approval (needs force push) | `git filter-repo` |

## Task 2: RAGAS evaluation

Not yet run. Command: `python eval\ragas_eval.py`

| Metric | Mean | Scored / total |
|---|---|---|
| Faithfulness | not yet run | |
| Answer relevancy | not yet run | |
| Context precision (no reference) | not yet run | |

Settings used: vector store ..., answer model ..., judge model ..., top_k ..., chunks ... (filled from `eval/results/summary.json` after the run).
