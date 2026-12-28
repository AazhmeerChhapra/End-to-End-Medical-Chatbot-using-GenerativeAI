# Results for CV

Every number here comes from one run on my own machine on 25 Dec 2026 (log: `logs/run_20261225_201000.log`, not committed), with the command that produced it.

**Machine:** Windows 11, Lenovo Legion, NVIDIA RTX 5060 Laptop GPU 8 GB (driver 596.49), 32 GB RAM, Python 3.12, Ollama 0.31.1.
**Full run command:** `powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1 -SkipInstall`

## Task 1: repo clean-up

| What | Result | Command |
|---|---|---|
| README with architecture, setup, limitations | done | `README.md` |
| Hard-coded `F:\` paths replaced with `.env` settings | done | `src/config.py`, `.env.example` |
| Packages updated to LangChain 0.3 and installed on Windows | installed with no errors (Python 3.12 venv) | `pip install -r requirements.txt` |
| Vector store built | 637 pages, 5,859 chunks (500 chars, 20 overlap), FAISS, 73 s | `python store_index.py` |
| Chatbot starts and answers | passed: app loaded in 8.8 s, first answer in 29.3 s (includes loading LLaMA 2 onto the GPU), Flask `/` and `/get` both HTTP 200 | `python scripts\smoke_test.py` |
| Copyrighted PDF removed from tracked files, `data/` in `.gitignore` | done | `git show --stat` |
| PDF and old API key removed from git history | done: rewritten with git filter-repo and force-pushed on 25 Dec 2026; repo size 13.4 MB to 33 KB; PDF and key found in 0 commits afterwards | `rewrite_history.ps1`, `git push --force origin main` |

## Task 2: RAGAS evaluation

18 test questions, local FAISS store, answers from LLaMA 2 7B chat (Ollama), judged by Qwen 2.5 7B (Ollama, temperature 0), top-k = 2, embeddings all-MiniLM-L6-v2. No paid API.
Command: `python eval\ragas_eval.py`. Total time 4 min 51 s including model loading (answering 36 s, scoring 243 s for 54 metric jobs, from summary.json).

| Metric | Mean | Scored / total |
|---|---|---|
| Faithfulness | 0.769 | 18 / 18 |
| Answer relevancy | 0.870 | 18 / 18 |
| Context precision (without reference) | 0.583 | 18 / 18 |

Per-question scores are in `eval/results/ragas_scores.csv` on my machine. That file and `answers.json` are not committed because they contain passages from the source PDF; `eval/results/summary.json` is committed.

**What the numbers say:** answers mostly stay on topic (0.87) and about three quarters of their claims are supported by the retrieved text (0.77). Retrieval is the weakest part (0.58): with only the top 2 chunks of 500 characters, one of the two is often not useful. The next step would be a larger top-k or a reranker, measured with the same script.

**Caveats:** a 7B local judge is less reliable than a large model, the questions have no reference answers (so context recall and answer correctness are not measured), and 18 questions is a small sample. The answer model uses temperature 0.8, so a rerun gives slightly different numbers.

## Possible CV bullet (all numbers from the run above)

Rebuilt a RAG medical chatbot (LangChain, FAISS/Pinecone, LLaMA 2 via Ollama, Flask) and evaluated it with RAGAS using a local Qwen 2.5 7B judge on 18 questions, reaching 0.77 faithfulness and 0.87 answer relevancy, and identifying retrieval (0.58 context precision) as the main weakness.
