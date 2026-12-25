# End-to-End Medical Chatbot using Generative AI

A retrieval-augmented generation (RAG) chatbot that answers medical questions from a medical reference PDF that you supply. It finds the most relevant passages in the PDF, gives them to a LLaMA 2 model as context, and returns an answer through a simple web chat page. Everything except the optional Pinecone store runs locally.

> **Not medical advice.** This is a learning project. Answers can be wrong or incomplete; always check with a qualified clinician.

## How it works

```
Your PDF(s) in data/
   |  PyPDFLoader (one document per page)
   v
RecursiveCharacterTextSplitter (500-character chunks, 20 overlap)
   |  sentence-transformers/all-MiniLM-L6-v2 (384-dim embeddings, CPU)
   v
Vector store: FAISS (local, default) or Pinecone (cloud)
   |
   |   user question -> embed -> top-2 most similar chunks
   v
Prompt (context + question) -> LLaMA 2 7B chat -> answer
   |   LangChain chain, model served by Ollama (or CTransformers)
   v
Flask app (app.py) -> HTML/CSS/JS chat page (template/chat.html)
```

| Part | Technology | File |
|---|---|---|
| Orchestration | LangChain 0.3 | `src/chain.py` |
| PDF loading and chunking | PyPDFLoader, RecursiveCharacterTextSplitter | `src/helper.py` |
| Embeddings | sentence-transformers all-MiniLM-L6-v2 | `src/helper.py` |
| Vector store | FAISS or Pinecone | `src/vectorstore.py` |
| LLM | LLaMA 2 7B chat via Ollama (default) or CTransformers | `src/chain.py` |
| Web app | Flask + HTML/CSS/JS | `app.py`, `template/`, `static/` |
| Evaluation | RAGAS with a local judge model | `eval/ragas_eval.py` |

All settings live in `.env` (copy `.env.example`); nothing is hard-coded to one machine.

## Data

The PDF is **not included**. The original repo shipped a copyrighted medical encyclopedia, which has been removed. Put your own PDF (one you are allowed to use) in the `data/` folder. `data/` is in `.gitignore`, so it is never committed.

## Setup (Windows, PowerShell)

Requirements: Python 3.11 or 3.12, [Ollama](https://ollama.com), Git. A GPU helps Ollama but is not required.

**Quick way:** open PowerShell in the repo folder and run

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
```

It creates a `.venv` virtual environment, installs the packages, pulls the Ollama models, builds the vector store, runs a smoke test and the RAGAS evaluation, and saves a log in `logs\`.

**Step by step:**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env          # then edit .env if you want Pinecone
ollama pull llama2:7b-chat
python store_index.py           # PDF -> chunks -> embeddings -> vector store (run once)
python app.py                   # open http://127.0.0.1:8080
```

### Pinecone instead of FAISS (optional)

Set `VECTOR_STORE=pinecone` and add your own `PINECONE_API_KEY` in `.env`. `store_index.py` creates the index (`medical-chatbot`, 384 dimensions, cosine) if it does not exist. Chunk ids are derived from the chunk text, so running it twice overwrites rather than duplicates vectors.

### Original CTransformers backend (optional)

Set `LLM_BACKEND=ctransformers` and `CTRANSFORMERS_MODEL_PATH` to a local LLaMA 2 GGUF file, then `pip install ctransformers`. The project was first built this way with a GGML file; Ollama is now the default because CTransformers is no longer maintained and Ollama runs the same LLaMA 2 7B chat model on the GPU.

## Evaluation (RAGAS)

`eval/ragas_eval.py` asks the chatbot the 18 questions in `eval/questions.json` and scores every answer with three RAGAS metrics, using a local judge model through Ollama (`qwen2.5:7b`, fits in 8 GB VRAM; no paid API):

- **Faithfulness:** share of the answer's claims supported by the retrieved chunks (measures hallucination).
- **Answer relevancy:** how well the answer addresses the question.
- **Context precision (without reference):** whether the retrieved chunks are useful for the answer.

```powershell
ollama pull qwen2.5:7b
python eval\ragas_eval.py             # all questions
python eval\ragas_eval.py --limit 3   # quick test
```

Outputs: `eval/results/ragas_scores.csv` (per question), `eval/results/summary.json` (means, which vector store, which models). A question the judge could not score is counted as failed and left out of the mean, never treated as zero or one.

**Results (25 Dec 2026, local FAISS store, 18 questions, LLaMA 2 7B answers, Qwen 2.5 7B judge):**

| Faithfulness | Answer relevancy | Context precision |
|---|---|---|
| 0.769 | 0.870 | 0.583 |

These scores used the **local FAISS store**, not Pinecone. Details, timings and the commands that produced them are in [RESULTS_FOR_CV.md](RESULTS_FOR_CV.md).

## Project structure

```
app.py                 Flask web app
store_index.py         builds the vector store from data/*.pdf
src/config.py          settings from .env
src/helper.py          PDF loading, chunking, embeddings
src/vectorstore.py     FAISS / Pinecone
src/chain.py           retrieval + prompt + LLM
src/prompt.py          prompt template
template/, static/     chat page
eval/                  RAGAS evaluation (questions, script, results)
scripts/run_all.ps1    setup + test + evaluation in one go
scripts/smoke_test.py  checks that the app starts and answers
research/trials.ipynb  original experiments notebook
```

## Limitations

- Answers are only as good as the PDF; anything not in it is out of scope, and the prompt tells the model to say it does not know.
- Only the top 2 chunks of 500 characters are retrieved, so answers that need information spread across a long article can be incomplete.
- No conversation memory: every question is answered on its own.
- LLaMA 2 7B can still state things the context does not support; the faithfulness score measures how often.
- The RAGAS judge is a 7B local model, so scores are approximate and less reliable than with a large judge model. The questions have no reference answers, so context recall and answer correctness are not measured.
- No authentication or rate limiting; the app is meant to run on your own machine (it listens on 127.0.0.1 only).
