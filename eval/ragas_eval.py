"""RAGAS evaluation with a local judge model (Ollama), no paid API.

Step 1: ask the chatbot every question in eval/questions.json and keep its answer and retrieved chunks.
Step 2: a local judge model scores each answer with three RAGAS metrics:
  - faithfulness: are the answer's claims supported by the retrieved chunks? (catches hallucination)
  - answer relevancy: does the answer address the question?
  - context precision (without reference): are the retrieved chunks useful for answering?
Results: eval/results/ragas_scores.csv (one row per question) and eval/results/summary.json.

Usage:  python eval/ragas_eval.py            (uses .env settings)
        python eval/ragas_eval.py --limit 3  (quick test on 3 questions)
"""
import argparse
import json
import math
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # no usage telemetry

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
from langchain_ollama import ChatOllama
from ragas import EvaluationDataset, RunConfig, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness, LLMContextPrecisionWithoutReference, ResponseRelevancy

from src import config
from src.chain import MedicalQA

OUT = ROOT / "eval" / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions")
    ap.add_argument("--judge", default=config.JUDGE_MODEL, help="Ollama model used as the judge")
    ap.add_argument("--reuse-answers", action="store_true", help="score the saved answers.json again, no new answers")
    args = ap.parse_args()

    questions = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))[: args.limit]
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{len(questions)} questions | store={config.VECTOR_STORE} | answer model={config.OLLAMA_MODEL} "
          f"({config.LLM_BACKEND}) | judge={args.judge} | top_k={config.TOP_K}")

    # Step 1: answers from the chatbot (saved, so a failed scoring run can be repeated with --reuse-answers)
    answers_path = OUT / "answers.json"
    qa = MedicalQA()
    t0 = time.time()
    if args.reuse_answers and answers_path.exists():
        rows = json.loads(answers_path.read_text(encoding="utf-8"))[: args.limit]
        print(f"Reusing {len(rows)} saved answers from {answers_path}")
    else:
        rows = []
        for i, q in enumerate(questions, 1):
            r = qa.ask(q)
            rows.append({"user_input": q, "response": r["answer"], "retrieved_contexts": r["contexts"]})
            print(f"[{i}/{len(questions)}] answered: {q}")
        answers_path.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    answer_secs = time.time() - t0

    # Step 2: scoring with the local judge (temperature 0, one job at a time to fit in 8 GB VRAM)
    judge = LangchainLLMWrapper(ChatOllama(model=args.judge, base_url=config.OLLAMA_BASE_URL,
                                           temperature=0, num_ctx=8192, format="json"))
    emb = LangchainEmbeddingsWrapper(qa.embeddings)
    metrics = [Faithfulness(), ResponseRelevancy(), LLMContextPrecisionWithoutReference()]
    t1 = time.time()
    result = evaluate(EvaluationDataset.from_list(rows), metrics=metrics, llm=judge, embeddings=emb,
                      run_config=RunConfig(timeout=900, max_workers=1, max_retries=3))
    judge_secs = time.time() - t1

    df = result.to_pandas()
    df["retrieved_contexts"] = df["retrieved_contexts"].apply(lambda c: " ||| ".join(c))
    df.to_csv(OUT / "ragas_scores.csv", index=False, encoding="utf-8")

    cols = {"faithfulness": "faithfulness", "answer_relevancy": "answer_relevancy",
            "context_precision": "llm_context_precision_without_reference"}
    summary = {"date": datetime.now().isoformat(timespec="seconds"), "questions": len(rows),
               "vector_store": config.VECTOR_STORE, "llm_backend": config.LLM_BACKEND,
               "answer_model": config.OLLAMA_MODEL, "judge_model": args.judge,
               "embedding_model": config.EMBEDDING_MODEL, "top_k": config.TOP_K,
               "answer_seconds": round(answer_secs), "judge_seconds": round(judge_secs),
               "python": platform.python_version(), "scores": {}}
    print("\nRAGAS RESULTS")
    for name, col in cols.items():
        vals = [v for v in df[col].tolist() if v is not None and not (isinstance(v, float) and math.isnan(v))]
        failed = len(df) - len(vals)   # NaN = the judge's output could not be parsed for that question
        mean = round(sum(vals) / len(vals), 3) if vals else None
        summary["scores"][name] = {"mean": mean, "scored": len(vals), "failed": failed}
        print(f"  {name:<18} mean {mean}  (scored {len(vals)}/{len(df)}, failed {failed})")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"\nSaved {OUT / 'ragas_scores.csv'} and {OUT / 'summary.json'}")


if __name__ == "__main__":
    main()
