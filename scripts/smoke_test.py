"""Check that the chatbot starts and answers one question, through the chain and through the Flask route."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

t0 = time.time()
import app  # loads embeddings, vector store and LLM exactly as the web app does

print(f"App loaded in {time.time() - t0:.1f} s")
question = "What are the symptoms of asthma?"

t1 = time.time()
result = app.qa.ask(question)
print(f"\nQuestion: {question}\nAnswer ({time.time() - t1:.1f} s): {result['answer']}")
print(f"Retrieved {len(result['contexts'])} chunks; first one starts: {result['contexts'][0][:150]!r}")

client = app.app.test_client()
page = client.get("/")
reply = client.post("/get", data={"msg": "What causes acne?"})
print(f"\nGET /      -> HTTP {page.status_code}")
print(f"POST /get  -> HTTP {reply.status_code}, {len(reply.data)} bytes: {reply.data.decode()[:200]!r}")
ok = page.status_code == 200 and reply.status_code == 200 and len(reply.data) > 0
print("\nSMOKE TEST", "PASSED" if ok else "FAILED")
raise SystemExit(0 if ok else 1)
