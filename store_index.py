"""Build the vector store: PDF -> chunks -> embeddings -> FAISS (local) or Pinecone. Run once before app.py."""
import time

from src import config
from src.helper import download_embeddings, load_pdf, text_split
from src.vectorstore import build_store

if __name__ == "__main__":
    pdfs = sorted(config.DATA_DIR.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDF found in {config.DATA_DIR}. Put your own medical PDF there (see README).")
    print("PDFs:", [p.name for p in pdfs])

    t0 = time.time()
    pages = load_pdf()
    chunks = text_split(pages)
    print(f"Pages: {len(pages)} | chunks: {len(chunks)} (size {config.CHUNK_SIZE}, overlap {config.CHUNK_OVERLAP})")

    build_store(chunks, download_embeddings())
    where = config.FAISS_DIR if config.VECTOR_STORE == "faiss" else f"Pinecone index '{config.PINECONE_INDEX}'"
    print(f"Stored {len(chunks)} chunks in {config.VECTOR_STORE} ({where}) in {time.time() - t0:.0f} s")
