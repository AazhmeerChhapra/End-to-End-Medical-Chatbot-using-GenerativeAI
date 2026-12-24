"""Vector store: local FAISS (default, no account needed) or Pinecone (cloud, needs PINECONE_API_KEY)."""
import hashlib

from src import config

EMBEDDING_DIM = 384  # all-MiniLM-L6-v2


def _chunk_id(doc, i):
    """Same chunk -> same id, so re-running store_index.py with Pinecone overwrites instead of duplicating."""
    src = f"{doc.metadata.get('source', '')}|{doc.metadata.get('page', '')}|{i}|{doc.page_content}"
    return hashlib.sha1(src.encode("utf-8")).hexdigest()


def _pinecone_index(create=False):
    from pinecone import Pinecone, ServerlessSpec

    if not config.PINECONE_API_KEY:
        raise RuntimeError("VECTOR_STORE=pinecone but PINECONE_API_KEY is empty. Put it in .env, or set VECTOR_STORE=faiss.")
    pc = Pinecone(api_key=config.PINECONE_API_KEY)
    if config.PINECONE_INDEX not in pc.list_indexes().names():
        if not create:
            raise RuntimeError(f"Pinecone index '{config.PINECONE_INDEX}' does not exist. Run store_index.py first.")
        pc.create_index(name=config.PINECONE_INDEX, dimension=EMBEDDING_DIM, metric="cosine",
                        spec=ServerlessSpec(cloud="aws", region="us-east-1"))
    return pc.Index(config.PINECONE_INDEX)


def build_store(chunks, embeddings):
    """Embed all chunks and save them in the configured store."""
    ids = [_chunk_id(c, i) for i, c in enumerate(chunks)]
    if config.VECTOR_STORE == "pinecone":
        from langchain_pinecone import PineconeVectorStore

        store = PineconeVectorStore(index=_pinecone_index(create=True), embedding=embeddings)
        store.add_documents(documents=chunks, ids=ids)
        return store
    if config.VECTOR_STORE == "faiss":
        from langchain_community.vectorstores import FAISS

        store = FAISS.from_documents(chunks, embeddings, ids=ids)
        config.FAISS_DIR.mkdir(parents=True, exist_ok=True)
        store.save_local(str(config.FAISS_DIR))
        return store
    raise ValueError(f"Unknown VECTOR_STORE '{config.VECTOR_STORE}' (use faiss or pinecone)")


def load_store(embeddings):
    """Open the existing store built by store_index.py."""
    if config.VECTOR_STORE == "pinecone":
        from langchain_pinecone import PineconeVectorStore

        return PineconeVectorStore(index=_pinecone_index(), embedding=embeddings)
    if config.VECTOR_STORE == "faiss":
        from langchain_community.vectorstores import FAISS

        if not (config.FAISS_DIR / "index.faiss").exists():
            raise RuntimeError(f"No FAISS index in {config.FAISS_DIR}. Run: python store_index.py")
        # the index is a file we created ourselves, so loading it is safe
        return FAISS.load_local(str(config.FAISS_DIR), embeddings, allow_dangerous_deserialization=True)
    raise ValueError(f"Unknown VECTOR_STORE '{config.VECTOR_STORE}' (use faiss or pinecone)")
