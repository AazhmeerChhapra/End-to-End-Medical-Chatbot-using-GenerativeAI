"""Loading the PDF, splitting it into chunks, and the embedding model."""
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src import config


def load_pdf(data_dir=None):
    """Load every PDF in the data folder (one Document per page)."""
    data_dir = data_dir or config.DATA_DIR
    loader = DirectoryLoader(str(data_dir), glob="*.pdf", loader_cls=PyPDFLoader)
    return loader.load()


def text_split(documents):
    """Split pages into overlapping chunks small enough for the embedding model."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP)
    return splitter.split_documents(documents)


def download_embeddings():
    """all-MiniLM-L6-v2: 384-dimensional sentence embeddings, small enough to run on CPU."""
    return HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
