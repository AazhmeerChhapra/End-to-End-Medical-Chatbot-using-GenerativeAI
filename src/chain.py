"""The RAG chain: retrieve the top-k chunks, put them in the prompt, ask the LLM."""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

from src import config
from src.helper import download_embeddings
from src.prompt import prompt_template
from src.vectorstore import load_store


def load_llm():
    if config.LLM_BACKEND == "ollama":
        from langchain_ollama import OllamaLLM

        return OllamaLLM(model=config.OLLAMA_MODEL, base_url=config.OLLAMA_BASE_URL,
                         temperature=config.TEMPERATURE, num_predict=config.MAX_NEW_TOKENS)
    if config.LLM_BACKEND == "ctransformers":
        # Original backend. Needs: pip install ctransformers, and a local GGUF model file.
        from langchain_community.llms import CTransformers

        return CTransformers(model=config.CTRANSFORMERS_MODEL_PATH, model_type="llama",
                             config={"max_new_tokens": config.MAX_NEW_TOKENS, "temperature": config.TEMPERATURE})
    raise ValueError(f"Unknown LLM_BACKEND '{config.LLM_BACKEND}' (use ollama or ctransformers)")


class MedicalQA:
    def __init__(self, embeddings=None):
        self.embeddings = embeddings or download_embeddings()
        self.retriever = load_store(self.embeddings).as_retriever(search_kwargs={"k": config.TOP_K})
        prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
        self.answer_chain = prompt | load_llm() | StrOutputParser()

    def ask(self, question):
        """Returns the answer and the retrieved context chunks (the evaluation needs both)."""
        docs = self.retriever.invoke(question)
        contexts = [d.page_content for d in docs]
        answer = self.answer_chain.invoke({"context": "\n\n".join(contexts), "question": question})
        return {"answer": answer.strip(), "contexts": contexts}
