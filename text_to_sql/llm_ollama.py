from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.core import Settings

from .config import AppSettings


def configure_llm_and_embeddings(settings: AppSettings) -> None:
    """
    Configure global LlamaIndex Settings:
      - Ollama as LLM (qwen2.5-coder or whatever you set)
      - Ollama embeddings (nomic-embed-text) for table retrieval
    """
    llm = Ollama(
        model=settings.ollama_model_name,
        base_url=settings.ollama_base_url,
        request_timeout=120.0,
    )

    embed_model = OllamaEmbedding(
        model_name="nomic-embed-text",
        base_url=settings.ollama_base_url,
        request_timeout=120.0,
    )

    Settings.llm = llm
    Settings.embed_model = embed_model


def get_llm(settings: AppSettings) -> Ollama:
    """
    Return a new LLM instance (in case you don't want global Settings).
    """
    return Ollama(
        model=settings.ollama_model_name,
        base_url=settings.ollama_base_url,
        request_timeout=120.0,
    )
