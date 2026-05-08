"""
Embedding logic using HuggingFace nomic-embed model.
Converted from llama_index → langchain_huggingface + Chroma.
"""

from langchain_huggingface import HuggingFaceEmbeddings
from tqdm import tqdm

EMBED_MODEL_NAME = "nomic-ai/nomic-embed-text-v1.5"


def get_embedding_model(model_name: str = EMBED_MODEL_NAME) -> HuggingFaceEmbeddings:
    """Load and return a HuggingFace embedding model."""
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"trust_remote_code": True},
        encode_kwargs={"normalize_embeddings": True},
    )


def batch_iterate(lst: list, batch_size: int):
    """Yield successive batches from a list."""
    for i in range(0, len(lst), batch_size):
        yield lst[i : i + batch_size]


class EmbedData:
    """Handles embedding generation for a list of text contexts."""

    def __init__(
        self,
        embed_model_name: str = EMBED_MODEL_NAME,
        batch_size: int = 32,
    ):
        self.embed_model_name = embed_model_name
        self.batch_size = batch_size
        self.embed_model = get_embedding_model(embed_model_name)
        self.contexts: list[str] = []
        self.embeddings: list[list[float]] = []

    def embed(self, contexts: list[str]) -> None:
        """Embed all contexts in batches and store results."""
        self.contexts = contexts
        self.embeddings = []

        total_batches = max(1, len(contexts) // self.batch_size)
        for batch in tqdm(
            batch_iterate(contexts, self.batch_size),
            total=total_batches,
            desc="Embedding data in batches",
        ):
            batch_embeddings = self.embed_model.embed_documents(batch)
            self.embeddings.extend(batch_embeddings)
