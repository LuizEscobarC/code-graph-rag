"""Port that every embedder adapter implements."""

from abc import abstractmethod
from collections.abc import Sequence

from code_graph_rag.embedding.domain.model import Embedding, EmbeddingModelId
from code_graph_rag.shared_kernel import Port


class EmbeddingPort(Port):
    """Turns text into embeddings of one fixed model.

    Mirrors ``embed`` / ``embedBatch`` of ai-first ``RemoteGpuEmbeddingService``.
    Adapters (local model, OpenAI-compatible HTTP, Ollama, fakes) live in
    ``infrastructure`` and are bound to this port in ``composition``.
    """

    @property
    @abstractmethod
    def model_id(self) -> EmbeddingModelId:
        """Identity of the embedding space this adapter produces."""

    @property
    def dimension(self) -> int:
        """Dimension of every vector this adapter returns."""
        return self.model_id.dimension

    @abstractmethod
    def embed(self, text: str) -> Embedding:
        """Embed one text."""

    @abstractmethod
    def embed_batch(self, texts: Sequence[str]) -> list[Embedding]:
        """Embed many texts, returning one embedding per text, in order."""
