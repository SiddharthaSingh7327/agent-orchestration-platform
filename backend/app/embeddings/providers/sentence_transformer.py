"""Sentence Transformers embedding provider.

The library is imported and the model loaded on first use. By default only
locally cached model files are used, so nothing is downloaded implicitly. A
prebuilt model object can be injected for offline testing.
"""

from typing import Any

from app.embeddings.base import BaseEmbeddingProvider, EmbeddingModelInfo
from app.embeddings.exceptions import EmbeddingModelError

SENTENCE_TRANSFORMER_PROVIDER = "sentence-transformers"
SENTENCE_TRANSFORMER_DEFAULT_MODEL = "all-MiniLM-L6-v2"


class SentenceTransformerProvider(BaseEmbeddingProvider):
    """Generates embeddings with a local SentenceTransformer model."""

    def __init__(
        self,
        model: str = SENTENCE_TRANSFORMER_DEFAULT_MODEL,
        batch_size: int = 32,
        device: str | None = None,
        allow_download: bool = False,
        encoder: Any | None = None,
    ) -> None:
        super().__init__(SENTENCE_TRANSFORMER_PROVIDER, model, batch_size)
        self._device = device or None
        self._allow_download = allow_download
        self._encoder = encoder
        self._prefix = ""

    def _build_encoder(self) -> Any:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingModelError(
                "sentence-transformers is not installed."
            ) from exc
        try:
            return SentenceTransformer(
                self.model,
                device=self._device,
                local_files_only=not self._allow_download,
                trust_remote_code=False,
            )
        except Exception as exc:  # noqa: BLE001 - normalized below
            raise EmbeddingModelError(
                "The embedding model could not be loaded. Download it with "
                "'python -m app.embeddings --download'."
            ) from exc

    def _load(self) -> EmbeddingModelInfo:
        if self._encoder is None:
            self._encoder = self._build_encoder()
        encoder = self._encoder

        # Newer releases renamed these accessors; support both.
        get_dim = getattr(encoder, "get_embedding_dimension", None) or getattr(
            encoder, "get_sentence_embedding_dimension"
        )
        get_len = getattr(encoder, "get_max_seq_length", None)
        # Use the model's effective limit. For all-MiniLM-L6-v2 this is 256,
        # although the tokenizer config allows 512.
        max_tokens = get_len() if get_len else encoder.max_seq_length

        # A model's default prompt also consumes part of the token budget.
        prompt_name = getattr(encoder, "default_prompt_name", None)
        prompts = getattr(encoder, "prompts", None) or {}
        self._prefix = prompts.get(prompt_name, "") if prompt_name else ""

        return EmbeddingModelInfo(
            dimension=int(get_dim() or 0), max_tokens=int(max_tokens or 0)
        )

    def _count_tokens(self, texts: list[str]) -> list[int]:
        encoded = self._encoder.tokenizer(
            [self._prefix + text for text in texts],
            add_special_tokens=True,
            truncation=False,
            verbose=False,
        )
        return [len(ids) for ids in encoded["input_ids"]]

    def _encode_batch(self, texts: list[str]) -> Any:
        return self._encoder.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
