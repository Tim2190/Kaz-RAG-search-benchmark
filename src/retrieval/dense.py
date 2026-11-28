"""
Dense-поиск (по смыслу) на эмбеддингах. Единый интерфейс под разные
мультиязычные модели: IBM Granite, Google LaBSE, multilingual-e5.

Поиск = косинусная близость (нормируем векторы, считаем скалярное
произведение). Энкодер инъектируется — поэтому логика поиска тестируется
без скачивания моделей (мок-энкодер).

ВАЖНО про префиксы: модели семейства e5 требуют префиксы
"query: " / "passage: " для запроса и документа — без них качество падает.
Для LaBSE/Granite префиксы пустые. Их задаёт run_dense по пресету модели.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


class DenseIndex:
    def __init__(
        self,
        model_name: Optional[str] = None,
        encoder=None,
        batch_size: int = 64,
        device: Optional[str] = None,
        query_prefix: str = "",
        doc_prefix: str = "",
        max_seq_len: Optional[int] = 512,
        # Task-based encoding (e.g. Jina v3): passes task= to encode() instead
        # of concatenating a string prefix. When set, prefix params are ignored.
        query_task: Optional[str] = None,
        doc_task: Optional[str] = None,
        trust_remote_code: bool = False,
        # Named prompts stored in the model's sentence-transformers config
        # (e.g. EmbeddingGemma: "query" / "document"). Passed as prompt_name=
        # to encode(); when set, the matching string prefix is ignored.
        query_prompt_name: Optional[str] = None,
        doc_prompt_name: Optional[str] = None,
    ) -> None:
        self.model_name = model_name
        self._encoder = encoder
        self.batch_size = batch_size
        self.device = device
        self.query_prefix = query_prefix
        self.doc_prefix = doc_prefix
        self.max_seq_len = max_seq_len
        self.query_task = query_task
        self.doc_task = doc_task
        self.trust_remote_code = trust_remote_code
        self.query_prompt_name = query_prompt_name
        self.doc_prompt_name = doc_prompt_name
        self.doc_ids: List[str] = []
        self.matrix: Optional[np.ndarray] = None

    # ---------- энкодер ----------

    def _uses_task_encoding(self) -> bool:
        """Jina v3-style: модель отдаёт собственный encode(task=) на кастомном
        AutoModel и НЕ должна грузиться через SentenceTransformer (ломается на
        части версий transformers — TypeError в dot_natural_key). Всё остальное —
        включая trust_remote_code-модели на СТРОКОВЫХ префиксах (напр. Nomic) —
        грузится обычным путём SentenceTransformer."""
        return self.query_task is not None or self.doc_task is not None

    def _get_encoder(self):
        if self._encoder is None:
            if self._uses_task_encoding():
                # AutoModel path (Jina v3): кастомный код модели + encode(task=).
                import torch
                from transformers import AutoModel
                model = AutoModel.from_pretrained(
                    self.model_name, trust_remote_code=True)
                if self.device:
                    model = model.to(self.device)
                elif torch.cuda.is_available():
                    model = model.cuda()
                self._encoder = model
            else:
                from sentence_transformers import SentenceTransformer
                # trust_remote_code нужен моделям с кастомным кодом, которые при
                # этом совместимы с ST API (напр. Nomic v1.5).
                self._encoder = SentenceTransformer(
                    self.model_name, device=self.device,
                    trust_remote_code=self.trust_remote_code)
                # Ограничиваем длину контекста: ModernBERT-модели (Granite R2)
                # поддерживают 8192 токена и без лимита строят attention O(n²) на
                # 55+ ГБ -> OOM на 14 ГБ GPU. 512 совпадает с e5 (сравнимость).
                if self.max_seq_len is not None:
                    self._encoder.max_seq_length = self.max_seq_len
        return self._encoder

    def _encode(self, texts: Sequence[str], show_progress: bool = False,
                task: Optional[str] = None,
                prompt_name: Optional[str] = None) -> np.ndarray:
        enc = self._get_encoder()
        if self._uses_task_encoding():
            # AutoModel path (Jina v3): encode() accepts task= and max_length=,
            # already returns L2-normalised embeddings.
            kwargs: dict = dict(batch_size=self.batch_size,
                                show_progress_bar=show_progress)
            if task is not None:
                kwargs["task"] = task
            if self.max_seq_len is not None:
                kwargs["max_length"] = self.max_seq_len
            emb = enc.encode(list(texts), **kwargs)
        else:
            kwargs = dict(batch_size=self.batch_size, show_progress_bar=show_progress)
            if task is not None:
                kwargs["task"] = task
            if prompt_name is not None:
                kwargs["prompt_name"] = prompt_name
            emb = enc.encode(list(texts), **kwargs)
        emb = np.asarray(emb, dtype=np.float32)
        # L2-нормировка строк -> косинус = скалярное произведение
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return emb / norms

    # ---------- индексация/поиск ----------

    def index(self, documents: Sequence[Tuple[str, str]], show_progress: bool = True) -> "DenseIndex":
        self.doc_ids = [doc_id for doc_id, _ in documents]
        if self.doc_task is not None:
            texts = [text for _, text in documents]
            self.matrix = self._encode(texts, show_progress=show_progress, task=self.doc_task)
        elif self.doc_prompt_name is not None:
            texts = [text for _, text in documents]
            self.matrix = self._encode(texts, show_progress=show_progress,
                                       prompt_name=self.doc_prompt_name)
        else:
            texts = [self.doc_prefix + text for _, text in documents]
            self.matrix = self._encode(texts, show_progress=show_progress)
        return self

    def set_embeddings(self, doc_ids: List[str], matrix: np.ndarray) -> "DenseIndex":
        """Загрузить заранее посчитанные эмбеддинги (из кэша)."""
        self.doc_ids = list(doc_ids)
        self.matrix = np.asarray(matrix, dtype=np.float32)
        return self

    def search(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        if self.matrix is None:
            raise RuntimeError("Индекс пуст: вызовите index() или set_embeddings().")
        if self.query_task is not None:
            q = self._encode([query], task=self.query_task)[0]
        elif self.query_prompt_name is not None:
            q = self._encode([query], prompt_name=self.query_prompt_name)[0]
        else:
            q = self._encode([self.query_prefix + query])[0]
        scores = self.matrix @ q
        k = min(top_k, len(self.doc_ids))
        top = np.argpartition(-scores, range(k))[:k]
        top = top[np.argsort(-scores[top])]
        return [(self.doc_ids[i], float(scores[i])) for i in top]

    def run(self, queries: Dict[str, str], top_k: int = 10) -> Dict[str, List[str]]:
        return {qid: [doc_id for doc_id, _ in self.search(text, top_k)]
                for qid, text in queries.items()}
