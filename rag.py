"""RAG по лору мира: загрузка справочника, разбиение на фрагменты и гибридный поиск.

Фрагмент — это раздел Markdown вида ``## [id] Заголовок``. Поиск поддерживает
несколько режимов, чтобы их можно было сравнить в эксперименте:

* ``bm25``        — BM25 по словам без нормализации;
* ``bm25_stem``   — BM25 по словам с простым стеммингом русского языка;
* ``tfidf``       — TF-IDF по символьным n-граммам (устойчив к падежам и опечаткам);
* ``hybrid``      — слияние ``bm25_stem`` и ``tfidf`` методом Reciprocal Rank Fusion;
* ``dense``       — эмбеддинги OpenAI (нужен ``OPENAI_API_KEY``);
* ``hybrid_dense``— слияние ``bm25_stem``, ``tfidf`` и ``dense``.

Ретривер реализован как ``langchain_core.retrievers.BaseRetriever``, поэтому его
можно использовать в любых цепочках LangChain.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

LORE_DIR = Path(__file__).parent / "lore"
SECTION = re.compile(r"^## \[(?P<id>[\w-]+)\] (?P<title>.+)$", re.MULTILINE)
WORD = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)
SUFFIXES = sorted(
    """ями ами ого его ому ему ыми ими иями ться тся ешь ете ет ют ут ат ят ишь ит
    ая яя ое ее ые ие ой ей ий ый ом ем ах ях ов ев ам ям ую юю ия ья ью
    а я о е ы и у ю ь й""".split(),
    key=len,
    reverse=True,
)
STOPWORDS = set(
    """и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по
    только ее мне было вот от меня еще нет о из ему теперь когда даже ну вдруг ли если
    уже или ни быть был него до вас нибудь опять уж вам ведь там потом себя ничего ей
    может они тут где есть надо ней для мы тебя их чем была сам чтобы без будто чего раз
    тоже себе под будет ж тогда кто этот того потому этого какой совсем ним здесь этом
    один почти мой тем чтобы нее сейчас были куда зачем всех никогда можно при наконец
    два об другой хоть после над больше тот через эти нас про всего них какая много
    разве три эту моя впрочем хорошо свою этой перед иногда лучше чуть том нельзя такой
    им более всегда конечно всю между""".split()
)
MODES = ("bm25", "bm25_stem", "tfidf", "hybrid", "dense", "hybrid_dense")


def load_lore(directory: Path = LORE_DIR) -> list[Document]:
    """Разбить файлы справочника на фрагменты по заголовкам второго уровня."""
    documents = []
    for path in sorted(directory.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        matches = list(SECTION.finditer(text))
        for index, match in enumerate(matches):
            end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
            body = text[match.end():end].strip()
            documents.append(Document(
                page_content=f"{match['title']}. {body}",
                metadata={"id": match["id"], "title": match["title"], "source": path.name},
            ))
    return documents


def stem(token: str) -> str:
    """Очень простой стеммер: срезает самое длинное подходящее окончание."""
    for suffix in SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            return token[: -len(suffix)]
    return token


def tokenize(text: str, *, stemmed: bool) -> list[str]:
    tokens = [token.casefold().replace("ё", "е") for token in WORD.findall(text)]
    tokens = [token for token in tokens if token not in STOPWORDS]
    return [stem(token) for token in tokens] if stemmed else tokens


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion: объединить несколько ранжирований в одно."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, index in enumerate(ranking):
            scores[index] = scores.get(index, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)


class LoreIndex:
    """Индексы всех режимов поиска над одним набором фрагментов."""

    def __init__(self, documents: list[Document], embeddings: Any = None):
        self.documents = documents
        texts = [doc.page_content for doc in documents]
        self.bm25 = BM25Okapi([tokenize(text, stemmed=False) for text in texts])
        self.bm25_stem = BM25Okapi([tokenize(text, stemmed=True) for text in texts])
        self.tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.tfidf_matrix = self.tfidf.fit_transform([text.casefold() for text in texts])
        self.embeddings = embeddings
        self.dense_matrix = None
        if embeddings is not None:
            self.dense_matrix = normalize(np.array(embeddings.embed_documents(texts)))

    def rank(self, query: str, mode: str) -> list[int]:
        if mode == "bm25":
            return argsort(self.bm25.get_scores(tokenize(query, stemmed=False)))
        if mode == "bm25_stem":
            return argsort(self.bm25_stem.get_scores(tokenize(query, stemmed=True)))
        if mode == "tfidf":
            vector = self.tfidf.transform([query.casefold()])
            return argsort((self.tfidf_matrix @ vector.T).toarray().ravel())
        if mode == "dense":
            if self.dense_matrix is None:
                raise ValueError("Режим dense требует эмбеддингов (OPENAI_API_KEY).")
            query_vector = normalize(np.array([self.embeddings.embed_query(query)]))[0]
            return argsort(self.dense_matrix @ query_vector)
        if mode == "hybrid":
            return rrf([self.rank(query, "bm25_stem"), self.rank(query, "tfidf")])
        if mode == "hybrid_dense":
            return rrf([self.rank(query, m) for m in ("bm25_stem", "tfidf", "dense")])
        raise ValueError(f"Неизвестный режим поиска: {mode}")


def argsort(scores) -> list[int]:
    return [int(i) for i in np.argsort(-np.asarray(scores), kind="stable")]


def normalize(matrix: np.ndarray) -> np.ndarray:
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


class LoreRetriever(BaseRetriever):
    """Ретривер LangChain поверх ``LoreIndex``."""

    index: Any
    mode: str = "hybrid"
    k: int = 3

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        ranking = self.index.rank(query, self.mode)[: self.k]
        return [self.index.documents[i] for i in ranking]


@lru_cache(maxsize=None)
def default_index(with_dense: bool = False) -> LoreIndex:
    embeddings = None
    if with_dense:
        from langchain_openai import OpenAIEmbeddings

        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    return LoreIndex(load_lore(), embeddings)


def make_retriever(mode: str = "hybrid", k: int = 3) -> LoreRetriever:
    return LoreRetriever(index=default_index(mode in {"dense", "hybrid_dense"}), mode=mode, k=k)


if __name__ == "__main__":
    import sys

    query = " ".join(sys.argv[1:]) or "можно ли улететь с моста"
    for doc in make_retriever().invoke(query):
        print(f"[{doc.metadata['id']}] {doc.page_content[:100]}…")
