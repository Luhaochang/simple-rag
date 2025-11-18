from abc import ABC, abstractmethod
from typing import List
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, util


class Retrieval(ABC):
    """
    Abstract base class for retrieval methods.
    """
    @abstractmethod
    def retrieve(self, query: str, top_k: int = 5) -> List[str]:
        pass


class BM25Retrieval(Retrieval):
    """
    BM25 retrieval implementation.
    """
    def __init__(self, documents: List[str]):
        self.documents = documents
        self.tokenizer = lambda x: x.split()  # Simple tokenizer
        tokenized_docs = [self.tokenizer(doc) for doc in documents]
        self.bm25 = BM25Okapi(tokenized_docs)

    def retrieve(self, query: str, top_k: int = 5) -> List[str]:
        tokenized_query = self.tokenizer(query)
        scores = self.bm25.get_scores(tokenized_query)
        top_indices = np.argsort(scores)[-top_k:]
        return [self.documents[i] for i in top_indices]


class DenseRetrieval(Retrieval):
    """
    Dense retrieval using cosine similarity with sentence-transformers.
    """
    def __init__(self, documents: List[str], model_name: str = 'all-MiniLM-L6-v2'):
        self.documents = documents
        self.model = SentenceTransformer(model_name)
        self.embeddings = self.model.encode(documents, convert_to_tensor=True)

    def retrieve(self, query: str, top_k: int = 5) -> List[str]:
        query_embedding = self.model.encode(query, convert_to_tensor=True)
        cos_scores = util.cos_sim(query_embedding, self.embeddings)[0].cpu().numpy()
        top_indices = np.argsort(cos_scores)[-top_k:]
        return [self.documents[i] for i in top_indices]


class HybridRetrieval(Retrieval):
    """
    Hybrid retrieval combining BM25 and Dense (cosine similarity) using Reciprocal Rank Fusion (RRF).
    """
    def __init__(self, documents: List[str], bm25_weight: float = 0.5, dense_weight: float = 0.5,
                 model_name: str = 'all-MiniLM-L6-v2'):
        self.documents = documents
        self.bm25_retriever = BM25Retrieval(documents)
        self.dense_retriever = DenseRetrieval(documents, model_name)
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight

    def retrieve(self, query: str, top_k: int = 5) -> List[str]:
        # Retrieve more candidates to allow better fusion
        candidate_k = top_k * 2
        
        # Get ranked docs from BM25
        bm25_docs = self.bm25_retriever.retrieve(query, candidate_k)
        
        # Get ranked docs from Dense
        dense_docs = self.dense_retriever.retrieve(query, candidate_k)
        
        # Use RRF to fuse ranks
        def rrf_score(rank: int, k: int = 60) -> float:
            return 1.0 / (k + rank)
        
        doc_scores = {}
        
        # Score BM25 results
        for rank, doc in enumerate(bm25_docs, start=1):
            if doc not in doc_scores:
                doc_scores[doc] = 0
            doc_scores[doc] += self.bm25_weight * rrf_score(rank)
        
        # Score Dense results
        for rank, doc in enumerate(dense_docs, start=1):
            if doc not in doc_scores:
                doc_scores[doc] = 0
            doc_scores[doc] += self.dense_weight * rrf_score(rank)
        
        # Sort by fused scores descending
        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Return top_k documents
        return [doc for doc, score in sorted_docs[:top_k]]