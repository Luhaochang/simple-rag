import os
import json
from datetime import datetime
from abc import ABC, abstractmethod
from typing import List
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, util
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

# 设置本地模型路径
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models", "models--sentence-transformers--all-MiniLM-L6-v2", "snapshots", "c9745ed1d9f207416be6d2e6f8de32d1f16199bf")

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
        self.metadata = None
        self.tokenizer = lambda x: x.split()  # Simple tokenizer
        tokenized_docs = [self.tokenizer(doc) for doc in documents]
        self.bm25 = BM25Okapi(tokenized_docs)
        

    def retrieve(self, query: str, top_k: int = 5) -> List[str]:
        print("=== BM25检索过程调试信息 ===")
        print(f"检索查询: {query}")
        
        # 分词查询
        tokenized_query = self.tokenizer(query)
        print(f"查询分词结果: {' '.join(tokenized_query)}")
        print(f"查询词数: {len(tokenized_query)}")
        scores = self.bm25.get_scores(tokenized_query)
        
        # 保存检索过程信息
        debug_info = {
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "tokenized_query": tokenized_query,
            "total_documents": len(self.documents),
            "retrieval_top_k": top_k,
            "all_scores": scores.tolist(),
            "score_statistics": {
                "min": float(np.min(scores)),
                "max": float(np.max(scores)),
            }
        }
        
        # 找出分数最高的文档索引（从高到低排序）
        top_n = np.argsort(scores)[::-1][:top_k] 
        
        # 构建检索结果详情
        retrieval_results = []
        for rank, idx in enumerate(top_n):
            # 获取文档内容并进行分词
            doc_content = self.documents[idx]
            tokenized_doc = self.tokenizer(doc_content)
            
            # 统计文档分词后的信息
            doc_token_info = {
                "total_tokens": len(tokenized_doc),
                "unique_tokens": len(set(tokenized_doc)),
                "token_length_distribution": {
                    "min": min(len(token) for token in tokenized_doc) if tokenized_doc else 0,
                    "max": max(len(token) for token in tokenized_doc) if tokenized_doc else 0,
                }
            }
            
            # 计算查询词和文档的重叠词
            overlapping_tokens = list(set(tokenized_query) & set(tokenized_doc))
            
            result = {
                "rank": rank + 1,
                "document_index": int(idx),
                "bm25_score": float(scores[idx]),
                "document_content": doc_content,
                "tokenized_document": tokenized_doc,  # 添加文档分词结果
                "document_token_info": doc_token_info,
                "query_document_overlap": overlapping_tokens,
                "metadata": self.metadata[idx] if self.metadata else None
            }
            retrieval_results.append(result)
            
            print(f"\n排名 {rank+1} (文档索引 {idx}):")
            print(f"  BM25分数: {float(scores[idx])}")
            print(f"  内容: {doc_content[:100]}...")
            # 添加分词结果调试信息
            print(f"  文档分词数: {len(tokenized_doc)}")
            print(f"  唯一词数: {len(set(tokenized_doc))}")
            print(f"  查询词与文档重叠词: {overlapping_tokens}")
            print(f"  文档前10个分词: {tokenized_doc[:10]}..." if len(tokenized_doc) > 10 else f"  文档分词: {tokenized_doc}")
        
        debug_info["retrieval_results"] = retrieval_results
        
        # 获取结果
        documents = [self.documents[i] for i in top_n]
        
        # 保存调试信息到文件
        os.makedirs("debug_logs", exist_ok=True)
        with open(f"debug_logs/bm25_retrieval_debug_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json", "w", encoding="utf-8") as f:
            json.dump(debug_info, f, ensure_ascii=False, indent=2)
        print(f"\n详细检索过程已保存到: debug_logs/bm25_retrieval_debug_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        
        return documents


class DenseRetrieval(Retrieval):
    """
    Dense retrieval using cosine similarity with ChromaDB.
    """
    def __init__(self, documents: List[str], model_name: str = 'all-MiniLM-L6-v2', model_path: str = None):
        self.documents = documents
        self.metadata = None
        # 使用本地模型路径如果提供，否则使用模型名称
        ef = SentenceTransformerEmbeddingFunction(model_name=model_path if model_path else model_name)#model_name_or_path
        
        self.client = chromadb.PersistentClient(path="./chroma_db")
        self.collection = self.client.get_or_create_collection(name="rag_docs", embedding_function=ef)
        
        # 如果 collection 为空，添加文档（Chroma 自动嵌入）
        if self.collection.count() == 0:
            ids = [f"doc_{i}" for i in range(len(documents))]
            self.collection.add(ids=ids, documents=documents)
            print(f"Indexed {len(documents)} documents to Chroma collection")
        
        # 创建调试信息并保存到文件
        self._save_embeddings_debug()
    
    def _save_embeddings_debug(self):
        """将文档向量化的详细信息保存到调试文件，包含向量数据库中的所有数据项"""
        # 获取集合的完整元数据信息
        collection_metadata = self.collection.metadata or {}
        
        debug_info = {
            "timestamp": datetime.now().isoformat(),
            "collection_info": {
                "name": self.collection.name,
                "count": self.collection.count(),
                "metadata": collection_metadata,
                "embedding_function": str(self.collection._embedding_function.__class__.__name__)
            },
            "vector_database_structure": {
                "storage_path": "./chroma_db",
                "client_type": "PersistentClient"
            },
            "database_entries": []
        }
        
        # 从 Chroma 获取所有可能的数据项，包括ids、embeddings、documents和metadatas
        results = self.collection.get(include=['embeddings', 'documents', 'metadatas'])
        
        print(f"=== 向量数据库完整数据结构分析 ===")
        print(f"集合名称: {self.collection.name}")
        print(f"总文档数: {len(results['ids'])}")
        print(f"可用数据字段: {list(results.keys())}")
        
        # 添加调试打印来确认 embeddings 类型
        embeddings = results.get('embeddings', [])
        print(f"embeddings 类型: {type(embeddings)}")
        print(f"embeddings 长度: {len(embeddings)}")
        if len(embeddings) > 0:
            print(f"embeddings 第一个元素类型: {type(embeddings[0])}")
        
        # 处理每个文档的完整信息
        for i in range(len(results['ids'])):
            embedding_values = results['embeddings'][i]
            # 始终确保转换为标准Python list以支持JSON序列化
            if isinstance(embedding_values, np.ndarray):
                embedding_values = embedding_values.tolist()
            elif not isinstance(embedding_values, list):
                embedding_values = list(embedding_values)  # 安全转换如果它是其他可迭代类型
            
            # 构建完整的数据库条目信息
            entry = {
                "id": results['ids'][i],
                "document": results['documents'][i],
                "embedding": embedding_values,  # 保存完整的embedding向量，确保为list
                "embedding_info": {
                    "dimension": len(embedding_values),
                    "norm": float(np.linalg.norm(np.array(embedding_values))),
                    "first_10_values": embedding_values[:10],
                    "last_10_values": embedding_values[-10:]
                }
            }
            
            # 添加元数据信息（如果存在）
            if 'metadatas' in results and results['metadatas'][i] is not None:
                entry["metadata"] = results['metadatas'][i]
            else:
                entry["metadata"] = None
                
            debug_info["database_entries"].append(entry)
            
            # 控制台输出进度信息
            if i % 5 == 0 or i == len(results['ids']) - 1:
                print(f"已处理数据库条目 {i+1}/{len(results['ids'])}")
                print(f"  条目ID: {results['ids'][i]}")
                print(f"  向量维度: {len(embedding_values)}")
                print(f"  元数据: {'存在' if ('metadatas' in results and results['metadatas'][i] is not None) else '无'}")
        
        # 创建一个专门的向量数据库结构调试文件
        os.makedirs("debug_logs", exist_ok=True)
        log_filename = f"debug_logs/vector_db_full_structure_debug_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        # 保存完整版本：包含所有数据，包括完整向量（注意：如果文档数量很大，文件可能非常大）
        with open(log_filename, "w", encoding="utf-8") as f:
            json.dump(debug_info, f, ensure_ascii=False, indent=2)
        
        # 精简版本：包含向量数据库的完整结构但不包含完整向量
        simplified_debug_info = debug_info.copy()
        for entry in simplified_debug_info["database_entries"]:
            # 移除完整向量，只保留统计信息
            entry.pop("embedding", None)
            entry["embedding_info"].pop("first_10_values", None)
            entry["embedding_info"].pop("last_10_values", None)
        
        simplified_log_filename = f"debug_logs/vector_db_structure_simplified_debug_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(simplified_log_filename, "w", encoding="utf-8") as f:
            json.dump(simplified_debug_info, f, ensure_ascii=False, indent=2)
        
        # 移除旧的legacy格式，专注于新的完整结构文件
        print(f"\n=== 向量数据库调试信息已保存 ===")
        print(f"1. 完整数据库结构（包含完整向量）: {log_filename}")
        print(f"2. 精简数据库结构（无完整向量）: {simplified_log_filename}")
        print(f"总文档数: {debug_info['collection_info']['count']}")
        print(f"向量维度: {len(results.get('embeddings', [])[0]) if len(results.get('embeddings', [])) > 0 else 'unknown'}")
        print(f"数据库存储路径: {debug_info['vector_database_structure']['storage_path']}")
        

    def retrieve(self, query: str, top_k: int = 5) -> List[str]:
        print("=== Dense检索过程调试信息 ===")
        print(f"检索查询: {query}")
        
        # 保存检索过程信息
        debug_info = {
            "timestamp": datetime.now().isoformat(),
            "query": query,
        }
        
        # 计算查询嵌入（使用 collection 的 ef）
        query_embedding = self.collection._embedding_function([query])[0]
        # 确保query_embedding是list以支持JSON序列化（如果需要）
        if isinstance(query_embedding, np.ndarray):
            query_embedding = query_embedding.tolist()
        query_embedding_np = np.array(query_embedding)  # 用于norm计算
        
        # 在调试信息中添加查询向量
        debug_info["query_embedding"] = {
            "dimension": query_embedding_np.shape[0],
            "full_embedding": query_embedding,  # 已经是list
            "norm": float(np.linalg.norm(query_embedding_np))
        }
        
        # Chroma 查询
        results = self.collection.query(query_texts=[query], n_results=top_k)
        
        debug_info.update({
            "total_documents": self.collection.count(),
            "retrieval_top_k": top_k,
            "all_scores": results['distances'][0],  # distances 是分数
            "score_statistics": {
                "min": min(results['distances'][0]),
                "max": max(results['distances'][0]),
            }
        })
        
        # 构建检索结果详情
        retrieval_results = []
        for rank, (doc, score) in enumerate(zip(results['documents'][0], results['distances'][0]), start=1):
            idx = int(results['ids'][0][rank-1].split('_')[1])  # 从 id 提取 index
            result = {
                "rank": rank,
                "document_index": idx,
                "cosine_score": score,  # Chroma 默认 cosine distance (0-2, 越小越相似)
                "document_content": doc,
                "metadata": self.metadata[idx] if self.metadata else None
            }
            retrieval_results.append(result)
            print(f"\n排名 {rank} (文档索引 {idx}):")
            print(f"  余弦相似度分数: {score}")
            print(f"  内容: {doc[:100]}...")
        
        debug_info["retrieval_results"] = retrieval_results
        
        # 保存调试信息到文件
        os.makedirs("debug_logs", exist_ok=True)
        with open(f"debug_logs/dense_retrieval_debug_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json", "w", encoding="utf-8") as f:
            json.dump(debug_info, f, ensure_ascii=False, indent=2)
        print(f"\n详细检索过程已保存到: debug_logs/dense_retrieval_debug_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        
        return results['documents'][0]


class HybridRetrieval(Retrieval):
    """
    Hybrid retrieval combining BM25 and Dense (cosine similarity) using Reciprocal Rank Fusion (RRF).
    """
    def __init__(self, documents: List[str], bm25_weight: float = 0.5, dense_weight: float = 0.5,
                 model_name: str = 'all-MiniLM-L6-v2', model_path: str = None):
        self.documents = documents
        self.metadata = None
        self.bm25_retriever = BM25Retrieval(documents)
        self.dense_retriever = DenseRetrieval(documents, model_name, model_path)
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight

    def retrieve(self, query: str, top_k: int = 5) -> List[str]:
        print("=== Hybrid检索过程调试信息 ===")
        print(f"检索查询: {query}")
        print(f"BM25权重: {self.bm25_weight}, Dense权重: {self.dense_weight}")
        
        # Retrieve more candidates to allow better fusion
        candidate_k = top_k * 2
        print(f"候选文档数量: {candidate_k}")
        
        # 调用BM25Retrieval的retrieve方法获取结果和调试信息
        print("\n[执行BM25检索]")
        bm25_docs = self.bm25_retriever.retrieve(query, candidate_k)
        
        # 调用DenseRetrieval的retrieve方法获取结果和调试信息
        print("\n[执行Dense检索]")
        dense_docs = self.dense_retriever.retrieve(query, candidate_k)
        
        # 获取原始分数用于调试显示
        # BM25分数
        tokenized_query = self.bm25_retriever.tokenizer(query)
        bm25_scores = self.bm25_retriever.bm25.get_scores(tokenized_query)
        bm25_top_indices = [self.documents.index(doc) for doc in bm25_docs]
        
        # Dense分数（从 Chroma results['distances']，但 Chroma distances 是 1 - similarity，需转换 if needed；这里假设使用）
        # 注意：Chroma 默认返回 distances (cosine: 0=perfect, 2=opposite)，但 RRF 只用 rank，不用 raw score
        # 为 debug，假设 dense_scores 用 1 - distance 转换为 similarity
        dense_results = self.dense_retriever.collection.query(query_texts=[query], n_results=candidate_k)
        dense_scores = [1 - d for d in dense_results['distances'][0]]  # 转换为 similarity (越高越好)
        dense_top_indices = [int(id.split('_')[1]) for id in dense_results['ids'][0]]
        
        # 使用RRF（Reciprocal Rank Fusion）融合两个检索结果的排名
        def rrf_score(rank: int, k: int = 60) -> float:
            """计算RRF分数"""
            return 1.0 / (k + rank)
        
        # 初始化存储分数和排名的字典
        doc_scores = {}
        doc_bm25_ranks = {}
        doc_dense_ranks = {}
        doc_bm25_scores = {}
        doc_dense_scores = {}
        
        # 为BM25检索结果计算分数
        for rank, doc in enumerate(bm25_docs, start=1):
            doc_idx = bm25_top_indices[rank-1]
            if doc not in doc_scores:
                doc_scores[doc] = 0
            doc_scores[doc] += self.bm25_weight * rrf_score(rank)
            doc_bm25_ranks[doc] = rank
            doc_bm25_scores[doc] = float(bm25_scores[doc_idx])
        
        # 为Dense检索结果计算分数
        for rank, doc in enumerate(dense_docs, start=1):
            doc_idx = dense_top_indices[rank-1]
            if doc not in doc_scores:
                doc_scores[doc] = 0
            doc_scores[doc] += self.dense_weight * rrf_score(rank)
            doc_dense_ranks[doc] = rank
            doc_dense_scores[doc] = dense_scores[rank-1]  # similarity
        
        # 根据融合分数降序排序文档
        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
        
        # 构建详细的调试信息字典
        debug_info = {
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "total_documents": len(self.documents),
            "retrieval_top_k": top_k,
            "candidate_k": candidate_k,
            "weights": {
                "bm25_weight": self.bm25_weight,
                "dense_weight": self.dense_weight
            },
            
        }
        
        # 构建最终检索结果详情
        print("\n=== 混合检索融合结果 ===")
        retrieval_results = []
        for rank, (doc, score) in enumerate(sorted_docs[:top_k], start=1):
            doc_idx = self.documents.index(doc) if doc in self.documents else -1
            # 计算RRF详细过程
            bm25_rank = doc_bm25_ranks.get(doc)
            dense_rank = doc_dense_ranks.get(doc)
            
            # 计算各部分RRF分数
            bm25_rrf_score = self.bm25_weight * rrf_score(bm25_rank) if bm25_rank else 0
            dense_rrf_score = self.dense_weight * rrf_score(dense_rank) if dense_rank else 0
            
            result = {
                "rank": rank,
                "document_index": doc_idx,
                "hybrid_score": score,
                "bm25_rank": bm25_rank if bm25_rank else "Not in top candidates",
                "bm25_score": doc_bm25_scores.get(doc, "Not in top candidates"),
                "dense_rank": dense_rank if dense_rank else "Not in top candidates",
                "dense_score": doc_dense_scores.get(doc, "Not in top candidates"),
                "rrf_calculation": {
                    "bm25_rrf_score": bm25_rrf_score,
                    "dense_rrf_score": dense_rrf_score,
                    "weighted_bm25": self.bm25_weight,
                    "weighted_dense": self.dense_weight,
                    "formula": f"hybrid_score = (bm25_weight * (1/(60 + bm25_rank))) + (dense_weight * (1/(60 + dense_rank))) = {bm25_rrf_score:.6f} + {dense_rrf_score:.6f} = {score:.6f}"
                },
                "document_content": doc,
                "metadata": self.metadata[doc_idx] if self.metadata and doc_idx >= 0 else None
            }
            retrieval_results.append(result)
            
            # 输出详细的融合结果调试信息
            print(f"\n排名 {rank} (文档索引 {doc_idx}):")
            print(f"  混合检索分数: {score:.6f}")
            print(f"  BM25排名: {doc_bm25_ranks.get(doc, 'Not in top candidates')}, BM25分数: {doc_bm25_scores.get(doc, 'Not available')}")
            print(f"  Dense排名: {doc_dense_ranks.get(doc, 'Not in top candidates')}, Dense分数: {doc_dense_scores.get(doc, 'Not available')}")
            print(f"  内容: {doc[:100]}...")
        
        debug_info["retrieval_results"] = retrieval_results
        
        # 保存完整的调试信息到文件
        os.makedirs("debug_logs", exist_ok=True)
        log_filename = f"debug_logs/hybrid_retrieval_debug_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(log_filename, "w", encoding="utf-8") as f:
            json.dump(debug_info, f, ensure_ascii=False, indent=2)
        print(f"\n详细混合检索过程已保存到: {log_filename}")
        print(f"同时生成了BM25和Dense各自的检索日志文件")
        
        # 返回最终的top-k文档
        return [doc for doc, score in sorted_docs[:top_k]]