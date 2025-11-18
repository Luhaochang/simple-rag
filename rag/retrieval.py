from abc import ABC
from typing import Optional

import numpy as np
from rank_bm25 import BM25Okapi


class BaseRetrieval(ABC):

    def __init__(self, *args, **kwargs):
        pass

    def ingest(
        self, documents: list[str], metadata: Optional[list[dict]] = None
    ) -> bool:
        raise NotImplementedError

    def retrieve(self, query: str, top_k: int = 10) -> list[dict]:
        raise NotImplementedError

    def rerank(self, query: str, documents: list[dict], top_k: int = 10) -> list[dict]:
        # Some retrieval models might not need reranking
        raise NotImplementedError("This retrieval model does not support reranking.")


class BM25Retrieval(BaseRetrieval):

    def __init__(self, *args, **kwargs):
        """Initialize the BM25 retrieval model.
        - documents: list[str]: The list of documents to ingest.
        - metadata: list[dict]: The metadata associated with the documents.
        """
        super().__init__(*args, **kwargs)
        # Initialize BM25 model here
        documents = kwargs.get("documents")
        metadata = kwargs.get("metadata")
        if not documents:
            raise ValueError("Please provide a list of documents.")
        self.bm25 = None
        self.documents = None
        self.metadata = None
        self.__ingest__(documents, metadata)

    def __ingest__(self, documents: list[str], metadata=None):
        """Ingest the documents to the BM25 model.
        - documents: list[str]: The list of documents to ingest.
        - metadata: list[dict]: The metadata associated with the documents.
        """
        assert len(documents) > 0, "List of documents is empty."
        if metadata is not None:
            assert len(documents) == len(
                metadata
            ), "Length of metadata should be same as length of documents."
        tokenized_docs = [doc.split() for doc in documents]
        self.bm25 = BM25Okapi(tokenized_docs)
        self.metadata = metadata
        self.documents = documents
        
        # 添加调试代码
        import json
        import os
        from datetime import datetime
        
        debug_info = {
            "timestamp": datetime.now().isoformat(),
            "total_documents": len(documents),
            "has_metadata": metadata is not None,
            "document_details": [
                {
                    "index": idx,
                    "content": doc,
                    "token_count": len(doc.split()),
                    "tokenized_preview": doc.split() if len(doc.split()) > 10 else doc.split(),#split()[:10]
                    "metadata": metadata[idx] if metadata else None
                }
                for idx, doc in enumerate(documents)
            ]
        }
        
        # 打印调试信息到控制台
        print("=== 文档存储调试信息 ===")
        print(f"总文档数: {debug_info['total_documents']}")
        print(f"是否包含元数据: {debug_info['has_metadata']}")
        print("\n前3个文档详情:")
        for doc_info in debug_info['document_details'][:3]:
            print(f"文档 {doc_info['index']} (词数: {doc_info['token_count']}): {doc_info['content'][:100]}...")
            print(f"  分词预览: {' '.join(doc_info['tokenized_preview'])}...")
            if doc_info['metadata']:
                print(f"  元数据: {json.dumps(doc_info['metadata'], ensure_ascii=False)[:100]}...")
        
        # 保存调试信息到文件
        os.makedirs("debug_logs", exist_ok=True)
        with open(f"debug_logs/ingest_debug_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json", "w", encoding="utf-8") as f:
            json.dump(debug_info, f, ensure_ascii=False, indent=2)
        print(f"\n详细存储信息已保存到: debug_logs/ingest_debug_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        
        return True

    def retrieve(self, query: str, top_k: int = 10):
        """Retrieve the top-k documents based on the query.
        - query: str: The query to retrieve the documents with.
        - top_k: int: The number of documents to return.
        """
        if not self.bm25:
            raise RuntimeError(
                "BM25 model has not been initialized. Call ingest() first."
            )
        
        # 添加调试代码：输出检索过程的计算方法和匹配结果
        import json
        import os
        from datetime import datetime
        import numpy as np
        
        print("=== BM25检索过程调试信息 ===")
        print(f"检索查询: {query}")
        
        # 分词查询
        tokenized_query = query.split()
        print(f"查询分词结果: {' '.join(tokenized_query)}")
        print(f"查询词数: {len(tokenized_query)}")
        
        # 获取每个文档的BM25分数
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
                "max": float(np.max(scores))
            }
        }
        
        
        # 找出分数最高的文档索引
        top_n = np.argsort(scores)[::-1][:top_k] #检索分数从大到小排序，获取前top_k个文档索引
        
        # 构建检索结果详情
        retrieval_results = []
        for rank, idx in enumerate(top_n):
            result = {
                "rank": rank + 1,
                "document_index": int(idx),
                "bm25_score": float(scores[idx]),
                "document_content": self.documents[idx],
                "metadata": self.metadata[idx] if self.metadata else None
            }
            retrieval_results.append(result)
        
        debug_info["retrieval_results"] = retrieval_results
        
        # 获取结果
        metadata = None
        if self.metadata:
            metadata = [self.metadata[i] for i in top_n]
        documents = [self.documents[i] for i in top_n]
        
        # 保存调试信息到文件
        os.makedirs("debug_logs", exist_ok=True)
        with open(f"debug_logs/retrieval_debug_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json", "w", encoding="utf-8") as f:
            json.dump(debug_info, f, ensure_ascii=False, indent=2)
        print(f"\n详细检索过程已保存到: debug_logs/retrieval_debug_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        
        return documents, metadata
