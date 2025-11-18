from abc import ABC
import os

from sentence_transformers import CrossEncoder


class BaseRerank(ABC):

    def __init__(self, *args, **kwargs):
        pass

    def rerank(
        self, query: str, documents: list[str], top_k: int = 5
    ) -> tuple[list, list]:
        raise NotImplementedError


class CrossEncoderRerank(BaseRerank):
    def __init__(self, *args, **kwargs):
        """Initialize the Cross-Encoder reranker.
        - model_name: str: The name of the model to use.
        - model_path: str: Optional. Local path to the model directory."""
        super().__init__(*args, **kwargs)
        if "model_name" not in kwargs:
            raise ValueError("Please provide a model_name.")
        
        # 优先使用本地路径，如果提供了的话
        if "model_path" in kwargs and kwargs["model_path"]:
            # 确保路径存在
            if os.path.exists(kwargs["model_path"]):
                print(f"Loading model from local path: {kwargs['model_path']}")
                self.model = CrossEncoder(kwargs["model_path"])
            else:
                print(f"Warning: Local path {kwargs['model_path']} not found. Downloading from Hugging Face...")
                self.model = CrossEncoder(kwargs["model_name"])
        else:
            # 默认从Hugging Face下载
            self.model = CrossEncoder(kwargs["model_name"])

    def rerank(
        self, query: str, documents: list[str], top_k: int = 5
    ) -> tuple[list, list]:
        """Rerank the documents based on the query.
        - query: str: The query to rerank the documents with.
        - documents: list[str]: The documents to rerank.
        - top_k: int: The number of documents to return.
        """
        # 创建查询-文档对
        cross_inp = [[query, passage] for passage in documents]
        
        # 添加调试代码：输出查询信息和模型输入格式
        import json
        import os
        from datetime import datetime
        import numpy as np
        
        print("=== 查询处理与重排序调试信息 ===")
        print(f"查询内容: {query}")
        print(f"待重排序文档数: {len(documents)}")
        print("查询-文档对示例:")
        for i, pair in enumerate(cross_inp[:3]):
            print(f"对 {i}: 查询='{pair[0]}', 文档预览='{pair[1][:100]}...'")
        
        # 获取模型计算的相关性分数
        cross_scores = self.model.predict(cross_inp)

        
        # 继续执行重排序逻辑
        passage_scores = {}
        for idx, score in enumerate(cross_scores):
            passage_scores[idx] = score
        # sorted by cross-encoder scores desc
        sorted_passages = sorted(
            passage_scores.items(), key=lambda x: x[1], reverse=True
        )
        
        # # 输出排序前几个结果
        # print("\n重排序结果 (前3个):")
        # for i, (idx, score) in enumerate(sorted_passages[:3]):
        #     print(f"排名 {i+1}: 分数={score:.4f}, 文档预览='{documents[idx][:100]}...'")
        
        relevants = []
        scores = []
        for idx, score in sorted_passages[:top_k]:
            if score > 0:
                relevants.append(documents[idx])
                scores.append(score)
        if len(relevants) == 0:
            idx, score = sorted_passages[0]
            relevants.append(documents[idx])
            scores.append(score)
        
        # 构建调试信息，包含重排序后的文档
        debug_info = {
            "query": query,
            "input_document_count": len(documents),
            "top_k": top_k,
            "returned_document_count": len(relevants),
            "sorted_documents": [
                {
                    "index": i,
                    "score": float(score),
                    "document": documents[idx]
                }
                for i, (idx, score) in enumerate(sorted_passages[:top_k])
            ],
            "final_documents": [
                {
                    "index": i,
                    "score": float(score),
                    "document": doc
                }
                for i, (doc, score) in enumerate(zip(relevants, scores))
            ]
        }
        
        # 输出重排序后的文档详情
        print("\n=== 重排序后的文档详情 ===")
        for i, (doc, score) in enumerate(zip(relevants, scores)):
            print(f"\n排名 {i+1}: 分数={score:.4f}")
            print(f"文档内容: '{doc}'")
        
        # 保存调试信息到文件
        os.makedirs("debug_logs", exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        with open(f"debug_logs/rerank_debug_{timestamp}.json", "w", encoding="utf-8") as f:
            json.dump(debug_info, f, ensure_ascii=False, indent=2)
        print(f"\n详细重排序信息已保存到: debug_logs/rerank_debug_{timestamp}.json")
        
        return relevants, scores
