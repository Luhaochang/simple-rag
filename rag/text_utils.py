import json
import os
from datetime import datetime

import nltk
from sentence_transformers import SentenceTransformer, util

# 设置自定义NLTK数据目录并添加到NLTK路径中
NLTK_DIR = os.path.join(os.path.dirname(__file__), "nltk_data")
os.makedirs(NLTK_DIR, exist_ok=True)
# 将自定义目录添加到NLTK数据路径中
nltk.data.path.append(NLTK_DIR)
# 下载资源到自定义目录
nltk.download('punkt', download_dir=NLTK_DIR)#quiet=True,静默下载，不显示进度
nltk.download('punkt_tab', download_dir=NLTK_DIR)

def semantic_chunk(text: str, threshold: float = 0.7, max_chunk_size: int = 500, min_chunk_size: int = 50) -> list[str]:
    """
    语义分块函数：基于句子嵌入相似性合并块。
    - threshold: 相似度阈值（0-1），越高越严格。
    - max_chunk_size: 最大块字符数。
    - min_chunk_size: 最小块字符数（避免过小块）。
    """
    sentences = nltk.sent_tokenize(text)  # 分句
    if not sentences:
        return []

    model = SentenceTransformer('all-MiniLM-L6-v2')  # 加载嵌入模型
    embeddings = model.encode(sentences, convert_to_tensor=True)  # 生成嵌入（使用GPU如果可用）

    chunks = []
    current_chunk = [sentences[0]]
    current_length = len(sentences[0])

    for i in range(1, len(sentences)):
        similarity = util.cos_sim(embeddings[i-1], embeddings[i])[0][0].item()  # 余弦相似度
        sentence_length = len(sentences[i])

        if (similarity > threshold and current_length + sentence_length <= max_chunk_size) or current_length < min_chunk_size:
            current_chunk.append(sentences[i])
            current_length += sentence_length
        else:
            chunks.append(' '.join(current_chunk))
            current_chunk = [sentences[i]]
            current_length = sentence_length

    if current_chunk:
        chunks.append(' '.join(current_chunk))

    # 添加调试代码
    debug_info = {
        "timestamp": datetime.now().isoformat(),
        "input_text_length": len(text),
        "input_text_preview": text[:100] + "..." if len(text) > 100 else text,
        "threshold": threshold,
        "max_chunk_size": max_chunk_size,
        "min_chunk_size": min_chunk_size,
        "total_chunks": len(chunks),
        "chunks": [
            {
                "index": idx,
                "content": chunk,
                "char_count": len(chunk),
                "word_count": len(chunk.split())
            }
            for idx, chunk in enumerate(chunks)
        ]
    }

    
    # 保存调试信息到文件
    os.makedirs("debug_logs", exist_ok=True)
    with open(f"debug_logs/semantic_chunk_debug_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json", "w", encoding="utf-8") as f:
        json.dump(debug_info, f, ensure_ascii=False, indent=2)
    print(f"\n详细调试信息已保存到: debug_logs/semantic_chunk_debug_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    
    return chunks


def text2chunk(text: str, chunk_size: int, overlap: int = 0) -> list[str]:
    """Split the text into chunks of a specified size.
    - text: str: The text to split into chunks.
    - chụnk_size: int: The size of each chunk.
    - overlap: int: The overlap between the chunks.
    Note: The size is the number of words in the chunk.
    """
    chunks = []
    words = text.split()
    for i in range(0, len(words), chunk_size - overlap):
        chunks.append(" ".join(words[i : i + chunk_size]))
    
    # 添加调试代码
    debug_info = {
        "timestamp": datetime.now().isoformat(),
        "input_text_length": len(text),
        "input_text_preview": text[:100] + "..." if len(text) > 100 else text,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "total_chunks": len(chunks),
        "chunks": [
            {
                "index": idx,
                "content": chunk,
                "word_count": len(chunk.split())
            }
            for idx, chunk in enumerate(chunks)
        ]
    }
    
    # 打印调试信息到控制台
    print("=== 文本切分调试信息 ===")
    print(f"总文本长度: {debug_info['input_text_length']} 字符")
    print(f"输入文本预览: {debug_info['input_text_preview']}")
    print(f"切分参数: chunk_size={chunk_size}, overlap={overlap}")
    print(f"生成块数: {debug_info['total_chunks']}")
    print("\n各块内容:")
    for chunk_info in debug_info['chunks'][:3]:  # 只打印前3个块
        print(f"块 {chunk_info['index']} (长度: {chunk_info['word_count']} 词): {chunk_info['content'][:100]}...")
    
    # 保存调试信息到文件
    os.makedirs("debug_logs", exist_ok=True)
    with open(f"debug_logs/chunk_debug_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json", "w", encoding="utf-8") as f:
        json.dump(debug_info, f, ensure_ascii=False, indent=2)
    print(f"\n详细调试信息已保存到: debug_logs/chunk_debug_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    
    return chunks
