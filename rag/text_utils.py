import json
import os
from datetime import datetime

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
