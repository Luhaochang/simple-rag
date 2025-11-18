import os

from rag.data_helper import PDFReader
from rag.llm import OllamaLLM
from rag.pipeline import Answer, SimpleRAGPipeline
from rag.rerank import CrossEncoderRerank
from rag.retrieval import BM25Retrieval
from rag.text_utils import text2chunk

# 设置本地模型路径
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 注意：模型实际在models文件夹下，且需要指向snapshots目录
MODEL_DIR = "F:\BUPT\LLM\graduation design\simple-rag\models\models--cross-encoder--ms-marco-MiniLM-L-6-v2\snapshots\c5ee24cb16019beea0893ab7796b1df96625c6b8"#os.path.join(BASE_DIR, "models", "models--cross-encoder--ms-marco-MiniLM-L-6-v2", "snapshots")

sample_pdf = os.path.join(os.path.dirname(__file__), "sample.pdf")#sample.pdf
aireport_pdf = os.path.join(os.path.dirname(__file__), "FlippedRAG  Black-Box Opinion Manipulation Adversarial.pdf")
pdf_files = [sample_pdf, aireport_pdf]
contents = PDFReader(pdf_paths=pdf_files).read()  #PDFReader(pdf_paths=[sample_pdf]).read()
text = " ".join(contents)
chunks = text2chunk(text, chunk_size=200, overlap=50)
print(f"Number of chunks: {len(chunks)}")

retrieval = BM25Retrieval(documents=chunks)
llm = OllamaLLM(model_name="llama3:instruct")
# 使用本地模型路径，如果存在的话
rerank = CrossEncoderRerank(
    model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",#轻量BERT变体，在MS MARCO 数据集上 fine-tune，用于passage ranking。
    model_path=MODEL_DIR  # 指定本地模型路径
)
pipeline = SimpleRAGPipeline(retrieval=retrieval, llm=llm, rerank=rerank,retrieval_top_k=10,rerank_top_k=5)


def run(query: str) -> Answer:
    return pipeline.run(query)


if __name__ == "__main__":
    query = "What can Ollama do?"
    print("Sample query:", query)
    response: Answer = pipeline.run(query)
    print(response.answer)
    print("Now, please ask your own questions!")
    while True:
        query = input("Your question: ")
        response: Answer = run(query)
        print(response.answer)
        print()
