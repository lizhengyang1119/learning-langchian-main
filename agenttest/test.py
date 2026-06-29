"""
1.通义嵌入模型：文字 → 向量（翻译官）
2.初始化向量库：把文字存入向量库（图书馆）
3.创建检索器：从向量库找相似资料（图书管理员）
4.构建RAG工作链：检索→回答（图书馆管理员）
5.测试运行：用户问题→回答（读者）
"""

from langchain_core.documents import Document
sample_docs = [
    Document(
        page_content="狗狗是群居动物，性格活泼，需要每天遛弯，忠诚度高，适合作为陪伴宠物。",
        metadata={"source": "宠物手册-犬类"}
    )
]



from langchain_community.embeddings import DashScopeEmbeddings
embeddings = DashScopeEmbeddings(
    model="text-embedding-v1",
    dashscope_api_key='sk-cd30f8dc1bf443399b62841b1e45a03b'
)


# 1. 向量数据库：Chroma是轻量级本地向量库，无需部署，适合测试
from langchain_community.vectorstores import Chroma
vector_db = Chroma.from_documents(
    documents=sample_docs,
    embedding=embeddings,
    persist_directory=None
)