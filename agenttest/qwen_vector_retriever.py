# -------------- 1. 基础库导入 --------------
# Python内置的操作系统模块，用于环境变量操作
import os
# 从自定义的config.py文件中导入通义千言的API密钥（你的密钥存在这里）
from config import DASHSCOPE_API_KEY

# -------------- 2. LangChain核心组件导入 --------------
# 1. 向量数据库：Chroma是轻量级本地向量库，无需部署，适合测试
from langchain_community.vectorstores import Chroma

# 2. 嵌入模型：DashScopeEmbeddings是通义千言的文本转向量工具
#    作用：把文字（如"猫咪性格高冷"）转换成计算机能理解的向量数字
from langchain_community.embeddings import DashScopeEmbeddings
# 3. 大模型调用工具：DashScope是通义千言的LLM调用入口
#    作用：连接通义千言大模型，发送指令并获取回答
from langchain_community.chat_models import ChatTongyi
# 4. 提示词模板：ChatPromptTemplate用于定义固定的提问格式
#    作用：约束AI的回答规则，比如"只能用参考资料回答，禁止编造"
from langchain_core.prompts import ChatPromptTemplate
# 5. 数据透传工具：RunnablePassthrough用于传递用户原始问题
#    作用：不用手动写函数，直接text-embedding-v1把用户问题传给提示词模板
from langchain_core.runnables import RunnablePassthrough
# 6. 输出格式化工具：StrOutputParser用于格式化AI的输出
#    作用：把模型返回的复杂对象转换成纯字符串，方便打印查看
from langchain_core.output_parsers import StrOutputParser
# 7. 文档标准类：Document是LangChain的统一文档格式
#    作用：包装文本内容和元数据（如来源），让向量库能识别
from langchain_core.documents import Document

# -------------- 3. 配置API密钥 --------------
# 将API密钥设置为环境变量，确保通义千言的SDK能读取到
os.environ["DASHSCOPE_API_KEY"] = DASHSCOPE_API_KEY

# -------------- 4. 准备示例文档 --------------
# 用Document类包装我们的宠物资料，每个Document对应一条知识
# page_content：核心文本内容；metadata：附加信息（如来源、分类）
sample_docs = [
    Document(
        page_content="狗狗是群居动物，性格活泼，需要每天遛弯，忠诚度高，适合作为陪伴宠物。",
        metadata={"source": "宠物手册-犬类"}
    ),
    Document(
        page_content="猫咪是独居动物，性格高冷，爱干净，不需要频繁遛弯，适合喜欢安静的饲养者。",
        metadata={"source": "宠物手册-猫类"}
    ),
    Document(
        page_content="金鱼是冷水鱼，饲养时需要注意鱼缸水质清洁，喂食不宜过多，寿命一般3-5年。",
        metadata={"source": "宠物手册-鱼类"}
    ),
    Document(
        page_content="仓鼠是啮齿类动物，夜间活动，主食为谷物和坚果，饲养空间需要通风干燥。",
        metadata={"source": "宠物手册-啮齿类"}
    )
]

# -------------- 5. 初始化通义千言嵌入模型 --------------
# model：指定嵌入模型版本，是通义的轻量版，免费可用
# dashscope_api_key：显式传入密钥，确保权限生效
embeddings = DashScopeEmbeddings(
    model="text-embedding-v1",
    dashscope_api_key=DASHSCOPE_API_KEY
)

# -------------- 6. 初始化Chroma向量库并存入文档 --------------
# from_documents：把Document列表存入向量库
# embedding：指定用什么嵌入模型转向量（这里用通义的）
# persist_directory：None=内存模式（重启数据消失）；指定路径=持久化到本地
vector_db = Chroma.from_documents(
    documents=sample_docs,
    embedding=embeddings,
    persist_directory=None
)

# -------------- 7. 创建检索器（核心：从向量库找相似资料） --------------
# as_retriever：把向量库转换成LangChain的检索器（可接入工作链）
# search_type="similarity"：按相似度检索
# search_kwargs={"k": 2}：返回最相似的2条文档
retriever = vector_db.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 2}
)

# -------------- 8. 定义提示词模板 --------------
# from_template：用模板字符串创建提示词
# {context}：检索到的参考资料（会自动填充）
# {question}：用户的问题（会自动填充）
# 模板作用：告诉AI必须基于参考资料回答，禁止胡说八道
prompt = ChatPromptTemplate.from_template("""
请严格根据提供的参考资料回答问题，不要编造任何不在资料里的内容。
参考资料：
{context}

用户问题：
{question}
""")

# -------------- 9. 初始化通义千言大模型 --------------
# model：指定大模型版本，qwen-turbo=基础版（免费额度充足）；qwen-plus=进阶版
# temperature：温度系数（0-1），越小回答越严谨，越大越有创造性
# dashscope_api_key：传入密钥
llm = ChatTongyi(
    model="qwen-turbo",
    temperature=0.1,
    dashscope_api_key=DASHSCOPE_API_KEY
)

# -------------- 10. 构建RAG工作链（核心：检索→回答） --------------
# 链式调用逻辑：
# 1. {"context": retriever, "question": RunnablePassthrough()}
#    - retriever：自动检索相似文档，填充到context
#    - RunnablePassthrough()：把用户问题直接传给question
# 2. | prompt：把context和question代入提示词模板，生成完整指令
# 3. | llm：把完整指令传给通义千言大模型
# 4. | StrOutputParser()：把模型输出转换成纯字符串
rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# -------------- 11. 测试运行 --------------
# 主函数入口：防止被其他文件导入时自动运行
if __name__ == "__main__":
    # 定义用户问题
    user_question = "金鱼适合什么样的人养？"
    # invoke：执行RAG链，获取回答
    answer = rag_chain.invoke(user_question)
    
    # 打印结果
    print("=" * 20)
    print(f"问题：{user_question}")
    print("-" * 20)
    print(f"回答：{answer}")
    print("=" * 20)