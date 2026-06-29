from langchain_community.chat_models import ChatTongyi  # 通义千言 Chat 模型
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import trim_messages

# 从config.py导入API密钥
import sys
import os
# 将agenttest目录添加到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import DASHSCOPE_API_KEY

# ===================== 1. 基础无状态对话（模型不记忆历史） =====================
def stateless_chat():
    # 初始化通义千言模型（支持 qwen-turbo/qwen-plus 等型号）
    llm = ChatTongyi(model="qwen-turbo", dashscope_api_key=DASHSCOPE_API_KEY)
    # 第一轮对话
    msg1 = [HumanMessage(content="你好，我叫今天天气如何")]
    res1 = llm.invoke(msg1)
    print(f"无状态对话-第一轮: {res1.content}")

    # 第二轮对话（模型不知道上一轮的名字）
    msg2 = [HumanMessage(content="我叫什么名字？")]
    res2 = llm.invoke(msg2)
    print(f"无状态对话-第二轮: {res2.content}")

# ===================== 2. 带历史的对话（模型记忆上下文） =====================
# 存储会话历史：key=session_id, value=ChatHistory
store = {}
# 获取会话历史的函数
def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

def stateful_chat():
    # 初始化通义千言模型，可指定温度（temperature）控制随机性
    llm = ChatTongyi(model="qwen-turbo", temperature=0.7, dashscope_api_key=DASHSCOPE_API_KEY)

    # 定义提示词模板：系统消息 + 历史消息 + 新消息
    prompt = ChatPromptTemplate.from_messages([
        SystemMessage(content="你是一个友好的助手，回答简洁明了"),
        MessagesPlaceholder(variable_name="history"),  # 对话历史占位符
        HumanMessage(content="{input}")  # 用户新输入
    ])
    # 组合链：提示词 + 通义模型
    chain = prompt | llm
    # 包装链，赋予历史记忆能力
    chain_with_history = RunnableWithMessageHistory(
        chain,
        get_session_history,  # 传入历史获取函数
        input_messages_key="input",
        history_messages_key="history"
    )
    # 会话1：user_001
    res1 = chain_with_history.invoke(
        {"input": "你好，我叫小明"},
        config={"configurable": {"session_id": "user_001"}}
    )
    print(f"带历史对话-会话1第一轮: {res1.content}")

    res2 = chain_with_history.invoke(
        {"input": "我叫什么名字？"},
        config={"configurable": {"session_id": "user_001"}}
    )
    print(f"带历史对话-会话1第二轮: {res2.content}")

    # 会话2：user_002（独立会话）
    res3 = chain_with_history.invoke(
        {"input": "你好，我叫小红"},
        config={"configurable": {"session_id": "user_002"}}
    )
    print(f"带历史对话-会话2第一轮: {res3.content}")

    res4 = chain_with_history.invoke(
        {"input": "我叫什么名字？"},
        config={"configurable": {"session_id": "user_002"}}
    )
    print(f"带历史对话-会话2第二轮: {res4.content}")

# ===================== 3. 对话历史修剪（防止上下文过长） =====================
def trimmed_chat():
    llm = ChatTongyi(model="qwen-turbo", dashscope_api_key=DASHSCOPE_API_KEY)
    # 定义修剪策略：最大令牌数 200，保留系统消息，保留最新内容
    trimmer = trim_messages(
        max_tokens=200,   # 整段历史里「保留下来的所有消息」加起来，总 token 大约不超过 200。
        strategy="last",  # 保留最近的消息，丢弃最早的消息
        include_system=True,  # 系统消息是亲儿子，永远保留
        token_counter=llm  
    )

    prompt = ChatPromptTemplate.from_messages([
        SystemMessage(content="你是一个友好的助手，回答简洁明了"),
        MessagesPlaceholder(variable_name="history"),
        HumanMessage(content="{input}")
    ])

    # 组合链：先修剪历史 -> 再喂给提示词 -> 最后调用模型
    chain = (
        lambda x: {
            "input": x["input"],
            "history": trimmer.invoke(x["history"])
        }
    ) | prompt | llm

    chain_with_history = RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="history"
    )

    # 多轮对话触发修剪
    session_id = "user_003"
    for i in range(5):
        res = chain_with_history.invoke(
            {"input": f"这是第 {i+1} 轮测试消息，内容较长以触发修剪：1234567890 重复多次 {str(i)*20}"},
            config={"configurable": {"session_id": session_id}}
        )
        print(f"修剪对话-第{i+1}轮: {res.content}")

# ===================== 4. 流式输出（实时返回结果） =====================
def stream_chat():
    # 流式输出必须开启 streaming=True
    llm = ChatTongyi(model="qwen-turbo", streaming=True, temperature=0.7, dashscope_api_key=DASHSCOPE_API_KEY)

    prompt = ChatPromptTemplate.from_messages([
        SystemMessage(content="你是一个友好的助手，用中文详细回答"),
        MessagesPlaceholder(variable_name="history"),
        HumanMessage(content="{input}")
    ])

    chain = prompt | llm
    chain_with_history = RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="history"
    )

    print("流式对话输出（实时打印）：")
    # 流式迭代返回结果
    for chunk in chain_with_history.stream(
        {"input": "请介绍一下 LangChain 的核心优势"},
        config={"configurable": {"session_id": "user_004"}}
    ):
        print(chunk.content, end="", flush=True)
    print()  # 换行（解释：print 默认会在末尾加换行 \n）

# ===================== 运行测试 =====================
if __name__ == "__main__":
    # print("===== 无状态对话 =====")
    # stateless_chat()
    # print("\n===== 带历史对话 =====")
    # stateful_chat()
    # print("\n===== 修剪对话 =====")
    # trimmed_chat()
    print("\n===== 流式对话 =====")
    stream_chat()