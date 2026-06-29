from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
import dashscope
from dashscope import Generation

# 从配置文件导入API密钥
from config import DASHSCOPE_API_KEY

# ==================== 配置区 ====================
# 模型配置
MODEL_NAME = "qwen-turbo"  # 使用的通义千问模型
TEMPERATURE = 0.1  # 生成温度，值越小越精确，越大越随机

# 翻译配置
SYSTEM_PROMPT_TEMPLATE = "你是专业翻译助手，将英文精准翻译成{language}，不要添加任何额外解释。"
# ==================== 配置区 ====================

# 配置通义千问 API-KEY
dashscope.api_key = DASHSCOPE_API_KEY


# 2. 定义原生调用函数（直接接收字典输入）
def call_qwen(inputs: dict) -> str:
    """
    inputs 字典必须包含两个键：language（目标语言）、text（待翻译文本）
    """
    # 拼接提示词 给大模型的指令
    system_msg = SYSTEM_PROMPT_TEMPLATE.format(language=inputs['language'])
    user_msg = inputs["text"]

    # 调用通义千问
    response = Generation.call(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg}
        ],
        temperature=TEMPERATURE,  # 精度的调控 越小精度越高 越大越随机
        result_format="message"
    )

    # 提取并返回结果
    return response.output.choices[0].message.content


# 3. 定义流式调用函数（可选）
def stream_qwen(inputs: dict):
    # 拼接提示词 给大模型的指令
    system_msg = SYSTEM_PROMPT_TEMPLATE.format(language=inputs['language'])
    user_msg = inputs["text"]

    responses = Generation.call(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg}
        ],
        stream=True,
        temperature=TEMPERATURE
    )

    previous_content = ""  # 用于跟踪上一次的完整内容
    
    for resp in responses:
        if hasattr(resp, 'output') and hasattr(resp.output, 'text') and resp.output.text:
            current_content = resp.output.text
            
            # 计算增量内容（当前内容减去上一次的内容）
            if previous_content:
                delta = current_content[len(previous_content):]
                if delta:  # 只有当有新内容时才输出
                    yield delta
            else:
                # 第一次响应，输出完整内容
                yield current_content
            
            # 更新上一次的内容
            previous_content = current_content


# 4. 构建 LangChain 链（直接使用自定义函数）sync_chain与stream_chain是已经封装好的翻译工具
# 同步链 |称之为管道符 作用是把左边的执行结果，自动传给右边作为输入 RunnableLambda是将江汉包装成为Langchain的可执行节点
sync_chain = RunnableLambda(call_qwen) | StrOutputParser()
# 流式链 效果就是一个字一个的翻译出来
stream_chain = RunnableLambda(stream_qwen)

# 5. 本地测试
if __name__ == "__main__":
    try:
        # ========== 测试同步调用 ==========
        print("===== 同步翻译结果 =====")
        result = sync_chain.invoke({
            "language": "中文",
            "text": "LangChain 1.0 是一个用于开发 LLM 应用的强大框架。"
        })
        print(result)

        # ========== 测试流式调用 ==========
        print("\n===== 流式翻译结果（日语）=====")
        for chunk in stream_chain.stream({
            "language": "日语",
            "text": "I love using LangChain 1.0 with Tongyi Qianwen."
        }):print(chunk, end="", flush=True)

    except Exception as e:
        print(f"\n运行错误：{str(e)}")