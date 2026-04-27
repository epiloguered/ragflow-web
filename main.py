import json
import os
import datetime
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
import httpx

CONFIG_FILE = "config.json"
if not os.path.exists(CONFIG_FILE):
    raise FileNotFoundError(f"配置文件 {CONFIG_FILE} 不存在！")

with open(CONFIG_FILE, "r", encoding="utf-8") as f:
    config = json.load(f)

RAGFLOW_BASE_URL = config.get("ragflow_url", "http://127.0.0.1")
RAGFLOW_API_KEY = config.get("ragflow_api_key", "")
GRAPHRAG_API_URL = config.get("graphrag_api_url", "http://127.0.0.1:9000/api/graphrag/infer")

HEADERS = {
    "Authorization": f"Bearer {RAGFLOW_API_KEY}",
    "Content-Type": "application/json"
}

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def serve_index():
    html_path = os.path.join(os.path.dirname(__file__), "index.html")
    with open(html_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())

@app.get("/api/config")
async def get_config():
    return config

# 0. 获取 RagFlow 所有聊天会话列表
@app.get("/api/ragflow/chats")
async def list_ragflow_chats(request: Request):
    """获取 RagFlow 所有聊天会话列表，供前端动态选择"""
    page = int(request.query_params.get("page", 1))
    page_size = int(request.query_params.get("page_size", 1000))
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.get(
            f"{RAGFLOW_BASE_URL}/api/v1/chats",
            headers=HEADERS,
            params={"page": page, "page_size": page_size}
        )
        if resp.status_code != 200:
            raise HTTPException(status_code=resp.status_code, detail=resp.text)
        return resp.json()


# 0b. 根据 chat_id 获取其关联的 dataset 名称（供 GraphRAG 使用）
@app.get("/api/ragflow/chat/{chat_id}/dataset")
async def get_chat_dataset(chat_id: str):
    """获取指定聊天关联的 dataset 名称列表"""
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.get(
            f"{RAGFLOW_BASE_URL}/api/v1/chats?id={chat_id}",
            headers=HEADERS
        )
        if resp.status_code != 200:
            raise HTTPException(status_code=resp.status_code, detail=resp.text)
        data_list = resp.json().get("data") or []
        if not data_list:
            raise HTTPException(status_code=404, detail=f"Chat {chat_id} not found")
        datasets = data_list[0].get("datasets", [])
        return {"datasets": [{"id": ds["id"], "name": ds.get("name", ds["id"])} for ds in datasets]}


# 1. 更新会话底层的模型配置
@app.put("/api/chat/update_model")
async def update_chat_model(request: Request):
    body = await request.json()
    chat_id = body.get("chat_id")
    llm_id = body.get("llm_id")
    
    if not chat_id or not llm_id:
        raise HTTPException(status_code=400, detail="Missing chat_id or llm_id")
        
    async with httpx.AsyncClient(timeout=10.0) as client:
        get_resp = await client.get(
            f"{RAGFLOW_BASE_URL}/api/v1/chats?id={chat_id}",
            headers=HEADERS
        )
        if get_resp.status_code != 200:
            raise HTTPException(status_code=get_resp.status_code, detail=get_resp.text)
        
        data_list = get_resp.json().get("data") or []
        if not data_list:
            raise HTTPException(status_code=404, detail=f"Chat {chat_id} not found")
        
        current = data_list[0]
        # 官方文档字段名是 dataset_ids，从 datasets 列表提取 id
        dataset_ids = [ds["id"] for ds in current.get("datasets", [])]
        
        put_resp = await client.put(
            f"{RAGFLOW_BASE_URL}/api/v1/chats/{chat_id}",
            headers=HEADERS,
            json={
                "llm_id": llm_id,
                "dataset_ids": dataset_ids  # 关键：用 dataset_ids
            }
        )
        
        result = put_resp.json()
        print("=== PUT 返回 ===", result)
        
        if result.get("code") != 0:
            raise HTTPException(status_code=400, detail=result.get("message"))
        
        return {"code": 0, "msg": "Model updated successfully"}

# 2. 代理流式对话 (OpenAI 兼容接口 + reference 透传)
@app.post("/api/chat/completions/{chat_id}")
async def proxy_chat_stream(chat_id: str, request: Request):
    body = await request.json()
    messages = body.get("messages", [])
    
    if not messages:
        raise HTTPException(status_code=400, detail="Messages array is required")

    print(f"--> [POST] 发起对话流请求: {chat_id}")
    
    payload = {
        "model": "model", 
        "messages": messages,
        "stream": True,
        "extra_body": {
            "reference": True,
            "reference_metadata": {"include": True}
        }
    }

    async def stream_generator():
        async with httpx.AsyncClient(timeout=60.0) as client:
            async with client.stream(
                "POST",
                f"{RAGFLOW_BASE_URL}/api/v1/chats_openai/{chat_id}/chat/completions",
                headers=HEADERS,
                json=payload
            ) as response:
                async for chunk in response.aiter_text():
                    yield chunk

    return StreamingResponse(stream_generator(), media_type="text/event-stream")

# ============================================================
# GraphRAG 方案A：预建图谱，直接问答
# 数据集名称在 config.json 的各场景 graphrag_dataset 字段配置
# 如需换方案，只替换 trigger_graphrag 函数即可
# ============================================================

# GraphRAG 服务基础地址，各接口路径由代码拼接
GRAPHRAG_BASE_URL = config.get("graphrag_api_url", "http://10.24.116.6:8000").rstrip("/")

# 构建场景 ID → graphrag_dataset 的快速查找表，方便主流程直接取
# 例如: {"jgfh_sec": "77files_20260415", "jcsy_sec": "", ...}
GRAPHRAG_DATASET_MAP = {
    s["id"]: s.get("graphrag_dataset", "")
    for s in config.get("scenarios", [])
}

print(f"[初始化] GraphRAG 服务地址: {GRAPHRAG_BASE_URL}")
print(f"[初始化] 场景-数据集映射: {GRAPHRAG_DATASET_MAP}")


def _log(step: str, msg: str):
    """统一日志格式"""
    now = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{now}] [GraphRAG-方案A] [{step}] {msg}")


# ── 模块1：问答 + 推理步骤 ────────────────────────────────────
async def _graphrag_ask(client: httpx.AsyncClient, dataset_name: str, question: str) -> dict:
    """
    调用 POST /api/ask-question，返回完整响应。
    包含: answer / sub_questions / retrieved_triples / reasoning_steps / visualization_data
    """
    t0 = datetime.datetime.now()
    _log("问答", f"开始 | dataset: {dataset_name} | 问题: {question}")

    payload = {
        "dataset_name": dataset_name,
        "question": question
    }

    resp = await client.post(
        f"{GRAPHRAG_BASE_URL}/api/ask-question",
        json=payload,
        timeout=1200.0   # GraphRAG 推理较慢，给足时间
    )

    elapsed = (datetime.datetime.now() - t0).total_seconds()
    _log("问答", f"耗时: {elapsed:.2f}s | 状态码: {resp.status_code}")
    _log("问答", f"响应内容（前500字）: {resp.text[:500]}")

    if resp.status_code != 200:
        raise RuntimeError(f"问答接口失败，状态码 {resp.status_code}：{resp.text[:300]}")

    result = resp.json()
    _log("问答", f"完成 | answer长度: {len(result.get('answer', ''))} | 推理步骤数: {len(result.get('reasoning_steps', []))}")
    return result


# ── 模块2：获取知识图谱可视化数据 ─────────────────────────────
async def _graphrag_get_graph(client: httpx.AsyncClient, dataset_name: str) -> dict:
    """
    调用 GET /api/graph/{dataset_name}，返回 ECharts 格式的图谱数据。
    包含: nodes / links / categories / stats
    注意：图谱文件不存在时该接口会返回示例数据而不是 404，属于正常行为。
    """
    t0 = datetime.datetime.now()
    _log("图谱", f"开始获取图谱 | dataset: {dataset_name}")

    resp = await client.get(
        f"{GRAPHRAG_BASE_URL}/api/graph/{dataset_name}",
        timeout=30.0
    )

    elapsed = (datetime.datetime.now() - t0).total_seconds()
    _log("图谱", f"耗时: {elapsed:.2f}s | 状态码: {resp.status_code}")

    if resp.status_code != 200:
        _log("图谱", f"⚠️ 获取图谱失败（非致命），状态码: {resp.status_code}")
        return {}

    result = resp.json()
    stats = result.get("stats", {})
    _log("图谱", f"完成 | 节点数: {stats.get('displayed_nodes', '?')} | 边数: {stats.get('displayed_edges', '?')}")
    return result


# ── 模块3：格式化输出 ──────────────────────────────────────────
def _format_result(qa_result: dict) -> str:
    """
    将问答结果格式化为 Markdown 字符串供前端渲染。
    包含：最终答案 / 问题分解 / 推理链路 / 命中三元组
    """
    lines = []

    # —— 最终答案 ——
    answer = qa_result.get("answer", "（未返回答案）")
    lines.append("## 💡 GraphRAG 深度推理结果")
    lines.append("")
    lines.append(answer)

    # —— 问题分解（子问题列表）——
    sub_questions = qa_result.get("sub_questions", [])
    if sub_questions:
        lines.append("")
        lines.append("## 🔍 问题分解")
        for sq in sub_questions:
            q = sq.get("sub-question", sq) if isinstance(sq, dict) else str(sq)
            lines.append(f"- {q}")

    # —— IRCoT 推理思路（只展示推理步骤，不重复三元组详情）——
    reasoning_steps = qa_result.get("reasoning_steps", [])
    if reasoning_steps:
        ircot_steps = [s for s in reasoning_steps if s.get("type") == "ircot_step"]
        if ircot_steps:
            lines.append("")
            lines.append("## 🧠 推理思路")
            for step in ircot_steps[:3]:  # 最多显示3个IRCoT迭代
                step_q = step.get("question", "")
                thought = step.get("thought", "")
                if step_q:
                    lines.append(f"**（IRCoT迭代）：** {step_q}")
                if thought:
                    lines.append(f"&nbsp;&nbsp;&nbsp;&nbsp;{thought}")
            lines.append("")

    # —— 命中三元组已移至结构化展示，前端通过 sub_questions_detail 渲染 ——

    return "\n".join(lines)


# 3. 触发 GraphRAG 深度分析（方案A：预建图谱，直接问答）
@app.post("/api/graphrag/infer")
async def trigger_graphrag(request: Request):
    """
    方案A 主入口。
    前端传入: question + scenario_id（当前场景）+ chunks（可选，仅用于日志）
    后端从 config 查找对应 dataset_name，直接调用预建图谱进行问答。
    返回: {"code": 0, "data": "Markdown文本", "graph": {ECharts图谱数据}}
    """
    body = await request.json()
    question    = body.get("question", "").strip()
    scenario_id = body.get("scenario_id", "")   # 前端传当前场景ID
    chunks      = body.get("chunks", [])         # 仅用于日志，不参与GraphRAG检索

    total_t0 = datetime.datetime.now()

    _log("入口", "=" * 50)
    _log("入口", f"问题: {question}")
    _log("入口", f"场景ID: {scenario_id} | RAG知识块数量: {len(chunks)}")

    # —— 参数校验 ——
    if not question:
        _log("入口", "❌ question 为空")
        return {"code": 400, "data": "❌ 缺少必要参数：question", "graph": {}}

    # —— 从配置查找当前场景对应的 dataset_name ——
    dataset_name = GRAPHRAG_DATASET_MAP.get(scenario_id, "")
    if not dataset_name:
        _log("入口", f"⚠️ 场景 [{scenario_id}] 未配置 GraphRAG 数据集")
        return {
            "code": 404,
            "data": f"⚠️ 当前场景「{scenario_id}」尚未配置对应的 GraphRAG 知识图谱数据集。\n\n请在 `config.json` 的对应场景中填写 `graphrag_dataset` 字段。",
            "graph": {}
        }

    _log("入口", f"使用数据集: {dataset_name}")

    try:
        async with httpx.AsyncClient() as client:

            # —— 模块1：问答 + 推理步骤（必须）——
            qa_result = await _graphrag_ask(client, dataset_name, question)

            # —— 模块2：获取图谱可视化数据（可选，失败不影响主流程）——
            graph_data = {}
            try:
                graph_data = await _graphrag_get_graph(client, dataset_name)
            except Exception as ge:
                _log("图谱", f"⚠️ 获取图谱异常（非致命）: {str(ge)}")

        # —— 模块3：格式化文本结果 ——
        formatted = _format_result(qa_result)

        total_elapsed = (datetime.datetime.now() - total_t0).total_seconds()
        _log("完成", f"总耗时: {total_elapsed:.2f}s | 结果长度: {len(formatted)} 字符")

        return {
            "code": 0,
            "data": formatted,
            "graph": graph_data   # 前端暂时不用可忽略，后续加图谱可视化时直接取
        }

    except Exception as e:
        total_elapsed = (datetime.datetime.now() - total_t0).total_seconds()
        _log("异常", f"❌ 失败 | 已耗时: {total_elapsed:.2f}s | 错误: {str(e)}")
        return {
            "code": 500,
            "data": f"❌ GraphRAG 深度分析失败\n\n**错误原因：**\n```\n{str(e)}\n```\n\n**排查建议：**\n1. 确认服务运行：`{GRAPHRAG_BASE_URL}/api/status`\n2. 确认数据集存在：`{GRAPHRAG_BASE_URL}/api/datasets`\n3. 查看后端控制台日志",
            "graph": {}
        }

# ============================================================
# GraphRAG 方案B：临时上传 chunks → 建图 → 问答 → 清理
# 接口：POST /api/graphrag/infer_b
# ============================================================

GRAPHRAG_DEBUG_SAVE = False  # True=把每次 chunks 文本保存到本地，方便排查


def _log_b(step: str, msg: str):
    now = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{now}] [GraphRAG-方案B] [{step}] {msg}")


def _save_debug_text(text: str, filename: str):
    if not GRAPHRAG_DEBUG_SAVE:
        return
    try:
        save_path = os.path.join(os.path.dirname(__file__), filename)
        with open(save_path, "w", encoding="utf-8") as f:
            f.write(text)
        _log_b("调试保存", f"已保存到: {save_path}")
    except Exception as e:
        _log_b("调试保存", f"⚠️ 保存失败（非致命）: {str(e)}")


def _build_chunks_text(chunks: list) -> str:
    lines = []
    for idx, chunk in enumerate(chunks[:10], 1):
        doc_name = chunk.get("document_name", "未知文档")
        content  = chunk.get("content", "").strip()
        similarity = chunk.get("similarity", 0)
        lines.append(f"=== 知识块 {idx} | 来源: {doc_name} | 相似度: {similarity:.2%} ===")
        lines.append(content)
        lines.append("")
    return "\n".join(lines)


async def _step1_upload(client: httpx.AsyncClient, text: str, timestamp: str) -> str:
    t0 = datetime.datetime.now()
    filename = f"rag_chunks_{timestamp}.txt"
    _log_b("步骤1-上传", f"文件名: {filename}，长度: {len(text)} 字符")
    files = {"files": (filename, text.encode("utf-8"), "text/plain")}
    resp = await client.post(f"{GRAPHRAG_BASE_URL}/api/upload", files=files, timeout=30.0)
    elapsed = (datetime.datetime.now() - t0).total_seconds()
    _log_b("步骤1-上传", f"耗时: {elapsed:.2f}s | 状态码: {resp.status_code}")
    _log_b("步骤1-上传", f"响应: {resp.text[:300]}")
    if resp.status_code != 200:
        raise RuntimeError(f"上传失败，状态码 {resp.status_code}：{resp.text[:200]}")
    result = resp.json()
    if not result.get("success"):
        raise RuntimeError(f"上传接口返回失败：{result}")
    dataset_name = result.get("dataset_name", "")
    if not dataset_name:
        raise RuntimeError(f"上传成功但未返回 dataset_name：{result}")
    _log_b("步骤1-上传", f"dataset_name: {dataset_name}")
    return dataset_name


async def _step2_construct_graph(client: httpx.AsyncClient, dataset_name: str):
    t0 = datetime.datetime.now()
    _log_b("步骤2-建图", f"开始构建图谱，dataset: {dataset_name}（耗时较长，请耐心等待）")
    resp = await client.post(
        f"{GRAPHRAG_BASE_URL}/api/construct-graph",
        json={"dataset_name": dataset_name},
        timeout=300.0
    )
    elapsed = (datetime.datetime.now() - t0).total_seconds()
    _log_b("步骤2-建图", f"耗时: {elapsed:.2f}s | 状态码: {resp.status_code}")
    _log_b("步骤2-建图", f"响应: {resp.text[:300]}")
    if resp.status_code != 200:
        raise RuntimeError(f"建图失败，状态码 {resp.status_code}：{resp.text[:200]}")
    result = resp.json()
    if not result.get("success"):
        raise RuntimeError(f"建图接口返回失败：{result}")
    _log_b("步骤2-建图", f"构建完成，耗时 {elapsed:.2f}s")
    return result


async def _step3_ask_question(client: httpx.AsyncClient, dataset_name: str, question: str) -> dict:
    t0 = datetime.datetime.now()
    _log_b("步骤3-问答", f"问题: {question}")
    resp = await client.post(
        f"{GRAPHRAG_BASE_URL}/api/ask-question",
        json={"dataset_name": dataset_name, "question": question},
        timeout=120.0
    )
    elapsed = (datetime.datetime.now() - t0).total_seconds()
    _log_b("步骤3-问答", f"耗时: {elapsed:.2f}s | 状态码: {resp.status_code}")
    _log_b("步骤3-问答", f"响应（前500字）: {resp.text[:500]}")
    if resp.status_code != 200:
        raise RuntimeError(f"问答失败，状态码 {resp.status_code}：{resp.text[:200]}")
    result = resp.json()
    _log_b("步骤3-问答", f"完成，answer长度: {len(result.get('answer', ''))}")
    return result


async def _step4_cleanup(client: httpx.AsyncClient, dataset_name: str):
    t0 = datetime.datetime.now()
    _log_b("步骤4-清理", f"清理数据集: {dataset_name}")
    try:
        resp = await client.delete(f"{GRAPHRAG_BASE_URL}/api/datasets/{dataset_name}", timeout=15.0)
        elapsed = (datetime.datetime.now() - t0).total_seconds()
        _log_b("步骤4-清理", f"耗时: {elapsed:.2f}s | 状态码: {resp.status_code}")
        if resp.status_code == 200:
            _log_b("步骤4-清理", "清理成功")
        else:
            _log_b("步骤4-清理", f"⚠️ 清理失败（非致命），状态码: {resp.status_code}")
    except Exception as e:
        _log_b("步骤4-清理", f"⚠️ 清理异常（非致命）: {str(e)}")


@app.post("/api/graphrag/infer_b")
async def trigger_graphrag_b(request: Request):
    body = await request.json()
    question  = body.get("question", "").strip()
    chunks    = body.get("chunks", [])
    history   = body.get("history", [])

    total_t0  = datetime.datetime.now()
    timestamp = total_t0.strftime("%Y%m%d_%H%M%S_%f")

    _log_b("入口", "=" * 50)
    _log_b("入口", f"问题: {question} | chunks: {len(chunks)} | history: {len(history)}")

    if not question:
        return {"code": 400, "data": "❌ 缺少必要参数：question"}
    if not chunks:
        return {"code": 400, "data": "❌ 没有可用的知识块，请先通过 RAG 检索到相关内容后再触发 GraphRAG"}

    dataset_name = None
    try:
        chunks_text = _build_chunks_text(chunks)
        _log_b("准备", f"chunks文本长度: {len(chunks_text)} 字符")
        _save_debug_text(chunks_text, f"debug_chunks_{timestamp}.txt")

        async with httpx.AsyncClient() as client:
            dataset_name = await _step1_upload(client, chunks_text, timestamp)
            await _step2_construct_graph(client, dataset_name)
            qa_result = await _step3_ask_question(client, dataset_name, question)
            # 获取图谱数据（在清理之前）
            graph_data = await _graphrag_get_graph(client, dataset_name)
            await _step4_cleanup(client, dataset_name)

        formatted = _format_result(qa_result)
        total_elapsed = (datetime.datetime.now() - total_t0).total_seconds()
        _log_b("完成", f"总耗时: {total_elapsed:.2f}s | 结果长度: {len(formatted)} 字符")
        return {"code": 0, "data": formatted, "graph": graph_data}

    except Exception as e:
        total_elapsed = (datetime.datetime.now() - total_t0).total_seconds()
        _log_b("异常", f"❌ 失败 | 已耗时: {total_elapsed:.2f}s | 错误: {str(e)}")
        if dataset_name:
            try:
                async with httpx.AsyncClient() as client:
                    await _step4_cleanup(client, dataset_name)
            except Exception:
                pass
        return {
            "code": 500,
            "data": f"❌ GraphRAG 深度分析失败\n\n**错误原因：**\n```\n{str(e)}\n```\n\n**排查建议：**\n1. 确认服务运行：`{GRAPHRAG_BASE_URL}/api/status`\n2. 查看后端控制台日志\n3. 确认网络连通性"
        }


# ============================================================
# GraphRAG 方案C：临时上传 chunks → 建图 → 问答（用ask-question返回的子图）→ 清理
# 接口：POST /api/graphrag/infer_c
# 与方案B的区别：图谱数据来自 /api/ask-question 返回的 visualization_data.knowledge_graph（子图）
#                而不是整个知识库的图谱
# ============================================================

def _log_c(step: str, msg: str):
    now = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{now}] [GraphRAG-方案C] [{step}] {msg}")


def _sample_graph_by_community(graph_data: dict, max_nodes_per_comm: int = 10, max_total_nodes: int = 50) -> dict:
    """按 community 采样图谱数据，保持社区结构

    1. 按 score 从高到低排序
    2. 每个 community 最多保留 max_nodes_per_comm 个节点
    3. 总节点数不超过 max_total_nodes
    4. 边只保留两端节点都在采样结果中的
    """
    nodes = graph_data.get("nodes", [])
    links = graph_data.get("links", [])
    categories = graph_data.get("categories", [])

    if not nodes:
        return graph_data

    # 按 score 降序排序
    sorted_nodes = sorted(nodes, key=lambda n: n.get("symbolSize", 10), reverse=True)

    # 按 community 分组
    comm_nodes = {}
    for node in sorted_nodes:
        # 从 properties.members 或 node.name 推断 community
        # community 节点通常 name 很长且包含描述
        name = node.get("name", "")
        props = node.get("properties", {})
        members = props.get("members", "")

        # 社区节点：name 包含描述文本，或者 category 是 community
        if node.get("category") == "community" or (isinstance(members, str) and len(members) > 20):
            comm_key = name  # 每个社区节点独立
        else:
            # 尝试从关联的社区节点推断
            comm_key = f"_default_{node.get('category', 'other')}"

        if comm_key not in comm_nodes:
            comm_nodes[comm_key] = []
        comm_nodes[comm_key].append(node)

    # 每个 community 最多保留 max_nodes_per_comm 个节点
    sampled_node_ids = set()
    for comm_key, comm_nodelist in comm_nodes.items():
        for node in comm_nodelist[:max_nodes_per_comm]:
            sampled_node_ids.add(node["id"])
            if len(sampled_node_ids) >= max_total_nodes:
                break
        if len(sampled_node_ids) >= max_total_nodes:
            break

    # 过滤节点
    sampled_nodes = [n for n in nodes if n["id"] in sampled_node_ids]

    # 过滤边（只保留两端都在采样结果中的）
    sampled_links = [l for l in links if l.get("source") in sampled_node_ids and l.get("target") in sampled_node_ids]

    return {
        "nodes": sampled_nodes,
        "links": sampled_links,
        "categories": categories
    }


@app.post("/api/graphrag/infer_c")
async def trigger_graphrag_c(request: Request):
    body = await request.json()
    question  = body.get("question", "").strip()
    chunks    = body.get("chunks", [])
    history   = body.get("history", [])

    total_t0  = datetime.datetime.now()
    timestamp = total_t0.strftime("%Y%m%d_%H%M%S_%f")

    _log_c("入口", "=" * 50)
    _log_c("入口", f"问题: {question} | chunks: {len(chunks)} | history: {len(history)}")

    if not question:
        return {"code": 400, "data": "❌ 缺少必要参数：question"}
    if not chunks:
        return {"code": 400, "data": "❌ 没有可用的知识块，请先通过 RAG 检索到相关内容后再触发 GraphRAG"}

    dataset_name = None
    try:
        chunks_text = _build_chunks_text(chunks)
        _log_c("准备", f"chunks文本长度: {len(chunks_text)} 字符")
        _save_debug_text(chunks_text, f"debug_chunks_{timestamp}.txt")

        async with httpx.AsyncClient() as client:
            dataset_name = await _step1_upload(client, chunks_text, timestamp)
            await _step2_construct_graph(client, dataset_name)
            qa_result = await _step3_ask_question(client, dataset_name, question)

            # 【关键区别】使用 ask-question 返回的子图数据（而非整个知识库图谱）
            graph_data = qa_result.get("visualization_data", {}).get("knowledge_graph", {})
            # 确保 graph_data 有基本的结构
            if not graph_data.get("nodes"):
                graph_data = {}
            # 按 community 采样，保持社区结构（每个 community 最多 MAX_NODES_PER_COMM=10 个节点）
            graph_data = _sample_graph_by_community(graph_data, max_nodes_per_comm=10, max_total_nodes=50)
            _log_c("图谱", f"采样后节点数: {len(graph_data.get('nodes', []))} | 边数: {len(graph_data.get('links', []))}")

            await _step4_cleanup(client, dataset_name)

        formatted = _format_result(qa_result)
        # 获取 subqueries 数据（Question Decomposition 图谱）
        subqueries_data = qa_result.get("visualization_data", {}).get("subqueries", {})
        # 提取每个子问题的结构化数据（只包含前3个三元组）
        reasoning_steps = qa_result.get("reasoning_steps", [])
        sub_questions_detail = []
        for i, step in enumerate(reasoning_steps, 1):
            triples = step.get("triples", [])
            if isinstance(triples, list):
                # 对三元组按相关性排序（取前3个）
                sorted_triples = sorted(triples, key=lambda t: len(str(t)), reverse=True)[:3]
            else:
                sorted_triples = []
            sub_questions_detail.append({
                "index": i,
                "total": len(reasoning_steps),
                "question": step.get("question", ""),
                "triples": sorted_triples,
                "triples_count": len(triples) if isinstance(triples, list) else 0,
                "chunks_count": step.get("chunks_count", 0)
            })
        total_elapsed = (datetime.datetime.now() - total_t0).total_seconds()
        _log_c("完成", f"总耗时: {total_elapsed:.2f}s | 结果长度: {len(formatted)} 字符 | 子问题数: {len(sub_questions_detail)}")
        return {"code": 0, "data": formatted, "graph": graph_data, "subqueries": subqueries_data, "sub_questions_detail": sub_questions_detail}

    except Exception as e:
        total_elapsed = (datetime.datetime.now() - total_t0).total_seconds()
        _log_c("异常", f"❌ 失败 | 已耗时: {total_elapsed:.2f}s | 错误: {str(e)}")
        if dataset_name:
            try:
                async with httpx.AsyncClient() as client:
                    await _step4_cleanup(client, dataset_name)
            except Exception:
                pass
        return {
            "code": 500,
            "data": f"❌ GraphRAG 深度分析失败\n\n**错误原因：**\n```\n{str(e)}\n```\n\n**排查建议：**\n1. 确认服务运行：`{GRAPHRAG_BASE_URL}/api/status`\n2. 查看后端控制台日志\n3. 确认网络连通性"
        }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)