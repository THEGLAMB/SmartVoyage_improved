# SmartVoyage

基于 LangGraph、LangChain 和千问的多智能体旅行助手，支持天气、票务、租车与保险查询、旅游团语义检索和模拟预订。所有票务与预订均为演示，不发生实际出票或支付。

## 系统架构

```mermaid
flowchart TD
  UI[FastAPI Web / CLI] --> G[LangGraph 主调度]
  G -->|A2A| P[行程代理]
  G -->|A2A| T[票务代理]
  G -->|A2A| W[天气代理]
  P -->|只读咨询| T
  P -->|只读咨询| W
  T -->|只读咨询| W
  P -->|MCP| R[Milvus / MySQL]
  T -->|MCP| DB[MySQL]
  W -->|MCP| API[和风天气 / MySQL]
```

- [任务编排](LANGGRAPH.md) 支持并行查询、依赖调度、失败阻断和跨轮预订确认。
- [代理协作](A2A.md) 支持受控的跨代理委派、结构化 Artifact 和待补充任务的续接与取消。
- 三个 MCP 服务共提供 13 个工具。模拟票务预订会扣减本地样例库存。

## 快速开始

使用 Python 3.12，在项目根目录运行以下命令。

```shell
python -m pip install -r requirements.txt
python -m unittest -v test_travel_graph test_collaboration
```

测试使用本地临时端口和模拟数据，无需在线模型或业务数据库。

### 运行完整服务

1. 启动本地 MySQL 和 Milvus（默认端口 19530）。仅在全新、隔离的演示实例中执行 `sql/create_all_tables.sql` 和 `sql/insert_dec20_data.sql`。**第一个脚本会删除并重建 travel_rag 数据库，请勿在有数据的实例上运行。** 样例日期可能已过期。
2. 在启动进程的环境中设置下列变量。请勿将真实凭据提交到 Git。
3. 运行下方命令初始化旅游团向量、检查依赖并启动服务。首次向量化会将旅游团样例发送给阿里云，在线调用可能产生费用。

| 变量 | 用途 |
| --- | --- |
| DASHSCOPE_API_KEY | 千问与向量模型 |
| QWEN_MODEL | 账号可用、支持工具调用的聊天模型 |
| QWEATHER_API_HOST | 和风天气专属主机名，不含协议和路径 |
| QWEATHER_API_KEY | 和风天气密钥 |
| MYSQL_HOST / MYSQL_USER / MYSQL_PASSWORD | 数据库连接信息 |
| MILVUS_HOST | 默认 localhost |

```shell
python -c "from utils.tour_rag import initialize_tours; initialize_tours()"
python start_services.py --check
python start_services.py
```

浏览器打开 http://127.0.0.1:8080 ，或在另一个终端运行 `python cli_client.py --trace`。用 Ctrl+C 停止服务。请保持 A2A 和 MCP 端口仅在本机访问。

试试“查询北京明天的天气”或“想看雪山，帮我推荐旅游团”。如需追问续接，按提示回复“补充 明天从北京出发”。
