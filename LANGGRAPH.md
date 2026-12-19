# SmartVoyage 的 LangGraph 编排

在 SmartVoyage 目录运行 `python -m unittest -v test_travel_graph` 可离线验证。
现有环境增量安装命令为 `python -m pip install -r requirements-graph.txt`。
启动仍用 start_all.bat，浏览器打开 http://127.0.0.1:8080 。

```mermaid
flowchart LR
    A[读取会话与去重] --> B[plan_turn 规划或恢复]
    B --> C[checkpoint 保存批次]
    C -->|Send| D[execute 查询或已确认预订]
    D -->|合并结果| C
    C -->|有待确认预订| E[confirm 展示指令]
    E -.下一轮确认.-> B
    C -->|全部结束| F[summarize 汇总]
```

- 并行示例：查北京明天的天气和上海明天的演唱会。独立任务通过 Send 并行派发。
- 依赖示例：先推荐一个有雪山的旅游团，再查去推荐城市的机票。下游读取上游结果，前置未完成时标记 blocked。
- 预订示例：先查票，再指定票号及数量发起模拟预订。核对内容后，下一条消息完整回复页面显示的“确认预订 八位确认码”，或回复“取消预订”。十分钟有效，其他新对话轮次会替换待确认状态。每次只确认一个步骤。子代理仍可要求补充产品信息。
- 仅主图创建的 query 消息过滤预订工具。独立访问 A2A 或 MCP 不受主图确认控制。模拟票务会修改本地模拟库存。
- MySQL 的 memory_tasks 保存批次结果及待确认指令，确认时复用已有结果。这里使用应用层恢复，没有启用 LangGraph 原生 Checkpointer 或 interrupt。进程异常中止时不自动重放未完成请求。
- ReAct 在 execute 内运行。执行状态来自 A2A 协议，如果子代理以 completed 返回追问文本，主图无法仅靠该状态判断业务是否完成。

