# SmartVoyage 跨代理查询

重启三个 A2A 服务和 Web 或 CLI，原来的 MCP 服务不需要改动。
在 SmartVoyage 下使用项目环境运行 `python cli_client.py --trace`。例如问“请行程助手找一个有雪山的旅游团，并咨询票务助手比较从北京出发的交通费用”。能否找到报价取决于数据库样本。模型按需调用协作工具，独立任务仍可由主图并行分派。

## 调用边界

- 行程可以查询票务和天气，票务可以查询天气，天气不委派。每次最多两跳，每个节点最多三个不同的外部问题。同一轮相同目标和规范化问题共享结果。AgentCard 版本 1.1.0 和技能校验用于兼容检查，不提供身份认证。
- 地址由本机配置提供。子代理间固定为 query，过滤 book_ 工具。主流程的确认预订仍独立执行。请勿将本地 A2A 和 MCP 端口直接暴露到公网。
- ask_weather_agent 和 ask_ticket_agent 是 LangChain 协作工具，不计入原来的 13 个 MCP 工具。咨询天气和票务等待上限分别为 45 和 75 秒，父任务仍受总超时约束。
- A2A 同步 tasks/send 使用 SDK 的 submitted、waiting 和最终状态。协作记录中的 working 指客户端等待响应。返回的 Artifact 包含 text 和 data 两个 part。CLI 查看 steps 下 observations 的 artifact，calls 展示委派链，evidence 保存来自 MCP 的原始业务结果，超过 24000 字节时省略证据并标记 truncated。
- 待补充查询返回 input-required。30 分钟内在同一会话下一条发“补充 明天从北京出发”，主图以原任务 ID 再次发送查询，复用已经完成的独立步骤。依赖信息通过 MySQL 保存，子代理历史仍在进程内。其他新问题会替换待补充状态。
- “取消任务”停止等候补充的查询，并向暂停的代理发送 tasks/cancel。不强制中断执行中的网络请求，不撤销已完成订单。模拟预订沿用“确认预订 确认码”和“取消预订”。

## 验证

在项目目录运行 `python -m unittest -v test_travel_graph test_collaboration`。测试在本地临时端口运行真实 A2A 协议，使用替身模拟在线模型、数据库和 MCP 数据，不产生订单。
