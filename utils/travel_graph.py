"""LangGraph 主图。每轮重新读 MySQL，图中只传业务数据，不序列化模型或连接。"""
import logging
import time
from typing import Annotated, TypedDict

from langgraph.graph import START, END, StateGraph
from langgraph.types import Send

from utils.chat_models import TaskPlan

log = logging.getLogger(__name__)


def merge_results(old, new):
    """Send 的并行分支各自只返回一个步骤，统一在屏障处合并。"""
    if old.keys() & new.keys():
        raise ValueError("同一步骤不能重复执行")
    return {**old, **new}


class TravelState(TypedDict, total=False):
    query: str
    request_id: str
    plan: TaskPlan
    results: Annotated[dict, merge_results]
    approved: dict
    pending: dict
    answer: str
    status: str


def build_graph(service):
    """规划 → 分派 → 并行执行 → 保存进度 → 再分派或汇总。"""
    def plan_turn(state):
        text = state["query"]
        pending = service.latest.get("pending")
        # 显式续答仅重跑待补充的查询和被阻塞的后继。保留已执行预订，绝不重放。
        if pending and pending.get("kind") == "input":
            if text == "取消任务":
                # 逐层通知所有处于 input-required 的 A2A 任务，已完成的兄弟任务不取消。
                def waiting_tasks(rows):
                    for item in rows:
                        if item.get("status") == "input-required" and item.get("task_id"):
                            yield item["agent"], item["task_id"]
                            yield from waiting_tasks(item.get("children", []))
                targets = set()
                for key in pending["ids"]:
                    for obs in service.latest["steps"][key]["observations"]:
                        targets.update(waiting_tasks([obs]))
                        targets.update(waiting_tasks(obs.get("artifact", {}).get("calls", [])))
                failed = [agent for agent, tid in targets if not service.registry.cancel_waiting(agent, tid)]
                answer = "已取消待补充的查询，不影响已执行的操作。"
                if failed:
                    answer += "部分子代理未确认取消，主流程已停止。"
                return {"plan": TaskPlan(mode="direct", response=answer),
                        "approved": {"cancelled": True}}
            if text.startswith("补充 ") and text[3:].strip():
                if time.time() >= pending["expires"]:
                    return {"plan": TaskPlan(mode="clarify", response="查询已过期，请重新提问。")}
                old = service.latest
                query = old["query"] + "\n用户补充：" + text[3:].strip()
                if len(query)>3500:
                    return {"plan": TaskPlan(mode="clarify", response="上下文过长，请简要重新提问。")}
                kept = {k:v for k,v in old["steps"].items()
                        if k not in pending["ids"] and v["status"] != "blocked"}
                return {"plan": TaskPlan.model_validate(old["plan"]), "query":query,
                        "results":kept, "approved":{"resume_ids":pending["ids"]}}
            pending = None
        # 只恢复上一轮用户看过的指令，不能让模型替用户确认或重新规划订单。
        if pending and text == "取消预订":
            return {"plan": TaskPlan(mode="direct", response="已取消待确认的模拟预订。")}
        if text.startswith("确认预订 "):
            if not pending or text != pending["command"] or time.time() >= pending["expires"]:
                return {"plan": TaskPlan(mode="clarify", response="确认码无效或已过期，请重新发起预订。")}
            previous = service.latest
            # 先消费确认码，超时或崩溃后不自动重放有副作用的请求。
            service.memory.update_task_context("_orchestrator_latest", {"pending": None})
            return {"plan": TaskPlan.model_validate(previous["plan"]),
                    "results": previous["steps"], "approved": pending,
                    "query": previous["query"]}
        plan = service._plan(text)
        for key, value in plan.preference_updates.items():
            service.memory.set_preference(key, value)
        if plan.preference_updates:
            service.preferences = service.memory.get_preferences()
        return {"plan": plan}

    def checkpoint(state):
        service.memory.update_task_context(state["request_id"], {
            "plan": state["plan"].model_dump(), "steps": state.get("results", {})
        }, status="running")
        return {"status": "running"}

    def route(state):
        done = state.get("results", {})
        remaining = [s for s in state["plan"].steps if s.id not in done]
        if any(r["status"] == "needs_input" for r in done.values()):
            return "summarize"
        if not remaining:
            return "summarize"
        ready = [s for s in remaining if all(k in done for k in s.depends_on)]
        if not ready:
            raise ValueError("任务图无法继续")
        # 查询优先。一次只处理一个预订，阻塞的步骤不调用子代理。
        batch = [s for s in ready if s.operation == "query"] or ready[:1]
        sends = []
        for step in batch:
            deps = {k: done[k] for k in step.depends_on}
            if step.operation == "booking" and all(v["status"] == "completed" for v in deps.values()):
                if state.get("approved", {}).get("id") != step.id:
                    return "confirm"
            sends.append(Send("execute", {"step": step, "query": state["query"], "deps": deps,
                                          "approved": state.get("approved", {})}))
        return sends

    def confirm(state):
        done = state.get("results", {})
        step = next(s for s in state["plan"].steps if s.id not in done
                    and all(k in done for k in s.depends_on))
        deps = {k: done[k] for k in step.depends_on}
        decision = service._decide(step, state["query"], deps, [])
        if decision.action != "call_agent":
            return {"status": "needs_input", "answer": decision.response if decision.action == "clarify"
                    and decision.response else "请补充要预订的产品编号和数量。"}
        instruction = decision.instruction or step.instruction
        command = "确认预订 " + state["request_id"][:8]
        prior = "".join(r["text"] + "\n" for r in done.values())
        return {"pending": {"id": step.id, "instruction": instruction, "command": command,
                            "expires": time.time() + 600},
                "answer": prior + f"待模拟预订（尚未提交）：{instruction}\n"
                          f"请核对信息，10 分钟内回复「{command}」或「取消预订」。",
                "status": "needs_input"}

    def execute(job):
        step = job["step"]
        try:
            if any(r["status"] != "completed" for r in job["deps"].values()):
                result = {"status": "blocked", "text": "前置任务未完成，未执行此步骤。",
                          "actions": [], "observations": []}
            else:
                result = service._run_step(step, job["query"], job["deps"], job["approved"])
        except Exception:
            log.exception("步骤执行失败 step=%s", step.id)
            result = {"status": "failed", "text": "任务执行异常，请先核实结果。",
                      "actions": [], "observations": []}
        return {"results": {step.id: result}}

    def summarize(state):
        plan = state["plan"]
        results = {s.id: state["results"][s.id] for s in plan.steps if s.id in state.get("results", {})}
        if state.get("approved", {}).get("cancelled"):
            return {"status":"canceled", "answer":plan.response}
        waiting = {s.id:results[s.id] for s in plan.steps if s.id in results
                   and s.operation=="query" and results[s.id]["status"]=="needs_input"}
        if waiting:
            ids = {k:next((o["task_id"] for o in reversed(v["observations"]) if o.get("task_id")), None)
                   for k,v in waiting.items()}
            answer = "\n".join(v["text"] for v in results.values())
            return {"status":"needs_input", "pending":{"kind":"input","ids":ids,"expires":time.time()+1800},
                    "answer":answer+"\n请回复「补充 具体信息」继续，或回复「取消任务」。"}
        statuses = {v["status"] for v in results.values()}
        if plan.mode == "clarify" or "needs_input" in statuses:
            status = "needs_input"
        elif statuses == {"canceled"}:
            status = "canceled"
        elif not statuses or statuses == {"completed"}:
            status = "completed"
        else:
            status = "partial" if "completed" in statuses else "failed"
        return {"status": status, "answer": service._summarize(state["query"], plan, results)}

    graph = StateGraph(TravelState)
    for name, node in [("plan_turn", plan_turn), ("checkpoint", checkpoint),
                       ("execute", execute), ("confirm", confirm), ("summarize", summarize)]:
        graph.add_node(name, node)
    graph.add_edge(START, "plan_turn")
    graph.add_edge("plan_turn", "checkpoint")
    graph.add_conditional_edges("checkpoint", route, ["execute", "confirm", "summarize"])
    graph.add_edge("execute", "checkpoint")
    graph.add_edge("confirm", END)
    graph.add_edge("summarize", END)
    return graph.compile()

