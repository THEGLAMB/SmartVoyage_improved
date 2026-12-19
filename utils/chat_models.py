"""核心对话的结构化计划与ReAct控制输出。只记录执行决策，不保存模型内部思维链。"""
from typing import Literal
from pydantic import BaseModel, Field, model_validator

AgentName = Literal['WeatherQueryAssistant', 'TicketAssistant', 'TripAssistant']
Intent = Literal['weather','flight','train','concert','order','car_rental','tour_group','insurance','trip_order']


class PlanStep(BaseModel):
    id: str = Field(pattern=r'^[a-zA-Z0-9_-]{1,32}$')
    agent: AgentName
    intent: Intent
    instruction: str = Field(min_length=1, max_length=4000)
    depends_on: list[str] = Field(default_factory=list, max_length=8)
    operation: Literal['query', 'booking'] = 'query'


class TaskPlan(BaseModel):
    mode: Literal['single', 'independent', 'dependent', 'clarify', 'direct']
    steps: list[PlanStep] = Field(default_factory=list, max_length=8)
    response: str = Field(default='', max_length=4000)
    preference_updates: dict = Field(default_factory=dict)

    @model_validator(mode='after')
    def valid_graph(self):
        if self.mode in ('direct','clarify'):
            if self.steps or not self.response.strip():
                raise ValueError('direct/clarify须有response且不含步骤')
            return self
        if not self.steps:
            raise ValueError('执行计划不能为空')
        ids={s.id for s in self.steps}
        if len(ids)!=len(self.steps):
            raise ValueError('任务id重复')
        done=set()
        for step in self.steps:
            if len(set(step.depends_on))!=len(step.depends_on) or step.id in step.depends_on:
                raise ValueError('无效任务依赖')
            if not set(step.depends_on)<=ids:
                raise ValueError('未知任务依赖')
        while len(done)<len(ids):
            ready={s.id for s in self.steps if s.id not in done and set(s.depends_on)<=done}
            if not ready:
                raise ValueError('任务依赖存在循环')
            done.update(ready)
        if self.mode=='single' and len(self.steps)!=1:
            raise ValueError('单意图计划只能有一个步骤')
        if self.mode=='independent' and any(s.depends_on for s in self.steps):
            raise ValueError('独立任务不能含依赖')
        return self


class ReactDecision(BaseModel):
    action: Literal['call_agent','finish','clarify']
    instruction: str = Field(default='', max_length=6000)
    response: str = Field(default='', max_length=12000)