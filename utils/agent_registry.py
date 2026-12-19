"""子代理注册、AgentCard发现及A2A调用。模型只能选择已注册名称，不能指定任意URL。"""
import json
import logging
from uuid import uuid4
import requests

logger=logging.getLogger(__name__)


class AgentRegistry:
    def __init__(self, endpoints, timeout=130):
        self.endpoints=dict(endpoints)
        self.timeout=timeout
        self.cards={}
        self.errors={}
        self.refresh()

    def refresh(self):
        for name,url in self.endpoints.items():
            try:
                response=requests.get(url.rstrip('/')+'/agent.json',params={'format':'json'},
                                      headers={'Accept':'application/json'},timeout=(3,5),allow_redirects=False)
                response.raise_for_status()
                card=response.json()
                if card.get('name')!=name or not isinstance(card.get('skills'),list):
                    raise ValueError('AgentCard身份或技能不匹配')
                self.cards[name]=card
                self.errors.pop(name,None)
            except Exception as exc:
                self.cards.pop(name,None)
                self.errors[name]=type(exc).__name__
                logger.warning('子代理发现失败 agent=%s error=%s',name,type(exc).__name__)

    def describe(self):
        return [{'name':name,'available':name in self.cards,
                 'description':self.cards.get(name,{}).get('description',''),
                 'skills':self.cards.get(name,{}).get('skills',[])} for name in self.endpoints]

    def call(self, name, instruction, conversation_id, *, task_id=None):
        if name not in self.endpoints:
            raise ValueError('未知子代理')
        # 直接发送一次A2A请求，避免SDK在超时后自动尝试多个端点而重复执行预订。
        payload={'jsonrpc':'2.0','id':str(uuid4()),'method':'tasks/send','params':{
            'id':task_id or str(uuid4()),'sessionId':conversation_id,
            'message':{'role':'user','content':{'type':'text','text':instruction},
                       'conversation_id':conversation_id}}}
        response=requests.post(self.endpoints[name].rstrip('/')+'/a2a/tasks/send',
                               json=payload,timeout=(5,self.timeout),allow_redirects=False)
        response.raise_for_status()
        data=response.json()
        if data.get('error'):
            raise RuntimeError('A2A协议返回错误')
        task=data.get('result',data)
        parts=[part.get('text','') for artifact in task.get('artifacts',[])
               for part in artifact.get('parts',[]) if part.get('type',part.get('kind'))=='text']
        text='\n'.join(parts).strip()
        if not text:
            raise RuntimeError('子代理没有返回文本结果')
        status = task.get('status', {}).get('state', 'failed')
        result = {'status': status, 'text': text, 'task_id': task.get('id') or payload['params']['id']}
        for artifact in task.get('artifacts', []):
            for part in artifact.get('parts', []):
                if part.get('type', part.get('kind')) != 'data':
                    continue
                value = part.get('data', {})
                if (value.get('agent') != name or value.get('task_id') != result['task_id']
                        or value.get('status') != status or not isinstance(value.get('evidence'), list)):
                    raise ValueError('协作结果与代理任务不一致')
                result['artifact'] = value
        return result

    def cancel_waiting(self, agent, task_id):
        """仅对已暂停的查询调用。SDK 取消状态不会回滚已提交的写操作。"""
        try:
            url = self.endpoints[agent].rstrip('/') + '/a2a/tasks/cancel'
            response = requests.post(url, json={'jsonrpc':'2.0','id':str(uuid4()),
                'method':'tasks/cancel','params':{'id':task_id}}, timeout=(2,3), allow_redirects=False)
            response.raise_for_status()
            return response.json()['result']['status']['state'] == 'canceled'
        except (requests.RequestException, ValueError, KeyError, TypeError):
            return False
