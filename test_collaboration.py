"""本地环回 A2A 联调。真实 SDK、HTTP、工具调度，替代在线模型及业务数据库。"""
import asyncio
import json
import unittest
from threading import Thread
from types import SimpleNamespace

from python_a2a import run_server
from werkzeug.serving import make_server
from a2a_server.weather_agent_server import WeatherAgentRuntime, WeatherAgentServer
from a2a_server.trip_agent_server import TripAgentServer
from a2a_server.ticket_agent_server import TicketAgentServer
from utils import collaboration as c
from test_travel_graph import plan
import test_travel_graph as fixtures


class CollaborationTest(unittest.TestCase):
    def test_reject_bad_paths(self):
        for path, target, op in [([c.WEATHER],c.TRIP,'query'), ([c.TICKET],c.TRIP,'query'),
                                 ([c.TRIP],c.TICKET,'booking'), ([c.TRIP]*3,c.WEATHER,'query')]:
            with self.assertRaises(ValueError):
                c.scope_for(target,'s','t',json.dumps({'operation':op,'_peer':{'path':path,'trace':'t'}}))

    def test_http_chain(self):
        config = SimpleNamespace()
        seen = []
        class Runtime(WeatherAgentRuntime):
            async def _execute(self, text, history):
                ctx = c.current.get()
                seen.append(ctx.agent)
                tools = {t.name:t for t in c.extra_tools(config)}
                if ctx.agent == c.WEATHER:
                    if 'missing' in text:
                        return await tools['request_input'].ainvoke({'question':'请提供日期'})
                    c.capture('get_weather',SimpleNamespace(isError=False,structuredContent={'city':'北京'}),'')
                    return '晴'
                name = 'ask_ticket_agent' if ctx.agent == c.TRIP else 'ask_weather_agent'
                args = {'question':'missing' if 'missing' in text else '北京明天'}
                a,b = await asyncio.gather(tools[name].ainvoke(args),tools[name].ainvoke(args))
                if a!=b:
                    raise ValueError('重复结果不一致')
                return json.loads(a)['text']
        for cls, attr in [(WeatherAgentServer,'weather'),(TicketAgentServer,'ticket'),(TripAgentServer,'trip')]:
            rt = Runtime('mock')
            self.addCleanup(rt.close)
            server = cls(rt, 9999)
            app = run_server.__globals__['create_flask_app'](server)
            http = make_server('127.0.0.1',0,app, threaded=True)
            self.addCleanup(http.server_close)
            Thread(target=http.serve_forever, daemon=True).start()
            self.addCleanup(http.shutdown)
            setattr(config,attr+'_agent_port',http.server_port)
        registry = c.AgentRegistry({c.TRIP:f'http://127.0.0.1:{config.trip_agent_port}'})
        result = registry.call(c.TRIP,'query','session')
        self.assertEqual(seen,[c.TRIP,c.TICKET,c.WEATHER])
        self.assertEqual(result['text'],'晴')
        data = result['artifact']
        self.assertEqual(data['calls'][0]['children'][0]['status'],'completed')
        self.assertEqual(data['evidence'][0]['data'][0]['data'][0]['data']['city'],'北京')
        result = registry.call(c.TRIP,'missing','session')
        self.assertEqual(result['status'],'input-required')
        self.assertEqual(result['text'],'请提供日期')
        self.assertTrue(registry.cancel_waiting(c.TRIP,result['task_id']))
        result = registry.call(c.TRIP,'missing','session')
        again = registry.call(c.TRIP,'query','session',task_id=result['task_id'])
        self.assertEqual(again['task_id'],result['task_id'])
        self.assertEqual(again['status'],'completed')

    def test_resume(self):
        f = fixtures.GraphTest()
        f.setUp()
        f.s._plan = lambda _: plan(('a',[]),('b',['a']),('book',['b']))
        f.registry.call.side_effect = [
            dict(status='completed',text='ok'),
            dict(status='input-required',text='日期？',task_id='original'),
            dict(status='completed',text='ok')]
        self.assertEqual(f.s.chat('query')['status'],'needs_input')
        f.restart()
        result = f.s.chat('补充 明天')
        self.assertIn('确认预订',result['answer'])
        self.assertEqual(f.registry.call.call_count,3)
        self.assertEqual(f.registry.call.call_args.kwargs['task_id'],'original')

    def test_cancel_nested(self):
        f = fixtures.GraphTest()
        f.setUp()
        f.s._plan = lambda _: plan(('a',[]))
        f.registry.call.return_value = dict(status='input-required',text='日期？',task_id='parent',
            artifact={'calls':[dict(status='input-required',agent=c.WEATHER,task_id='child')]})
        f.s.chat('query')
        self.assertEqual(f.s.chat('取消任务')['status'],'canceled')
        self.assertEqual(f.registry.cancel_waiting.call_count,2)

    def test_booking_has_no_peers(self):
        token = c.current.set(c.Scope(c.TRIP,'session','task',[c.TRIP],'trace'))
        try:
            self.assertEqual([t.name for t in c.extra_tools(None,booking=True)],['request_input'])
            self.assertEqual(len(c.extra_tools(None)),3)
        finally:
            c.current.reset(token)

    def test_langchain_readonly(self):
        """真实 AgentExecutor 运行，桩模型只能看到查询工具和允许的下级代理。"""
        from contextlib import asynccontextmanager
        from unittest.mock import patch, AsyncMock
        from langchain_core.runnables import RunnableLambda
        from langchain_core.messages import AIMessage
        import a2a_server.ticket_agent_server as ticket
        import a2a_server.trip_agent_server as trip

        @asynccontextmanager
        async def transport(*args, **kwargs):
            yield None,None,None

        @asynccontextmanager
        async def session(*args):
            yield client

        class Model:
            def bind_tools(self, tools):
                seen.update(t.name for t in tools)
                return RunnableLambda(lambda _: AIMessage(content='',tool_calls=[
                    dict(name='request_input',args={'question':'出发日期？'},id='q')]))

        for module, runtime, server, source in [
            (ticket,ticket.TicketAgentRuntime,ticket.TicketAgentServer,c.TRIP),
            (trip,trip.TripAgentRuntime,trip.TripAgentServer,None)]:
            seen = set()
            client = AsyncMock()
            client.list_tools.return_value = SimpleNamespace(tools=[
                SimpleNamespace(name=name,description=name,inputSchema={'type':'object','properties':{}})
                for name in module.TOOLS])
            rt = runtime('mock')
            self.addCleanup(rt.close)
            body = {'operation':'query','task_instruction':'查票'}
            if source:
                body['_peer'] = {'path':[source],'trace':'t'}
            from python_a2a import Task
            task = Task(message={'content':{'type':'text','text':json.dumps(body)}})
            with patch.object(module,'streamablehttp_client',transport), patch.object(module,'ClientSession',session), \
                    patch.object(module,'ChatOpenAI',return_value=Model()), patch.object(module.config,'api_key','test'):
                result = server(rt,9999).handle_task(task)
            self.assertEqual(result.status.state.value,'input-required')
            self.assertIn('ask_weather_agent',seen)
            self.assertFalse(any(n.startswith('book_') for n in seen))
            client.call_tool.assert_not_called()

