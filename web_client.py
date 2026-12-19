"""SmartVoyage Web入口，对接static/index.html。

python web_client.py --port 8080
或 python -m uvicorn web_client:app --host 127.0.0.1 --port 8080

SSE在ChatService执行期间发送保活，处理完成后发送答案chunk和[DONE]。
本机签名Cookie标识匿名用户/会话；密钥保存于.web_session_secret，重启保持身份。
也可用SMARTVOYAGE_WEB_SECRET环境变量提供至少32字符的稳定密钥。
"""
import argparse
import asyncio
import json
import logging
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.middleware.sessions import SessionMiddleware
from langchain_openai import ChatOpenAI

from chatservice import ChatService
from config import Config
from memory import MemoryManager
from utils.agent_registry import AgentRegistry

ROOT=Path(__file__).resolve().parent
logger=logging.getLogger(__name__)


def load_secret():
    secret=os.getenv('SMARTVOYAGE_WEB_SECRET')
    if secret:
        if len(secret)<32:
            raise ValueError('SMARTVOYAGE_WEB_SECRET至少需要32个字符')
        return secret
    path=ROOT/'.web_session_secret'
    try:
        # 独占创建，多个进程首次启动时不会各自覆盖密钥。
        with path.open('x',encoding='ascii') as handle:
            handle.write(secrets.token_hex(32))
    except FileExistsError:
        pass
    secret=path.read_text(encoding='ascii').strip()
    if len(secret)<32:
        raise ValueError('Web会话密钥文件无效')
    return secret


class ChatRequest(BaseModel):
    message: str=Field(min_length=1,max_length=4000)
    request_id: UUID | None=None


class ProfileRequest(BaseModel):
    profile: dict=Field(default_factory=dict)


def create_app(*,service_factory=None,registry=None,secret_key=None):
    """创建应用；可注入服务工厂进行本地接口验证，生产默认使用ChatService。"""
    config=Config()

    @asynccontextmanager
    async def lifespan(app):
        app.state.capacity=asyncio.Semaphore(3)
        app.state.jobs=set()
        if service_factory is None:
            if not config.api_key:
                raise RuntimeError('请设置DASHSCOPE_API_KEY后启动Web服务')
            await run_in_threadpool(MemoryManager.initialize_schema,config)
            app.state.model=ChatOpenAI(model=config.model_name,api_key=config.api_key,
                base_url=config.base_url,temperature=0.1,timeout=45,max_retries=1)
            app.state.registry=registry or await run_in_threadpool(AgentRegistry,{
                'WeatherQueryAssistant':f'http://127.0.0.1:{config.weather_agent_port}',
                'TicketAssistant':f'http://127.0.0.1:{config.ticket_agent_port}',
                'TripAssistant':f'http://127.0.0.1:{config.trip_agent_port}'})
        else:
            app.state.registry=registry
        yield
        # 连接断开不代表已执行的模拟预订被取消，保持后台请求直到记录结果。
        if app.state.jobs:
            await asyncio.gather(*tuple(app.state.jobs),return_exceptions=True)

    app=FastAPI(title='SmartVoyage Web API',lifespan=lifespan)
    app.add_middleware(SessionMiddleware,secret_key=secret_key or load_secret(),
        session_cookie='smartvoyage_session',same_site='strict',max_age=365*24*3600)
    app.mount('/static',StaticFiles(directory=ROOT/'static'),name='static')

    @app.middleware('http')
    async def check_origin(request,call_next):
        # 同源页面可以修改当前用户记忆，拒绝其他站点携带Cookie触发写操作。
        origin=request.headers.get('origin')
        if request.method in {'POST','PUT','PATCH','DELETE'} and origin:
            source=urlsplit(origin)
            if source.netloc!=request.headers.get('host') or source.scheme!=request.url.scheme:
                return JSONResponse({'detail':'仅允许同源请求'},status_code=403)
        return await call_next(request)

    def identity(request):
        session=request.session
        if 'user_id' not in session:
            session['user_id']=str(uuid4())
        if 'session_id' not in session:
            session['session_id']=str(uuid4())
        return session['user_id'],session['session_id']

    def memory_for(user_id,session_id):
        return MemoryManager(user_id,session_id,config,initialize=False)

    def service_for(user_id,session_id):
        if service_factory is not None:
            return service_factory(user_id,session_id)
        return ChatService(user_id,session_id,config,model=app.state.model,
            registry=app.state.registry,memory=memory_for(user_id,session_id))

    @app.exception_handler(ValueError)
    async def value_error(request,exc):
        return JSONResponse({'detail':str(exc)},status_code=400)

    @app.exception_handler(TimeoutError)
    async def busy(request,exc):
        return JSONResponse({'detail':'当前会话正在处理请求，请稍后重试'},status_code=409)

    @app.get('/',include_in_schema=False)
    def home():
        return FileResponse(ROOT/'static'/'index.html')

    @app.get('/api/session')
    def session_info(request:Request):
        user_id,session_id=identity(request)
        return {'data':{'user_id':user_id,'session_id':session_id}}

    @app.get('/api/agents')
    def agents(request:Request):
        identity(request)
        return {'data':[{'name':agent['name'],'description':agent['description'],
            'skills':[skill.get('name','')+'：'+skill.get('description','') for skill in agent['skills']],
            'status':'已连接' if agent['available'] else '未连接'}
            for agent in app.state.registry.describe()]}

    @app.get('/api/memory')
    def get_memory(request:Request):
        user_id,session_id=identity(request)
        memory=memory_for(user_id,session_id)
        latest=memory.get_task_context('_orchestrator_latest')
        return {'data':{
            'short_term_messages':[{'role':row['role'],'content':row['content'],
                'timestamp':row['created_at']} for row in memory.get_messages()],
            'user_profile':memory.get_preferences(),
            'current_task':latest['context'] if latest else {},
            'entity_history':[{'type':row['intent_type'],'query':row['query_text'],
                'timestamp':row['created_at']} for row in memory.get_query_history()]}}

    @app.post('/api/memory/profile')
    def profile(body:ProfileRequest,request:Request):
        user_id,session_id=identity(request)
        service_for(user_id,session_id).replace_preferences(body.profile)
        return {'data':{'saved':True}}

    @app.post('/api/memory/clear')
    def clear(request:Request):
        user_id,session_id=identity(request)
        service_for(user_id,session_id).clear_memory(include_preferences=True)
        # 新标识使子代理也进入新会话，避免继续使用它们的进程内旧历史。
        request.session['session_id']=str(uuid4())
        return {'data':{'cleared':True,'session_id':request.session['session_id']}}

    async def execute(body,user_id,session_id,request_id):
        async with app.state.capacity:
            def work():
                return service_for(user_id,session_id).chat(body.message,request_id=request_id)
            return await run_in_threadpool(work)

    @app.post('/api/chat')
    async def chat(body:ChatRequest,request:Request):
        user_id,session_id=identity(request)
        request_id=str(body.request_id or uuid4())
        return {'data':await execute(body,user_id,session_id,request_id)}

    @app.post('/api/chat/stream')
    async def chat_stream(body:ChatRequest,request:Request):
        if not body.message.strip():
            raise HTTPException(400,'消息不能为空')
        user_id,session_id=identity(request)
        request_id=str(body.request_id or uuid4())

        def completed(task):
            app.state.jobs.discard(task)
            if not task.cancelled():
                task.exception()  # 消费断开连接后的异常，避免未处理任务警告。

        job=asyncio.create_task(execute(body,user_id,session_id,request_id))
        app.state.jobs.add(job)
        job.add_done_callback(completed)

        async def events():
            yield 'data: '+json.dumps({'request_id':request_id})+'\n\n'
            try:
                while not job.done():
                    done,_=await asyncio.wait({job},timeout=10)
                    if not done:
                        yield ': keep-alive\n\n'
                result=await asyncio.shield(job)
                yield 'data: '+json.dumps({'chunk':result['answer']},ensure_ascii=False)+'\n\n'
                yield 'data: '+json.dumps({'status':result['status'],'request_id':request_id})+'\n\n'
            except Exception as exc:
                logger.error('Web聊天失败 error=%s',type(exc).__name__)
                yield 'data: '+json.dumps({'error':'请求暂未完成，请使用原请求标识重试或核实预订结果。'},ensure_ascii=False)+'\n\n'
            yield 'data: [DONE]\n\n'

        return StreamingResponse(events(),media_type='text/event-stream',
            headers={'Cache-Control':'no-cache','X-Accel-Buffering':'no','X-Request-ID':request_id})

    return app


app=create_app()

if __name__=='__main__':
    import uvicorn
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8080)
    args=parser.parse_args()
    uvicorn.run(app,host='127.0.0.1',port=args.port)