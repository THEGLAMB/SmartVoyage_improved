"""一键启动SmartVoyage的三个MCP、三个A2A和Web服务。

双击start_all.bat，或 python start_services.py。
--check 仅检查环境，不启动服务；--web-port 可修改Web端口。
MySQL与Milvus由现有安装管理，启动前进行连接检查。
Ctrl+C关闭本次启动的所有子进程，日志保存在logs/services。
"""
import argparse
import asyncio
import importlib.util
import os
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

ROOT=Path(__file__).resolve().parent


@dataclass(frozen=True)
class Service:
    name: str
    script: str
    port: int
    kind: str
    expected: str | set
    arguments: tuple=()


def choose_python():
    path=Path.home()/'miniconda3'/'envs'/'edu_rag_bj30_py312'/'python.exe'
    return str(path) if path.is_file() else sys.executable


def mcp_port(url):
    parsed=urlsplit(url)
    if parsed.scheme!='http' or parsed.hostname not in {'localhost','127.0.0.1'} or parsed.path!='/mcp':
        raise ValueError('一键启动要求config中的MCP地址为http://localhost或127.0.0.1:端口/mcp')
    return parsed.port or 80


def services(config,web_port):
    result=[
        Service('weather-mcp','mcp_server/mcp_weather_server.py',mcp_port(config.weather_mcp_url),'mcp',
                {'list_weather_cities','get_weather','query_weather'},('--transport','streamable-http')),
        Service('ticket-mcp','mcp_server/mcp_ticket_server.py',mcp_port(config.ticket_mcp_url),'mcp',
                {'search_train_tickets','search_flight_tickets','search_concert_tickets','book_ticket'},('--transport','streamable-http')),
        Service('trip-mcp','mcp_server/mcp_trip_server.py',mcp_port(config.trip_mcp_url),'mcp',
                {'search_car_rentals','search_insurances','search_tour_groups','book_car_rental','book_insurance','book_tour_group'},('--transport','streamable-http')),
        Service('weather-agent','a2a_server/weather_agent_server.py',config.weather_agent_port,'a2a','WeatherQueryAssistant'),
        Service('ticket-agent','a2a_server/ticket_agent_server.py',config.ticket_agent_port,'a2a','TicketAssistant'),
        Service('trip-agent','a2a_server/trip_agent_server.py',config.trip_agent_port,'a2a','TripAssistant'),
        Service('web','web_client.py',web_port,'web',''),
    ]
    ports=[service.port for service in result]
    if len(set(ports))!=len(ports) or any(type(p) is not int or not 1<=p<=65535 for p in ports):
        raise ValueError('服务端口重复或无效，请检查config和Web端口')
    return result


def port_free(port):
    # Windows使用独占绑定检测，避免多个服务共享同一端口，响应来自旧进程。
    with socket.socket() as sock:
        if os.name=='nt':
            sock.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
        try:
            sock.bind(('127.0.0.1',port))
            return True
        except OSError:
            return False


def preflight(config,items):
    required=['requests','pymysql','sqlalchemy','mcp','pymilvus','langchain','langgraph','langchain_openai',
              'python_a2a','fastapi','uvicorn','itsdangerous']
    missing=[name for name in required if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError('当前Python缺少依赖：'+', '.join(missing))
    if not config.api_key:
        raise RuntimeError('当前进程未读取到DASHSCOPE_API_KEY，请设置后重新启动')
    for service in items:
        if not (ROOT/service.script).is_file():
            raise FileNotFoundError(service.script)
        if not port_free(service.port):
            raise RuntimeError(f'端口{service.port}已被占用（{service.name}），请先关闭旧服务或调整配置')
    if not (ROOT/'static'/'index.html').is_file():
        raise FileNotFoundError('static/index.html')
    from utils.mysql_pool import get_connection
    connection=get_connection(config)
    try:
        with connection.cursor() as cur:
            cur.execute('SELECT 1')
            for table in ('train_tickets','flight_tickets','concert_tickets','car_rentals','insurances','weather_data'):
                cur.execute('SELECT 1 FROM '+table+' LIMIT 1')
    finally:
        connection.close()
    print('[OK] MySQL及业务表可访问',flush=True)
    from pymilvus import MilvusClient
    client=MilvusClient(uri=f'http://{config.milvus_host}:{config.milvus_port}',
                        db_name=config.milvus_database,timeout=5)
    try:
        if not client.has_collection(config.tour_group_collection):
            raise RuntimeError('Milvus缺少旅游团集合，请先运行mcp_trip_server.py --init-tours')
        description=client.describe_collection(config.tour_group_collection)
        vector=next((field for field in description['fields'] if field['name']=='embedding'),None)
        if not vector or int(vector['params']['dim'])!=config.embedding_dim:
            raise RuntimeError('旅游团向量维度与config不匹配')
    finally:
        client.close()
    print('[OK] Milvus及旅游团集合可访问',flush=True)
    print('[OK] 依赖、服务文件和端口检查通过',flush=True)


async def probe_mcp(service):
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client
    async with asyncio.timeout(4):
        async with streamablehttp_client(f'http://127.0.0.1:{service.port}/mcp',timeout=2) as (read,write,_):
            async with ClientSession(read,write) as session:
                await session.initialize()
                tools=await session.list_tools()
                return service.expected<={tool.name for tool in tools.tools}


def ready(service):
    if service.kind=='mcp':
        return asyncio.run(probe_mcp(service))
    import requests
    base=f'http://127.0.0.1:{service.port}'
    if service.kind=='a2a':
        response=requests.get(base+'/agent.json',params={'format':'json'},
                              headers={'Accept':'application/json'},timeout=2)
        return response.status_code==200 and response.json().get('name')==service.expected
    response=requests.get(base+'/api/agents',timeout=2)
    if response.status_code!=200:
        return False
    agents=response.json().get('data',[])
    return len(agents)==3 and all(agent.get('status')=='已连接' for agent in agents)


def stop_owned(processes):
    """只操作本启动器持有的Popen句柄，不按端口或进程名终止其他程序。"""
    for service,process,handle in reversed(processes):
        if process.poll() is None:
            try:
                if os.name=='nt':
                    process.send_signal(signal.CTRL_BREAK_EVENT)
                else:
                    process.terminate()
                process.wait(timeout=5)
            except (OSError,subprocess.TimeoutExpired):
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=5)
        handle.close()
        print(f'[停止] {service.name}',flush=True)


def supervise(items,timeout):
    processes=[]
    log_dir=ROOT/'logs'/'services'
    log_dir.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy()
    env.update(PYTHONUTF8='1',PYTHONUNBUFFERED='1')
    try:
        for service in items:
            path=log_dir/(service.name+'.log')
            handle=path.open('ab')
            handle.write(f'\n--- 启动于 {time.strftime("%Y-%m-%d %H:%M:%S")} ---\n'.encode('utf-8'))
            handle.flush()
            try:
                process=subprocess.Popen([sys.executable,str(ROOT/service.script),*service.arguments,'--port',str(service.port)],
                    cwd=str(ROOT),env=env,stdin=subprocess.DEVNULL,stdout=handle,stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name=='nt' else 0)
            except Exception:
                handle.close()
                raise
            processes.append((service,process,handle))
            print(f'[启动] {service.name} 端口={service.port} 日志={path}',flush=True)
            deadline=time.monotonic()+timeout
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f'{service.name}提前退出，退出码={process.returncode}，请查看{path}')
                try:
                    healthy=ready(service)
                except Exception:
                    healthy=False
                if healthy:
                    # 协议响应之外，还要确认本次子进程仍活着，防止误认旧监听者。
                    time.sleep(.2)
                    if process.poll() is None:
                        break
                if time.monotonic()>deadline:
                    raise TimeoutError(f'{service.name}启动超时，请查看{path}')
                time.sleep(.5)
            print(f'[就绪] {service.name}',flush=True)
        print(f'\n全部服务已启动。浏览器打开 http://127.0.0.1:{items[-1].port}',flush=True)
        print('保持此窗口运行，按Ctrl+C统一停止服务。',flush=True)
        while True:
            for service,process,_ in processes:
                if process.poll() is not None:
                    raise RuntimeError(f'{service.name}运行中退出，请检查日志；本次其他服务将一并关闭')
            time.sleep(1)
    finally:
        stop_owned(processes)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--python',default=choose_python(),help='服务所用Python解释器路径')
    parser.add_argument('--web-port',type=int,default=8080)
    parser.add_argument('--startup-timeout',type=int,default=60)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    target=Path(args.python).expanduser().resolve()
    if not target.is_file():
        parser.error('指定的Python解释器不存在')
    if target!=Path(sys.executable).resolve():
        # 同步转到Conda解释器执行，让启动器和七个子服务使用同一环境。
        return subprocess.call([str(target),str(Path(__file__).resolve()),'--python',str(target),
            '--web-port',str(args.web_port),'--startup-timeout',str(args.startup_timeout),
            *(['--check'] if args.check else [])],cwd=str(ROOT))
    if args.startup_timeout<5:
        parser.error('启动超时至少5秒')
    try:
        from config import Config
        config=Config()
        items=services(config,args.web_port)
        print('Python：'+sys.executable,flush=True)
        preflight(config,items)
        if not args.check:
            supervise(items,args.startup_timeout)
        return 0
    except KeyboardInterrupt:
        print('\n已关闭本次启动的服务。',flush=True)
        return 0
    except Exception as exc:
        print(f'[失败] {exc}',file=sys.stderr,flush=True)
        return 1


if __name__=='__main__':
    raise SystemExit(main())