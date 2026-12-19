"""SmartVoyage CLI入口，直接调用ChatService。

python cli_client.py --user-id user-001 --session-id session-001
同一用户/会话标识可在重启后恢复MySQL记忆。
"""
import argparse
import json
import logging
from uuid import uuid4

from chatservice import ChatService

HELP = '''可直接输入自然语言。
/agents  查看子代理发现状态
/memory  查看对话、偏好和最近查询
/new     新建会话，保留用户偏好
/clear   确认后清空当前会话和用户偏好，并切换新会话
/retry   用同一request_id重试上一条问题，避免重复执行
/help    显示帮助
/exit    退出'''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--user-id',default='cli-user')
    parser.add_argument('--session-id',default='cli-session')
    parser.add_argument('--trace',action='store_true',help='输出Planning及Action/Observation执行信息')
    args=parser.parse_args()
    logging.basicConfig(level=logging.WARNING,format='%(levelname)s %(message)s')
    try:
        service=ChatService(args.user_id,args.session_id)
    except Exception as exc:
        print(f'初始化失败（{type(exc).__name__}），请检查MySQL、配置及DASHSCOPE_API_KEY。')
        return 1
    last_request=None
    print(f'SmartVoyage 已就绪，用户={args.user_id}，会话={service.session_id}。输入 /help 查看命令。')
    while True:
        try:
            text=input('你：').strip()
            if not text:
                continue
            if text=='/exit':
                break
            if text=='/help':
                print(HELP)
                continue
            if text=='/agents':
                service.registry.refresh()
                for agent in service.registry.describe():
                    print(f"{agent['name']}：{'已连接' if agent['available'] else '未连接'}")
                continue
            if text=='/memory':
                service.reload_memory()
                print(json.dumps({'messages':service.messages,'preferences':service.preferences,
                                  'latest_task':service.latest,'query_history':service.query_history},ensure_ascii=False,indent=2))
                continue
            if text in {'/new','/clear'}:
                if text=='/clear':
                    if input('清空当前会话和用户偏好？输入 yes 确认：').strip().lower()!='yes':
                        continue
                    service.clear_memory(include_preferences=True)
                service=ChatService(args.user_id,str(uuid4()),model=service.model,registry=service.registry)
                last_request=None
                print(f'新会话={service.session_id}，可通过 --session-id 在下次启动时恢复。')
                continue
            if text=='/retry':
                if last_request is None:
                    print('当前没有可重试的问题。')
                    continue
                question,request_id=last_request
            elif text.startswith('/'):
                print('未知命令，输入 /help 查看命令。')
                continue
            else:
                question,request_id=text,str(uuid4())
                last_request=(question,request_id)
            print('正在处理…')
            result=service.chat(question,request_id=request_id)
            print('助手：'+result['answer'])
            if result['status']!='completed':
                print(f"状态={result['status']}，请求标识={result['request_id']}")
            if args.trace:
                print(json.dumps({'plan':result.get('plan'),'steps':result.get('steps')},ensure_ascii=False,indent=2))
        except (EOFError,KeyboardInterrupt):
            print('\n已退出。')
            break
        except Exception as exc:
            print(f'处理失败（{type(exc).__name__}）。可用 /retry 核实同一请求。')
    return 0


if __name__=='__main__':
    raise SystemExit(main())