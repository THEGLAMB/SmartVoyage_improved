"""数据库模拟票务 MCP 服务。

启动：python mcp_server/mcp_ticket_server.py --transport streamable-http --port 8002
默认 stdio 模式由 MCP 客户端启动子进程。所有日志写 stderr。
查询工具返回 ticket_id，再由调用方确认票种、票价和数量后调用 book_ticket。
此服务只写本地模拟订单和库存，不执行付款或外部购票。
"""
import argparse
import json
import logging
import sys
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

import pymysql
from mcp.server.fastmcp import FastMCP

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from config import Config
from utils.mysql_pool import get_connection

config = Config()
logger = logging.getLogger(__name__)
TicketType = Literal['train', 'flight', 'concert']
# SQL 标识符只能由服务端白名单选择，任何用户输入均通过参数绑定传递。
TICKETS = {
    'train': ('train_tickets', 'departure_time'),
    'flight': ('flight_tickets', 'departure_time'),
    'concert': ('concert_tickets', 'start_time'),
}
mcp = FastMCP('SmartVoyageTickets', host='127.0.0.1', port=8002,
    instructions='先查询票务并展示场次/车次/航班、时间、票价和数量。用户明确确认后才能调用 book_ticket。一次预订生成一个 UUID request_id，重试必须复用该值。所有订单均为本地模拟订单。')

ORDER_DDL = '''CREATE TABLE IF NOT EXISTS ticket_bookings (
    order_id CHAR(36) CHARACTER SET ascii COLLATE ascii_bin PRIMARY KEY,
    request_id CHAR(36) CHARACTER SET ascii COLLATE ascii_bin NOT NULL UNIQUE,
    ticket_type VARCHAR(16) NOT NULL,
    ticket_id INT NOT NULL,
    quantity INT NOT NULL,
    unit_price DECIMAL(10,2) NOT NULL,
    total_price DECIMAL(14,2) NOT NULL,
    status VARCHAR(20) NOT NULL,
    ticket_snapshot JSON NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4'''


def initialize():
    """仅创建模拟订单表。已有票务表和数据由项目 SQL 脚本维护。"""
    conn = get_connection(config)
    try:
        with conn.cursor() as cur:
            cur.execute(ORDER_DDL)
    finally:
        conn.close()


def json_value(value):
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        # 金额保留十进制字符串，避免浮点精度损失。
        return str(value)
    raise TypeError(f'不支持的类型 {type(value).__name__}')


def clean_result(value):
    return json.loads(json.dumps(value, default=json_value, ensure_ascii=False))


def text_param(value, name, max_length=50):
    if not isinstance(value, str) or not value.strip() or len(value.strip()) > max_length:
        raise ValueError(f'{name}不能为空且长度不得超过{max_length}')
    return value.strip()


def date_range(start_date, end_date):
    """使用半开区间查询 DATETIME，结束日期当日全天均包含。"""
    try:
        start = date.fromisoformat(start_date)
        end = date.fromisoformat(end_date or start_date)
        if start.isoformat() != start_date or (end_date and end.isoformat() != end_date):
            raise ValueError
        if start > end or (end - start).days > 365:
            raise ValueError
        return datetime.combine(start, time.min), datetime.combine(end + timedelta(days=1), time.min)
    except (ValueError, TypeError, OverflowError):
        raise ValueError('请提供有效的 YYYY-MM-DD 起止日期，开始不晚于结束，区间不超过366天') from None


def query_tickets(kind, filters, start_date, end_date, limit):
    table, time_column = TICKETS[kind]
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError('limit 必须为 1 到 100 的整数')
    start, end = date_range(start_date, end_date)
    conditions = [f'{time_column} >= %s', f'{time_column} < %s', 'remaining_seats > 0']
    params = [start, end]
    # filters 的列名由下面三个工具固定构造，不接受客户端 SQL、排序或表名。
    for column, value in filters.items():
        if value is not None:
            conditions.append(f'{column} = %s')
            params.append(text_param(value, column, 100))
    params.append(limit)
    sql = f'SELECT * FROM {table} WHERE ' + ' AND '.join(conditions) + f' ORDER BY {time_column}, id LIMIT %s'
    conn = get_connection(config)
    try:
        with conn.cursor() as cur:
            cur.execute(sql, tuple(params))
            rows = cur.fetchall()
        return clean_result({'simulation': True, 'ticket_type': kind, 'items': rows})
    except pymysql.Error as exc:
        logger.error('票务查询失败 error=%s', type(exc).__name__)
        raise RuntimeError('票务数据库暂不可用，请检查数据库及票务表') from None
    finally:
        conn.close()


@mcp.tool()
def search_train_tickets(departure_city: str, arrival_city: str, start_date: str,
                         end_date: str | None = None, seat_type: str | None = None,
                         limit: int = 20) -> dict:
    """查询模拟火车票。日期为 YYYY-MM-DD，省略结束日期则查询单日，返回 id 用于预订。"""
    return query_tickets('train', {'departure_city': text_param(departure_city, '出发城市'),
        'arrival_city': text_param(arrival_city, '到达城市'), 'seat_type': seat_type}, start_date, end_date, limit)


@mcp.tool()
def search_flight_tickets(departure_city: str, arrival_city: str, start_date: str,
                          end_date: str | None = None, cabin_type: str | None = None,
                          limit: int = 20) -> dict:
    """查询模拟飞机票，支持日期区间和舱位筛选，返回 id 用于预订。"""
    return query_tickets('flight', {'departure_city': text_param(departure_city, '出发城市'),
        'arrival_city': text_param(arrival_city, '到达城市'), 'cabin_type': cabin_type}, start_date, end_date, limit)


@mcp.tool()
def search_concert_tickets(city: str, start_date: str, end_date: str | None = None,
                           artist: str | None = None, ticket_type: str | None = None,
                           limit: int = 20) -> dict:
    """查询模拟演唱会票，可指定艺人及票档，返回 id 用于预订。"""
    return query_tickets('concert', {'city': text_param(city, '城市'), 'artist': artist,
        'ticket_type': ticket_type}, start_date, end_date, limit)


def existing_order(cur, request_id, kind, ticket_id, quantity):
    cur.execute('SELECT * FROM ticket_bookings WHERE request_id=%s', (request_id,))
    order = cur.fetchone()
    if order and (order['ticket_type'], order['ticket_id'], order['quantity']) != (kind, ticket_id, quantity):
        raise ValueError('request_id 已用于其他预订，新的预订请使用新的 UUID')
    return order


@mcp.tool()
def book_ticket(ticket_type: TicketType, ticket_id: int, quantity: int,
                request_id: str, confirmed: bool = False) -> str:
    """模拟预订火车票/飞机票/演唱会票并扣减库存，不执行外部购票或付款。

    调用前必须向用户展示查询结果并获得确认，confirmed=true 后才预订。
    ticket_type 为 train/flight/concert，ticket_id 是查询结果 id，quantity 为1到6。
    request_id 必须为调用方生成的 UUID，失败重试复用同一值，避免重复扣票。
    本地模拟预订成功后返回“预订成功”；失败时抛出对应异常。
    """
    if not confirmed:
        raise ValueError('请先向用户确认具体票务及数量，再传 confirmed=true')
    if ticket_type not in TICKETS:
        raise ValueError('票种必须为 train、flight 或 concert')
    if type(ticket_id) is not int or ticket_id <= 0 or type(quantity) is not int or not 1 <= quantity <= 6:
        raise ValueError('ticket_id 必须为正整数，quantity 必须为1到6的整数')
    try:
        request_id = str(UUID(request_id))
    except (ValueError, TypeError, AttributeError):
        raise ValueError('request_id 必须为有效 UUID') from None
    conn = get_connection(config)
    table, time_column = TICKETS[ticket_type]
    try:
        conn.begin()
        with conn.cursor() as cur:
            order = existing_order(cur, request_id, ticket_type, ticket_id, quantity)
            if order:
                conn.rollback()
                return '预订成功'
            # 行锁串行化同一库存的预订，价格以数据库值为准，禁止客户端传入金额。
            cur.execute(f'SELECT * FROM {table} WHERE id=%s FOR UPDATE', (ticket_id,))
            ticket = cur.fetchone()
            if not ticket:
                raise ValueError('票务记录不存在')
            now = datetime.now(ZoneInfo(config.weather_timezone)).replace(tzinfo=None)
            if ticket[time_column] <= now:
                raise ValueError('该车次、航班或演出已开始，无法预订')
            price = Decimal(str(ticket['price']))
            if price < 0:
                raise ValueError('票价数据异常')
            # 条件更新作为库存校验，即使并发请求也不会把剩余数量扣成负数。
            cur.execute(f'UPDATE {table} SET remaining_seats=remaining_seats-%s WHERE id=%s AND remaining_seats >= %s',
                        (quantity, ticket_id, quantity))
            if cur.rowcount != 1:
                raise ValueError('剩余票数不足')
            order_id = str(uuid4())
            cur.execute('''INSERT INTO ticket_bookings
                (order_id,request_id,ticket_type,ticket_id,quantity,unit_price,total_price,status,ticket_snapshot)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)''',
                (order_id, request_id, ticket_type, ticket_id, quantity, price, price * quantity,
                 'simulated_reserved', json.dumps(ticket, default=json_value, ensure_ascii=False)))
            cur.execute('SELECT * FROM ticket_bookings WHERE order_id=%s', (order_id,))
            order = cur.fetchone()
        conn.commit()
        return '预订成功'
    except pymysql.IntegrityError as exc:
        conn.rollback()
        # 并发重复请求可能在唯一键处冲突，回滚扣票后读取获胜请求的订单。
        if exc.args[0] == 1062:
            with conn.cursor() as cur:
                order = existing_order(cur, request_id, ticket_type, ticket_id, quantity)
            if order:
                return '预订成功'
        raise RuntimeError('订单写入冲突，请使用同一 request_id 重试') from None
    except ValueError:
        conn.rollback()
        raise
    except Exception as exc:
        conn.rollback()
        logger.error('模拟预订失败 error=%s', type(exc).__name__)
        raise RuntimeError('预订暂不可用，请使用同一 request_id 重试') from None
    finally:
        conn.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--transport', choices=['stdio', 'streamable-http'], default='stdio')
    parser.add_argument('--port', type=int, default=8002)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('端口必须在1到65535之间')
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format='%(asctime)s %(levelname)s %(message)s', force=True)
    initialize()
    mcp.settings.port = args.port
    logger.info('模拟票务 MCP 启动，transport=%s', args.transport)
    if args.transport == 'streamable-http':
        logger.info('MCP 地址 http://127.0.0.1:%s/mcp', args.port)
    else:
        logger.info('stdio 等待 MCP 客户端请求')
    mcp.run(transport=args.transport)