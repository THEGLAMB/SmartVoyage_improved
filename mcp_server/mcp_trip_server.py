"""行程 MCP 服务，默认端口8003，所有预订仅返回模拟结果。

python mcp_server/mcp_trip_server.py --init-tours
python mcp_server/mcp_trip_server.py --transport streamable-http --port 8003
省略传输参数时使用 stdio。--init-tours 只初始化知识数据，完成后退出。
"""
import argparse
import json
import logging
import math
import sys
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Literal

from mcp.server.fastmcp import FastMCP

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from config import Config
from utils.mysql_pool import get_connection
from utils.tour_rag import initialize_tours, ready_client, search, generate_answer

config = Config()
logger = logging.getLogger(__name__)
mcp = FastMCP('SmartVoyageTrips', host='127.0.0.1', port=8003,
    instructions='租车/保险从数据库查询，旅游团用自然语言语义检索。先展示查询结果，用户确认后调用预订工具。预订为模拟返回，不扣库存、不创建实际订单。')


def text(value, name, length=100):
    if not isinstance(value, str) or not value.strip() or len(value.strip()) > length:
        raise ValueError(f'{name}不能为空且长度不得超过{length}')
    return value.strip()


def valid_date(value):
    try:
        result = date.fromisoformat(value)
        if result.isoformat() != value:
            raise ValueError
        return result
    except (ValueError, TypeError):
        raise ValueError('日期必须为有效的 YYYY-MM-DD') from None


def positive_int(value, name, maximum=100):
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f'{name}必须为1到{maximum}的整数')
    return value


def price_bound(value):
    if value is not None and (not math.isfinite(value) or value < 0 or value > 100000000):
        raise ValueError('价格上限必须是0到100000000的有限数值')
    return value


def json_value(value):
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    raise TypeError('不支持的数据库字段类型')


def read_rows(sql, params):
    """只由固定工具构造SQL，值统一参数绑定，连接使用后归还共享连接池。"""
    conn = get_connection(config)
    try:
        with conn.cursor() as cur:
            cur.execute(sql, tuple(params))
            return json.loads(json.dumps(cur.fetchall(), default=json_value, ensure_ascii=False))
    except Exception as exc:
        logger.error('行程数据库查询失败 error=%s', type(exc).__name__)
        raise RuntimeError('行程数据库查询失败，请检查数据库连接及业务表') from None
    finally:
        conn.close()


@mcp.tool()
def search_car_rentals(pickup_city: str, pickup_date: str,
                       return_city: str | None = None, car_type: str | None = None,
                       max_price_per_day: float | None = None, limit: int = 20) -> dict:
    """查询MySQL租车数据，按取车城市/日期、还车城市、车型及日租金上限筛选。

    pickup_date 为 YYYY-MM-DD，样例数据可按历史日期查询，返回 id 用于模拟预订。
    """
    params = [text(pickup_city, '取车城市'), valid_date(pickup_date)]
    conditions = ['pickup_city=%s', 'pickup_date=%s', 'total_available>0']
    if return_city is not None:
        conditions.append('return_city=%s')
        params.append(text(return_city, '还车城市'))
    if car_type is not None:
        conditions.append('car_type=%s')
        params.append(text(car_type, '车型'))
    if max_price_per_day is not None:
        conditions.append('price_per_day<=%s')
        params.append(price_bound(max_price_per_day))
    params.append(positive_int(limit, 'limit'))
    # 仅拼接开发者写定的条件，用户输入始终放在 params 内。
    rows = read_rows('SELECT * FROM car_rentals WHERE ' + ' AND '.join(conditions)
                     + ' ORDER BY price_per_day,id LIMIT %s', params)
    return {'count': len(rows), 'items': rows}


@mcp.tool()
def search_insurances(insurance_type: str | None = None, max_price: float | None = None,
                      min_duration_days: int | None = None,
                      flight_delay: bool | None = None, limit: int = 20) -> dict:
    """查询MySQL保险产品，支持保险类型、价格上限、最低保障天数及航班延误保障。"""
    conditions, params = ['1=1'], []
    if insurance_type is not None:
        conditions.append('insurance_type=%s')
        params.append(text(insurance_type, '保险类型'))
    if max_price is not None:
        conditions.append('price<=%s')
        params.append(price_bound(max_price))
    if min_duration_days is not None:
        conditions.append('duration_days>=%s')
        params.append(positive_int(min_duration_days, '保障天数', 36500))
    if flight_delay is not None:
        conditions.append('flight_delay=%s')
        params.append(flight_delay)
    params.append(positive_int(limit, 'limit'))
    rows = read_rows('SELECT * FROM insurances WHERE ' + ' AND '.join(conditions)
                     + ' ORDER BY price,id LIMIT %s', params)
    return {'count': len(rows), 'items': rows}


@mcp.tool()
def search_tour_groups(query: str, city: str | None = None, limit: int = 3,
                       generate_recommendation: bool = True) -> dict:
    """自然语言查询旅游团，例如“想看有雪山的地方”。

    在线向量化问题 -> Milvus相似度检索 -> 千问根据证据生成推荐（RAG）。
    返回 items、团号、行程亮点、价格、样例日期及相似度。
    generate_recommendation=false 时只返回检索结果。相似度不代表概率。
    """
    query = text(query, '旅游需求', 2000)
    if city is not None:
        city = text(city, '目的地')
    positive_int(limit, 'limit', 10)
    try:
        items = search(query, city, limit)
    except ValueError:
        raise
    except Exception as exc:
        logger.error('旅游团检索失败 error=%s', type(exc).__name__)
        raise RuntimeError('旅游团检索不可用，请检查Milvus、嵌入模型和API Key配置') from None
    result = {'count': len(items), 'items': items, 'simulation': True}
    if generate_recommendation:
        try:
            result['answer'] = generate_answer(query, items)
        except Exception as exc:
            # 生成失败仍保留真实向量检索结果，调用方可以直接展示这些证据。
            logger.error('推荐生成失败 error=%s', type(exc).__name__)
            result['answer'] = '推荐说明暂不可用，请查看返回的旅游团检索结果。'
            result['generation_status'] = 'unavailable'
    return result


@mcp.tool()
def book_car_rental(car_id: int, rental_days: int = 1, confirmed: bool = False) -> str:
    """确认后模拟预订租车。根据查询结果传入car_id，不保存订单或扣减库存。"""
    if not confirmed:
        raise ValueError('请先取得用户确认，再传 confirmed=true')
    positive_int(car_id, 'car_id', 2147483647)
    positive_int(rental_days, '租赁天数', 365)
    if not read_rows('SELECT id FROM car_rentals WHERE id=%s AND total_available>0', [car_id]):
        raise ValueError('租车产品不存在或无可用车辆')
    return '预订成功'


@mcp.tool()
def book_insurance(insurance_id: int, quantity: int = 1, confirmed: bool = False) -> str:
    """确认后模拟预订保险，根据查询结果传入insurance_id，仅返回成功提示。"""
    if not confirmed:
        raise ValueError('请先取得用户确认，再传 confirmed=true')
    positive_int(insurance_id, 'insurance_id', 2147483647)
    positive_int(quantity, '份数', 100)
    if not read_rows('SELECT id FROM insurances WHERE id=%s', [insurance_id]):
        raise ValueError('保险产品不存在')
    return '预订成功'


@mcp.tool()
def book_tour_group(tour_id: str, quantity: int = 1, confirmed: bool = False) -> str:
    """确认后按Milvus检索结果的tour_id模拟预订。样例数据不对应真实出行名额。"""
    if not confirmed:
        raise ValueError('请先取得用户确认，再传 confirmed=true')
    tour_id = text(tour_id, '团号', 64)
    positive_int(quantity, '人数', 100)
    try:
        rows = ready_client().query(collection_name=config.tour_group_collection,
            filter='tour_id == {tour_id} and remaining_seats >= {quantity}',
            filter_params={'tour_id': tour_id, 'quantity': quantity},
            output_fields=['tour_id'], consistency_level='Strong', limit=1)
    except Exception as exc:
        logger.error('旅游团校验失败 error=%s', type(exc).__name__)
        raise RuntimeError('旅游团服务暂不可用') from None
    if not rows:
        raise ValueError('旅游团不存在或样例名额不足')
    return '预订成功'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--transport', choices=['stdio', 'streamable-http'], default='stdio')
    parser.add_argument('--port', type=int, default=8003)
    parser.add_argument('--init-tours', action='store_true', help='初始化缺少的旅游团集合后退出')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format='%(asctime)s %(levelname)s %(message)s', force=True)
    if args.init_tours:
        logger.info('初始化结果 %s', initialize_tours())
    else:
        if not 1 <= args.port <= 65535:
            parser.error('端口必须在1到65535之间')
        mcp.settings.port = args.port
        logger.info('行程 MCP Server 启动 transport=%s', args.transport)
        if args.transport == 'streamable-http':
            logger.info('MCP 地址 http://127.0.0.1:%s/mcp', args.port)
        else:
            logger.info('stdio 等待客户端请求')
        mcp.run(transport=args.transport)