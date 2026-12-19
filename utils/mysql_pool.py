"""进程共享 MySQL 连接池，保留 PyMySQL 的字典游标接口。

connect() 借出连接代理，close() 归还连接，invalidate() 丢弃失效连接。
同一配置的多个 WeatherCrawler 实例共享池，每个进程拥有自己的池。
"""
import atexit
from threading import Lock

import pymysql
from sqlalchemy import event
from sqlalchemy.exc import DisconnectionError
from sqlalchemy.pool import QueuePool

_pools = {}
_registry_lock = Lock()


def _check_connection(connection, record, proxy):
    """借出前检查物理连接，失败时由 QueuePool 丢弃并重新创建。

    不在持锁或事务执行中自动重连，以免命名锁或事务随旧会话丢失。
    """
    try:
        connection.ping(reconnect=False)
    except pymysql.Error as exc:
        raise DisconnectionError('MySQL 连接已失效') from exc


def get_connection(config):
    """借出独占连接，调用方必须在 finally 中 close，不能跨线程共享。"""
    key = (
        config.host, getattr(config, 'port', 3306), config.user,
        config.password, config.database,
        getattr(config, 'mysql_pool_size', 5),
        getattr(config, 'mysql_pool_max_overflow', 5),
        getattr(config, 'mysql_pool_timeout', 30),
        getattr(config, 'mysql_pool_recycle', 1800),
    )
    with _registry_lock:
        pool = _pools.get(key)
        if pool is None:
            # 连接参数从 key 固定下来，后续 Config 对象修改不会影响既有池。
            def create_connection():
                return pymysql.connect(
                    host=key[0], port=key[1], user=key[2], password=key[3],
                    database=key[4], charset='utf8mb4',
                    cursorclass=pymysql.cursors.DictCursor,
                    connect_timeout=5, read_timeout=90, write_timeout=30,
                    autocommit=True,
                )
            pool = QueuePool(
                create_connection, pool_size=key[5], max_overflow=key[6],
                timeout=key[7], recycle=key[8], reset_on_return='rollback',
            )
            event.listen(pool, 'checkout', _check_connection)
            _pools[key] = pool
    # 等待可用连接时不占用注册锁，其他配置的池仍可正常借出连接。
    return pool.connect()


def close_pools():
    """正常退出进程时关闭池内空闲连接，不在业务请求结束时调用。"""
    with _registry_lock:
        pools = list(_pools.values())
        _pools.clear()
    for pool in pools:
        pool.dispose()


atexit.register(close_pools)
