"""和风天气预报采集、一小时缓存及定时刷新。

查询: python utils/weather_crawler.py --city 北京
指定日期: python utils/weather_crawler.py --city 北京 --date 2026-12-16
强制刷新: python utils/weather_crawler.py --city 北京 --force
常驻定时任务: python utils/weather_crawler.py --schedule
新增城市: 在 Config.weather_city_codes 配置城市名称和 Location ID。
"""
import argparse
import hashlib
import json
import logging
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
from config import Config
from utils.mysql_pool import get_connection

logger = logging.getLogger(__name__)
FIELDS = {
    'fx_date': 'fxDate', 'sunrise': 'sunrise', 'sunset': 'sunset',
    'moonrise': 'moonrise', 'moonset': 'moonset', 'moon_phase': 'moonPhase',
    'moon_phase_icon': 'moonPhaseIcon', 'temp_max': 'tempMax', 'temp_min': 'tempMin',
    'icon_day': 'iconDay', 'text_day': 'textDay', 'icon_night': 'iconNight',
    'text_night': 'textNight', 'wind360_day': 'wind360Day', 'wind_dir_day': 'windDirDay',
    'wind_scale_day': 'windScaleDay', 'wind_speed_day': 'windSpeedDay',
    'wind360_night': 'wind360Night', 'wind_dir_night': 'windDirNight',
    'wind_scale_night': 'windScaleNight', 'wind_speed_night': 'windSpeedNight',
    'precip': 'precip', 'uv_index': 'uvIndex', 'humidity': 'humidity',
    'pressure': 'pressure', 'vis': 'vis', 'cloud': 'cloud',
}


class WeatherCrawler:
    def __init__(self, config=None):
        self.config = config or Config()
        self.zone = ZoneInfo(self.config.weather_timezone)
        self.ttl = timedelta(seconds=self.config.weather_cache_ttl_seconds)

    def now(self):
        # weather_data.update_time 使用配置时区的本地时间，MySQL DATETIME 不带时区。
        return datetime.now(self.zone).replace(tzinfo=None)

    def connect(self):
        """从进程共享池借连接，使用完 close() 归还池中。"""
        return get_connection(self.config)

    def initialize(self):
        # 仅提取原有建表语句，不执行 SQL 文件内的 DROP TABLE。
        sql = (PROJECT_DIR / 'sql' / 'create_all_tables.sql').read_text(encoding='utf-8')
        start = sql.index('CREATE TABLE IF NOT EXISTS weather_data')
        statement = sql[start:sql.index(';', start) + 1]
        connection = self.connect()
        try:
            with connection.cursor() as cursor:
                cursor.execute(statement)
        finally:
            connection.close()

    def fetch(self, city):
        location = self.config.weather_city_codes.get(city)
        if not location:
            raise ValueError(f'城市 {city} 未配置，请在 weather_city_codes 添加和风城市代码')
        if not self.config.weather_api_key:
            raise ValueError('weather_api_key 未配置')
        response = requests.get(
            self.config.weather_base_url,
            params={'location': location, 'lang': 'zh', 'unit': 'm'},
            headers={'X-QW-Api-Key': self.config.weather_api_key},
            timeout=(5, 30),
        )
        response.raise_for_status()
        payload = response.json()
        if str(payload.get('code')) != '200':
            raise RuntimeError(f'和风天气 API 返回错误码 {payload.get("code")}')
        daily = payload.get('daily')
        if not isinstance(daily, list) or not daily:
            raise RuntimeError('和风天气未返回 daily 预报数据')
        # 在修改数据库前验证预报日期，接口异常时保留上一次成功采集的数据。
        for item in daily:
            datetime.strptime(item['fxDate'], '%Y-%m-%d')
        return daily

    def get_weather(self, city, force=False, *, target_date=None):
        """返回预报列表，target_date 可传 YYYY-MM-DD 字符串或 date 对象。
        指定日期只返回当天记录，缺失或超过一小时则刷新，刷新后缺失时报错。

        MySQL 命名锁防止多个进程同时刷新同一城市。刷新失败会抛异常，
        不将过期数据当作新数据返回，也不会更新缓存时间。
        """
        city = city.strip()
        if not city or len(city) > 50:
            raise ValueError('城市名长度必须在 1 到 50 之间')
        if target_date is not None:
            if isinstance(target_date, str):
                try:
                    parsed = date.fromisoformat(target_date)
                    if parsed.isoformat() != target_date:
                        raise ValueError
                    target_date = parsed
                except ValueError:
                    raise ValueError('日期必须是有效的 YYYY-MM-DD') from None
            if isinstance(target_date, datetime) or not isinstance(target_date, date):
                raise ValueError('target_date 必须为日期字符串或 date 对象')
            if target_date < self.now().date():
                raise ValueError('预报查询请指定今天或未来日期')
        comparison = '=' if target_date is not None else '>='
        query = f'SELECT * FROM weather_data WHERE city=%s AND fx_date {comparison} %s ORDER BY fx_date'
        connection = self.connect()
        lock = 'weather:' + hashlib.sha256(city.encode()).hexdigest()[:48]
        locked = False
        try:
            with connection.cursor() as cursor:
                cursor.execute('SELECT GET_LOCK(%s, 60) AS acquired', (lock,))
                locked = cursor.fetchone()['acquired'] == 1
                if not locked:
                    raise TimeoutError('等待该城市天气刷新超时，请稍后重试')
                current = self.now()
                cursor.execute(query, (city, target_date or current.date()))
                rows = cursor.fetchall()
                fresh = rows and all(
                    row['update_time'] is not None
                    and timedelta(0) <= current - row['update_time'] <= self.ttl
                    for row in rows
                )
                if fresh and not force:
                    return rows
                daily = self.fetch(city)
                refreshed_at = self.now()
                columns = ['city', *FIELDS, 'update_time']
                sql = 'INSERT INTO weather_data (' + ','.join(columns) + ') VALUES (' + ','.join(['%s'] * len(columns)) + ')'
                values = [(city, *(item.get(key) or None for key in FIELDS.values()), refreshed_at) for item in daily]
                connection.begin()
                try:
                    # 每次原子替换该城市预报，避免保留 API 已不再返回的旧预测。
                    cursor.execute('DELETE FROM weather_data WHERE city=%s', (city,))
                    cursor.executemany(sql, values)
                    connection.commit()
                except Exception:
                    connection.rollback()
                    raise
                cursor.execute(query, (city, target_date or refreshed_at.date()))
                rows = cursor.fetchall()
                if target_date is not None and not rows:
                    dates = sorted(item['fxDate'] for item in daily)
                    raise ValueError(f'{city} 在 {target_date} 没有预报，本次可用范围为 {dates[0]} 至 {dates[-1]}')
                return rows
        finally:
            try:
                if locked:
                    with connection.cursor() as cursor:
                        cursor.execute('SELECT RELEASE_LOCK(%s) AS released', (lock,))
                        if cursor.fetchone()['released'] != 1:
                            raise RuntimeError('释放城市天气锁失败')
            except Exception:
                # 命名锁是会话级资源，rollback 无法释放。释放异常时关闭物理连接，
                # 避免后续借用者继承该锁；下次借用时连接池会重建连接。
                connection.invalidate()
                raise
            finally:
                connection.close()

    def refresh_all(self):
        for city in self.config.weather_city_codes:
            try:
                rows = self.get_weather(city)
                logger.info('%s 天气可用，共 %d 天预报', city, len(rows))
            except Exception as exc:
                logger.error('%s 采集失败 (%s)', city, type(exc).__name__)

    def run_scheduler(self):
        """常驻进程启动后立即刷新，之后按配置间隔检查缓存。Ctrl+C 退出。"""
        interval = self.config.weather_refresh_interval_seconds
        if interval <= 0:
            raise ValueError('weather_refresh_interval_seconds 必须大于零')
        while True:
            started = time.monotonic()
            self.refresh_all()
            time.sleep(max(1, interval - (time.monotonic() - started)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--city', help='查询配置中的城市')
    parser.add_argument('--date', dest='target_date', help='预报日期 YYYY-MM-DD，省略返回全部未来预报')
    parser.add_argument('--force', action='store_true', help='强制刷新指定城市')
    parser.add_argument('--schedule', action='store_true', help='持续定时检查所有配置城市')
    args = parser.parse_args()
    if args.target_date and (not args.city or args.schedule):
        parser.error('--date 必须与 --city 一起使用，不能与 --schedule 一起使用')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    crawler = WeatherCrawler()
    crawler.initialize()
    if args.schedule:
        try:
            crawler.run_scheduler()
        except KeyboardInterrupt:
            logger.info('定时采集已停止')
    elif args.city:
        print(json.dumps(crawler.get_weather(args.city, args.force, target_date=args.target_date), ensure_ascii=False, default=str, indent=2))
    else:
        crawler.refresh_all()


if __name__ == '__main__':
    main()