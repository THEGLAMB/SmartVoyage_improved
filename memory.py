"""Orchestrator 使用的 MySQL 持久记忆，复用 utils.mysql_pool。

示例：
    memory = MemoryManager(user_id='user-1', session_id='session-1')
    memory.add_turn('明天去北京', '需要查询天气还是票务？')
    memory.set_preference('seat_type', '二等座')
    memory.update_task_context('task-1', {'city': '北京'}, status='running')
    memory.record_query('weather', '北京明天天气', parameters={'city': '北京'})
    history = memory.get_messages()

user_id 应由可信身份层提供，session_id 应由 Orchestrator 分配。
本模块只负责按标识隔离数据，不提供登录认证。新建实例可恢复已有会话。
消息按UTC存储，读取时返回带 +00:00 的ISO时间。只有短期消息有TTL和数量上限。
"""
import json
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from config import Config
from utils.mysql_pool import get_connection


class MemoryConflictError(RuntimeError):
    """任务版本已变化，调用方应重读后决定如何合并。"""


def _identifier(value, name, maximum=128):
    if not isinstance(value, str) or not value.strip() or len(value.strip()) > maximum:
        raise ValueError(f'{name}必须为1到{maximum}字符的非空字符串')
    return value.strip()


def _json(value):
    """拒绝NaN、自定义对象和超大JSON，避免非标准数据写入MySQL。"""
    result = json.dumps(value, ensure_ascii=False, allow_nan=False)
    if len(result.encode('utf-8')) > 1024 * 1024:
        raise ValueError('单个JSON值不得超过1MB')
    return result


def _utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _row(row, json_fields=()):
    result = dict(row)
    for key in json_fields:
        if isinstance(result.get(key), (str, bytes)):
            result[key] = json.loads(result[key])
    for key, value in result.items():
        if isinstance(value, datetime):
            result[key] = value.replace(tzinfo=timezone.utc).isoformat()
    return result


class MemoryManager:
    """一个实例对应一个用户会话，无本地缓存，数据以MySQL为准。

    多个实例和进程可使用同一用户会话。写消息和任务时锁定会话行，
    确保追加、裁剪及上下文合并操作不会被并发写入打断。
    """
    def __init__(self, user_id, session_id, config=None, *, max_messages=None,
                 ttl_seconds=None, initialize=True):
        self.config = config or Config()
        self.user_id = _identifier(user_id, 'user_id')
        self.session_id = _identifier(session_id, 'session_id')
        self.max_messages = max_messages if max_messages is not None else getattr(self.config, 'memory_max_messages', 20)
        self.ttl_seconds = ttl_seconds if ttl_seconds is not None else getattr(self.config, 'memory_ttl_seconds', 3600)
        if type(self.max_messages) is not int or not 1 <= self.max_messages <= 1000:
            raise ValueError('max_messages必须为1到1000的整数')
        if type(self.ttl_seconds) is not int or not 1 <= self.ttl_seconds <= 31536000:
            raise ValueError('ttl_seconds必须为1到31536000的整数')
        if initialize:
            self.initialize_schema(self.config)

    @staticmethod
    def initialize_schema(config=None):
        """幂等创建缺少的memory_*表。生产可启动时执行一次，实例传initialize=False。"""
        sql = (Path(__file__).resolve().parent / 'sql' / 'memory_schema.sql').read_text(encoding='utf-8')
        # SQL完全来自项目固定文件，先去注释后逐条执行，不启用客户端多语句模式。
        statements = '\n'.join(line for line in sql.splitlines() if not line.lstrip().startswith('--'))
        conn = get_connection(config or Config())
        try:
            with conn.cursor() as cur:
                for statement in statements.split(';'):
                    if statement.strip():
                        cur.execute(statement)
        finally:
            conn.close()

    @contextmanager
    def _transaction(self, *, lock_session=False):
        conn = get_connection(self.config)
        try:
            conn.begin()
            with conn.cursor() as cur:
                if lock_session:
                    now = _utcnow()
                    cur.execute('''INSERT INTO memory_sessions(user_id,session_id,created_at,updated_at)
                        VALUES(%s,%s,%s,%s) ON DUPLICATE KEY UPDATE updated_at=VALUES(updated_at)''',
                        (self.user_id, self.session_id, now, now))
                    cur.execute('SELECT session_id FROM memory_sessions WHERE user_id=%s AND session_id=%s FOR UPDATE',
                                (self.user_id, self.session_id))
                    cur.fetchone()
                yield cur
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _read(self, sql, params):
        conn = get_connection(self.config)
        try:
            with conn.cursor() as cur:
                cur.execute(sql, tuple(params))
                return cur.fetchall()
        finally:
            conn.close()

    def add_message(self, role, content, metadata=None):
        """追加一条消息，返回数据库消息id；metadata可保存工具标识等JSON对象。"""
        return self.add_messages([{'role': role, 'content': content, 'metadata': metadata or {}}])[0]

    def add_turn(self, user_content, assistant_content):
        """一次事务保存完整问答，任一消息失败时整轮回滚。"""
        return self.add_messages([{'role': 'user', 'content': user_content},
                                  {'role': 'assistant', 'content': assistant_content}])

    def add_messages(self, messages):
        """批量追加并保留最近max_messages条。按消息id排序，避免同一时间戳乱序。"""
        if not isinstance(messages, list) or not 1 <= len(messages) <= self.max_messages:
            raise ValueError('messages须为非空列表，单批数量不能超过max_messages')
        prepared = []
        for message in messages:
            if not isinstance(message, dict) or message.get('role') not in {'user','assistant','system','tool'}:
                raise ValueError('role必须为user、assistant、system或tool')
            content = message.get('content')
            if not isinstance(content, str) or not content.strip() or len(content) > 100000:
                raise ValueError('消息内容须为1到100000字符')
            metadata = message.get('metadata', {})
            if not isinstance(metadata, dict):
                raise ValueError('metadata必须为JSON对象')
            prepared.append((message['role'], content, _json(metadata)))
        now = _utcnow()
        ids = []
        with self._transaction(lock_session=True) as cur:
            for role, content, metadata in prepared:
                cur.execute('''INSERT INTO memory_messages(user_id,session_id,role,content,metadata,created_at)
                    VALUES(%s,%s,%s,%s,%s,%s)''', (self.user_id,self.session_id,role,content,metadata,now))
                ids.append(cur.lastrowid)
            cur.execute('DELETE FROM memory_messages WHERE user_id=%s AND session_id=%s AND created_at<%s',
                        (self.user_id,self.session_id,now-timedelta(seconds=self.ttl_seconds)))
            cur.execute('SELECT id FROM memory_messages WHERE user_id=%s AND session_id=%s ORDER BY id DESC LIMIT 1 OFFSET %s',
                        (self.user_id,self.session_id,self.max_messages-1))
            cutoff = cur.fetchone()
            if cutoff:
                cur.execute('DELETE FROM memory_messages WHERE user_id=%s AND session_id=%s AND id<%s',
                            (self.user_id,self.session_id,cutoff['id']))
        return ids

    def get_messages(self, limit=None):
        """取有效短期消息，返回时间正序列表，适合交给Agent作为历史上下文。"""
        limit = self.max_messages if limit is None else self._limit(limit)
        rows = self._read('''SELECT id,role,content,metadata,created_at FROM memory_messages
            WHERE user_id=%s AND session_id=%s AND created_at>=%s ORDER BY id DESC LIMIT %s''',
            [self.user_id,self.session_id,_utcnow()-timedelta(seconds=self.ttl_seconds),limit])
        return [_row(row, ['metadata']) for row in reversed(rows)]

    def clear_messages(self):
        """清空当前会话的短期消息，返回删除条数。"""
        with self._transaction(lock_session=True) as cur:
            cur.execute('DELETE FROM memory_messages WHERE user_id=%s AND session_id=%s',
                        (self.user_id,self.session_id))
            return cur.rowcount

    def set_preference(self, key, value):
        """保存用户级JSON偏好，同一用户跨会话共享，None表示JSON null。"""
        key = _identifier(key, '偏好键')
        with self._transaction() as cur:
            cur.execute('''INSERT INTO memory_preferences(user_id,preference_key,preference_value,updated_at)
                VALUES(%s,%s,%s,%s) ON DUPLICATE KEY UPDATE
                preference_value=VALUES(preference_value),updated_at=VALUES(updated_at)''',
                (self.user_id,key,_json(value),_utcnow()))

    def get_preference(self, key, default=None):
        values = self.get_preferences()
        return values.get(_identifier(key, '偏好键'), default)

    def get_preferences(self):
        rows = self._read('SELECT preference_key,preference_value FROM memory_preferences WHERE user_id=%s', [self.user_id])
        return {row['preference_key']: _row(row, ['preference_value'])['preference_value'] for row in rows}

    def delete_preference(self, key):
        with self._transaction() as cur:
            cur.execute('DELETE FROM memory_preferences WHERE user_id=%s AND preference_key=%s',
                        (self.user_id,_identifier(key,'偏好键')))
            return cur.rowcount > 0

    def update_task_context(self, task_id, context, *, status=None, expected_version=None):
        """合并任务上下文的顶层键，返回完整任务记录。

        expected_version用于乐观并发检查；新任务版本视为0，成功写入后加1。
        嵌套对象按整个键替换；status省略时保留原状态，新任务默认为pending。
        """
        task_id = _identifier(task_id, 'task_id')
        if not isinstance(context, dict):
            raise ValueError('context必须为JSON对象')
        _json(context)
        if status is not None and status not in {'pending','running','completed','failed','cancelled'}:
            raise ValueError('无效任务状态')
        if expected_version is not None and (type(expected_version) is not int or expected_version < 0):
            raise ValueError('expected_version必须为非负整数')
        with self._transaction(lock_session=True) as cur:
            params = (self.user_id,self.session_id,task_id)
            cur.execute('SELECT * FROM memory_tasks WHERE user_id=%s AND session_id=%s AND task_id=%s FOR UPDATE', params)
            old = cur.fetchone()
            version = old['version'] if old else 0
            if expected_version is not None and expected_version != version:
                raise MemoryConflictError('任务上下文版本冲突，请重新读取后合并')
            merged = _row(old,['context'])['context'] if old else {}
            merged.update(context)
            now = _utcnow()
            current_status = status or (old['status'] if old else 'pending')
            cur.execute('''INSERT INTO memory_tasks(user_id,session_id,task_id,status,context,version,created_at,updated_at)
                VALUES(%s,%s,%s,%s,%s,%s,%s,%s) ON DUPLICATE KEY UPDATE
                status=VALUES(status),context=VALUES(context),version=VALUES(version),updated_at=VALUES(updated_at)''',
                (*params,current_status,_json(merged),version+1,now,now))
            cur.execute('SELECT * FROM memory_tasks WHERE user_id=%s AND session_id=%s AND task_id=%s', params)
            return _row(cur.fetchone(),['context'])

    def get_task_context(self, task_id):
        rows = self._read('SELECT * FROM memory_tasks WHERE user_id=%s AND session_id=%s AND task_id=%s',
                          [self.user_id,self.session_id,_identifier(task_id,'task_id')])
        return _row(rows[0],['context']) if rows else None

    def delete_task_context(self, task_id):
        with self._transaction(lock_session=True) as cur:
            cur.execute('DELETE FROM memory_tasks WHERE user_id=%s AND session_id=%s AND task_id=%s',
                        (self.user_id,self.session_id,_identifier(task_id,'task_id')))
            return cur.rowcount > 0

    def record_query(self, intent_type, query_text, *, parameters=None, result=None, status='success'):
        """持久记录查询或工具执行摘要。避免将密钥等敏感信息放入参数或结果。"""
        intent_type = _identifier(intent_type,'intent_type',64)
        if not isinstance(query_text,str) or not query_text.strip() or len(query_text)>10000:
            raise ValueError('query_text须为1到10000字符')
        if status not in {'success','failed','pending'}:
            raise ValueError('查询状态必须为success、failed或pending')
        if parameters is not None and not isinstance(parameters,dict):
            raise ValueError('parameters必须为JSON对象')
        with self._transaction() as cur:
            cur.execute('''INSERT INTO memory_query_history
                (user_id,session_id,intent_type,query_text,parameters,result,status,created_at)
                VALUES(%s,%s,%s,%s,%s,%s,%s,%s)''',
                (self.user_id,self.session_id,intent_type,query_text,_json(parameters or {}),_json(result),status,_utcnow()))
            return cur.lastrowid

    @staticmethod
    def _limit(value):
        if type(value) is not int or not 1 <= value <= 1000:
            raise ValueError('limit必须为1到1000的整数')
        return value

    def get_query_history(self, *, intent_type=None, limit=20, before_id=None, all_sessions=False):
        """按id倒序分页，默认仅当前会话；all_sessions=True查询当前用户全部会话。"""
        conditions, params = ['user_id=%s'], [self.user_id]
        if not all_sessions:
            conditions.append('session_id=%s')
            params.append(self.session_id)
        if intent_type is not None:
            conditions.append('intent_type=%s')
            params.append(_identifier(intent_type,'intent_type',64))
        if before_id is not None:
            if type(before_id) is not int or before_id <= 0:
                raise ValueError('before_id必须为正整数')
            conditions.append('id<%s')
            params.append(before_id)
        params.append(self._limit(limit))
        rows = self._read('SELECT * FROM memory_query_history WHERE '+' AND '.join(conditions)+' ORDER BY id DESC LIMIT %s', params)
        return [_row(row,['parameters','result']) for row in rows]

    def clear_query_history(self):
        """仅删除当前用户当前会话的查询历史。"""
        with self._transaction() as cur:
            cur.execute('DELETE FROM memory_query_history WHERE user_id=%s AND session_id=%s',
                        (self.user_id,self.session_id))
            return cur.rowcount

    def replace_preferences(self, preferences):
        """原子替换当前用户偏好，用于Web编辑器的保存全部操作。"""
        if not isinstance(preferences, dict) or len(preferences)>100:
            raise ValueError('偏好须为JSON对象，最多100项')
        prepared=[(_identifier(key,'偏好键'),_json(value)) for key,value in preferences.items()]
        with self._transaction() as cur:
            cur.execute('DELETE FROM memory_preferences WHERE user_id=%s',(self.user_id,))
            for key,value in prepared:
                cur.execute('INSERT INTO memory_preferences(user_id,preference_key,preference_value,updated_at) VALUES(%s,%s,%s,%s)',
                            (self.user_id,key,value,_utcnow()))

    def clear_session(self, *, include_preferences=False):
        """原子清理当前会话的消息、任务和查询历史，可选同时清空用户偏好。"""
        with self._transaction(lock_session=True) as cur:
            # 表名是固定白名单，用户标识始终使用参数绑定。
            for table in ('memory_messages','memory_tasks','memory_query_history'):
                cur.execute('DELETE FROM '+table+' WHERE user_id=%s AND session_id=%s',
                            (self.user_id,self.session_id))
            if include_preferences:
                cur.execute('DELETE FROM memory_preferences WHERE user_id=%s',(self.user_id,))
