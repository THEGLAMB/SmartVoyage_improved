import os

project_root = os.path.dirname(os.path.abspath(__file__))

class Config:

    def __init__(self):
        # 大模型配置
        self.base_url = 'https://dashscope.aliyuncs.com/compatible-mode/v1'
        self.api_key = os.getenv('DASHSCOPE_API_KEY')
        self.model_name = os.getenv('QWEN_MODEL', 'qwen4-max')

        # 数据库配置
        self.host = os.getenv('MYSQL_HOST', 'localhost')
        self.user = os.getenv('MYSQL_USER', 'root')
        self.password = os.getenv('MYSQL_PASSWORD', '')
        self.database = 'travel_rag'

        # MySQL 连接池：每个服务进程最多同时持有 size + max_overflow 个连接。
        self.mysql_pool_size = 5          # 最多保留的空闲连接数量，按需创建
        self.mysql_pool_max_overflow = 5  # 并发峰值时临时创建的额外连接
        self.mysql_pool_timeout = 30      # 连接耗尽后等待归还的秒数
        self.mysql_pool_recycle = 1800    # 超过此存活时间的连接下次借用时重建


        # 日志配置
        self.log_file = os.path.join(project_root, 'logs', 'logs/app.log')




        # 路由：意图和对应的Agent的对应关系
        self.intent = {
            "weather": "WeatherQueryAssistant",
            "flight": "TicketAssistant",
            "train": "TicketAssistant",
            "concert": "TicketAssistant",
            "order": "TicketAssistant",
            "car_rental": "TripAssistant",
            "tour_group": "TripAssistant",
            "insurance": "TripAssistant",
            "trip_order": "TripAssistant",
        }

        self.temperature = 0.1

        # 天气数据源配置
        # 默认："database"，手动启动爬虫
        # 可选值："database"（从数据库获取） / "api"（直接从和风API获取）
        self.weather_source = "api"

        # 天气A2A代理与MCP工具服务分别监听不同端口。
        self.weather_agent_port = 9101
        self.weather_mcp_url = 'http://127.0.0.1:8001/mcp'
        self.ticket_agent_port = 9102
        self.ticket_mcp_url = 'http://127.0.0.1:8002/mcp'
        # 短期对话保留条数和有效期；偏好、任务和查询历史持久保存。
        self.chat_max_react_steps = 3
        self.chat_parallelism = 3
        self.memory_max_messages = 20
        self.memory_ttl_seconds = 3600

        self.trip_agent_port = 9103
        self.trip_mcp_url = 'http://127.0.0.1:8003/mcp'

        # 和风天气 API 配置
        self.weather_api_key = os.getenv('QWEATHER_API_KEY', '')
        self.weather_base_url = 'https://' + os.getenv('QWEATHER_API_HOST', '') + '/v7/weather/30d'
        self.weather_api_host = os.getenv('QWEATHER_API_HOST', '')
        self.weather_timezone = "Asia/Shanghai"
        # 缓存有效期一小时；常驻任务每分钟检查，仅过期时请求 API。
        self.weather_cache_ttl_seconds = 3600
        self.weather_refresh_interval_seconds = 60

        # 天气监控城市列表（城市名 -> 城市代码）
        self.weather_city_codes = {
            "北京": "101010100",
            "成都": "101270101",
            "郑州": "101180101"
        }

        # 天气定时更新调度时间（北京时间）
        self.weather_schedule_time = "01:00"

        # Milvus 向量数据库配置
        self.milvus_host = os.getenv('MILVUS_HOST', 'localhost')
        self.milvus_port = 19530
        self.milvus_database = 'default'
        self.tour_embedding_model = 'text-embedding-v3'
        self.tour_group_collection = "tour_groups"

        # Qwen Embedding API 配置
        self.embedding_url = "https://dashscope.aliyuncs.com/compatible-mode/v1/embeddings"
        self.embedding_dim = 1024
