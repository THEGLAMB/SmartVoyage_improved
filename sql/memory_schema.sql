-- 独立记忆表，使用现有 travel_rag 数据库，不修改无用户标识的旧表。
-- DATETIME 均保存 UTC，JSON 列保存偏好值、上下文和查询参数。
CREATE TABLE IF NOT EXISTS memory_sessions (
    user_id VARCHAR(128) COLLATE utf8mb4_bin NOT NULL,
    session_id VARCHAR(128) COLLATE utf8mb4_bin NOT NULL,
    created_at DATETIME(6) NOT NULL,
    updated_at DATETIME(6) NOT NULL,
    PRIMARY KEY(user_id, session_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
CREATE TABLE IF NOT EXISTS memory_messages (
    id BIGINT NOT NULL AUTO_INCREMENT PRIMARY KEY,
    user_id VARCHAR(128) COLLATE utf8mb4_bin NOT NULL,
    session_id VARCHAR(128) COLLATE utf8mb4_bin NOT NULL,
    role VARCHAR(16) NOT NULL,
    content MEDIUMTEXT NOT NULL,
    metadata JSON NOT NULL,
    created_at DATETIME(6) NOT NULL,
    INDEX idx_messages_session(user_id, session_id, id),
    INDEX idx_messages_expiry(created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
CREATE TABLE IF NOT EXISTS memory_preferences (
    user_id VARCHAR(128) COLLATE utf8mb4_bin NOT NULL,
    preference_key VARCHAR(128) COLLATE utf8mb4_bin NOT NULL,
    preference_value JSON NOT NULL,
    updated_at DATETIME(6) NOT NULL,
    PRIMARY KEY(user_id, preference_key)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
CREATE TABLE IF NOT EXISTS memory_tasks (
    user_id VARCHAR(128) COLLATE utf8mb4_bin NOT NULL,
    session_id VARCHAR(128) COLLATE utf8mb4_bin NOT NULL,
    task_id VARCHAR(128) COLLATE utf8mb4_bin NOT NULL,
    status VARCHAR(20) NOT NULL,
    context JSON NOT NULL,
    version BIGINT NOT NULL,
    created_at DATETIME(6) NOT NULL,
    updated_at DATETIME(6) NOT NULL,
    PRIMARY KEY(user_id, session_id, task_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
CREATE TABLE IF NOT EXISTS memory_query_history (
    id BIGINT NOT NULL AUTO_INCREMENT PRIMARY KEY,
    user_id VARCHAR(128) COLLATE utf8mb4_bin NOT NULL,
    session_id VARCHAR(128) COLLATE utf8mb4_bin NOT NULL,
    intent_type VARCHAR(64) NOT NULL,
    query_text TEXT NOT NULL,
    parameters JSON NOT NULL,
    result JSON NOT NULL,
    status VARCHAR(20) NOT NULL,
    created_at DATETIME(6) NOT NULL,
    INDEX idx_history_session(user_id, session_id, id),
    INDEX idx_history_user(user_id, id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;