FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

RUN pip install --no-cache-dir uv \
    && groupadd --gid 10001 orderagent \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin orderagent

# 先安装锁定的运行依赖（不含 dev 依赖），利用构建缓存。
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project

# 仅复制运行所需源码、只读基础数据与合成回放案例，不打包 .env 或 runtime/。
COPY src ./src
COPY data ./data
COPY evals/evolution_cases.json ./evals/evolution_cases.json

# 使用可编辑安装保持 src/orderagent/settings.py 的 PROJECT_ROOT 指向 /app。
RUN uv sync --locked --no-dev \
    && mkdir -p /app/runtime/auth /app/runtime/chat /app/runtime/evolution /app/runtime/logs \
    && chown -R orderagent:orderagent /app/runtime

USER orderagent

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; r = urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3); sys.exit(0 if r.status == 200 else 1)"]

# 单进程 Uvicorn，兼容现有 SQLite、内存检查点与进程内演化调度；仅对容器内网监听 8000。
CMD ["uvicorn", "orderagent.web:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
