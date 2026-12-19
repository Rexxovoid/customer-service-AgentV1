# 可选本地 Docker Compose 部署说明

本目录及根目录 `Dockerfile`、`compose.yaml`、`.dockerignore` 为**可选本地开发部署方式**，与原本机 `uv run orderagent-web`（监听 `127.0.0.1:8000`）完全并存、互不干扰。

## 设计边界

- **仅两项服务**：Python `web`（单实例 `uvicorn --workers 1`，内置 SQLite 与进程内演化调度）+ `nginx` 反代，不引入未使用的数据库或队列组件。
- **端口与网络隔离**：`web` 仅在容器内网监听 `web:8000`，不发布宿主机端口；`nginx` 监听容器内 `8080`，仅发布到宿主机回环 `127.0.0.1:${ORDERAGENT_DOCKER_PORT:-18000}:8080`（默认 `18000`，不与本机原生 `8000` 冲突）。
- **无密钥可冒烟，不读取宿主机 `.env`**：`.dockerignore` 排除 `.env`、`runtime/`、凭据和 SQLite；`compose.yaml` 不挂宿主机 `.env` 或 `./runtime/`，运行数据隔离保存在命名卷 `orderagent_runtime` 中。

## 启动与无密钥健康检查

在仓库根目录执行（无需准备真实 API Key）：

```powershell
docker compose up -d --build
docker compose ps
Invoke-RestMethod http://127.0.0.1:18000/api/health
```

macOS / Linux 可用 `curl -sS http://127.0.0.1:18000/api/health`。预期返回 HTTP 200 及 `"status": "ok"`、`"storage": "ok"`、`"model_configured": false`、`"single_instance": true`。此时可在浏览器打开 `http://127.0.0.1:18000/` 和 `http://127.0.0.1:18000/admin` 检查页面与商品目录；发起客服对话会明确提示配置 `DEEP_API_KEY`（HTTP 503）。

如需修改宿主机端口（例如改用 `18080`）：

```powershell
$env:ORDERAGENT_DOCKER_PORT = "18080"
docker compose up -d
```

如需在容器内初始化隔离演示账号（仅写入命名卷，不影响宿主机 `runtime/`）：

```powershell
docker compose exec web orderagent-accounts init --apply
docker compose exec web orderagent-accounts init-admin --apply
```

如需在容器内启用真实模型/RAG（可选，**不建议直接复用宿主机 `.env`**），可单独创建被 `.gitignore` 忽略的 `docker.env`（仅放需要传入容器的变量）并通过额外覆盖文件或命令行注入，不要把密钥写入镜像或提交到仓库。

## 停止与回退到原生启动

默认停止并移除容器（**保留**命名卷 `orderagent_runtime` 中的数据库、账号与日志，不做任何清理或重置）：

```powershell
docker compose down
```

如需临时回退到原本机启动方式（监听 `http://127.0.0.1:8000`，使用宿主机独立 `./runtime/`）：

```powershell
uv run orderagent-web
```

命名卷 `orderagent_runtime` 与宿主机 `./runtime/` 完全隔离，默认停止操作不会删除或重置任何卷内数据。
