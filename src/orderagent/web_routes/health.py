"""健康检查路由（从 web.py 纯移动拆分，使用官方 FastAPI APIRouter）。"""

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from orderagent.web_routes import WebRuntime


def build_health_router(ctx: WebRuntime) -> APIRouter:
    router = APIRouter()

    @router.get("/api/health")
    def health_check():
        """无真实模型密钥也可验证的健康检查；核对本地SQLite连接，不暴露密钥或路径。"""
        storage_ok = True
        try:
            for store in (ctx.accounts, ctx.chats, ctx.evolution_repo):
                with store.connect() as db:
                    db.execute("SELECT 1").fetchone()
        except Exception:
            storage_ok = False
        payload = {
            "status": "ok" if storage_ok else "degraded",
            "storage": "ok" if storage_ok else "error",
            "catalog_loaded": ctx.catalog is not None,
            "model_configured": ctx.agent is not None,
            "rag_mode": "remote" if ctx.settings.ragflow_api_url else "local",
            "single_instance": True,
        }
        return JSONResponse(payload, status_code=200 if storage_ok else 503)

    return router
