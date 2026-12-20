"""管理员页面与经验演化后台路由（从 web.py 纯移动拆分，使用官方 FastAPI APIRouter）。"""

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from orderagent.evolution.engine import EvolutionEngine
from orderagent.evolution.rehearsal import preview_cases, rehearse
from orderagent.models import create_deepseek_model
from orderagent.repositories.support_repository import JsonSupportRepository
from orderagent.schemas.support_schema import SupportQuery
from orderagent.web_routes import (
    BrowserSession,
    LoginRequest,
    WebRuntime,
    acquire_or_conflict,
)


class EvolutionRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    min_frequency: int = Field(default=2, ge=1, le=100)
    use_llm: bool = False


class ProposalReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["preview", "publish", "reject", "rollback", "update"]
    review_note: str | None = Field(default=None, max_length=300)
    question: str | None = Field(default=None, max_length=200)
    answer: str | None = Field(default=None, max_length=2000)
    customer_reply: str | None = Field(default=None, max_length=1800)
    applicability: str | None = Field(default=None, max_length=300)
    aliases: list[str] | None = Field(default=None, max_length=20)
    required_context: list[list[str]] | None = Field(default=None, max_length=10)
    missing_information: list[str] | None = Field(default=None, max_length=10)


class WeightResetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    weight: float = Field(default=1.0, ge=0.5, le=1.5)
    lock: bool = False


class EvolutionSimulateRequest(BaseModel):
    """管理员只读沙盒试查：测试当前经验库与权重对给定症状的命中结果，不写业务状态。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    category: Literal["headphones", "mice", "keyboards"]
    issue: str = Field(min_length=1, max_length=500)
    environment: str = Field(default="", max_length=200)


def build_admin_router(ctx: WebRuntime) -> APIRouter:
    router = APIRouter()

    def current_admin(request: Request) -> BrowserSession:
        return ctx.authenticated_session(request, ctx.admin)

    def admin_overview():
        snapshot = ctx.evolution_engine.overview()
        snapshot["metrics"].update(
            auto_interval=ctx.settings.evolution_interval_seconds,
            remote_rerank=bool(
                ctx.settings.ragflow_api_url and ctx.settings.ragflow_experience_rerank
            ),
        )
        with ctx.decisions_lock:
            snapshot["recent_decisions"] = list(ctx.recent_decisions)
        return snapshot

    @router.get("/admin")
    def admin_page():
        """独立的Agent经验演化调试台页面，与购物商城前端完全分离。"""
        return FileResponse(ctx.static_dir / "admin.html")

    @router.get("/api/admin/session")
    def admin_session_info(request: Request, response: Response):
        return ctx.session_info(request, response)

    @router.post("/api/admin/login")
    def admin_login(body: LoginRequest, request: Request, response: Response):
        return ctx.login(body, request, response)

    @router.post("/api/admin/logout")
    def admin_logout(request: Request, response: Response):
        return ctx.logout(request, response)

    # ---------- 管理员：Agent 经验演化可视化后台 API ----------
    @router.get("/api/admin/evolution/overview")
    def admin_evolution_overview(_: BrowserSession = Depends(current_admin)):
        return admin_overview()

    @router.post("/api/admin/evolution/rehearse")
    def admin_evolution_rehearse(_: BrowserSession = Depends(current_admin)):
        acquire_or_conflict(ctx.evolution_lock, "经验演化分析正在运行中，请稍候。")
        try:
            return {"run": rehearse(ctx.evolution_engine), "overview": admin_overview()}
        finally:
            ctx.evolution_lock.release()

    @router.post("/api/admin/evolution/run")
    def admin_evolution_run(body: EvolutionRunRequest, _: BrowserSession = Depends(current_admin)):
        acquire_or_conflict(ctx.evolution_lock, "经验演化分析正在运行中，请稍候。")
        try:
            llm_used = False
            model = None
            if body.use_llm and ctx.settings.api_key.get_secret_value().strip():
                try:
                    model = create_deepseek_model(ctx.settings)
                    llm_used = True
                except Exception:
                    model = None
            runner = EvolutionEngine(
                ctx.issues,
                ctx.evolution_repo,
                support_knowledge_path=ctx.settings.support_path,
                model=model,
            )
            result = runner.run_evolution(
                min_frequency=body.min_frequency, use_llm=llm_used, trigger="web_admin"
            )
            refinement = result["run"]["summary"]["refinement"]
            return {
                "run": result["run"],
                "llm_fallback": bool(body.use_llm and not llm_used)
                or refinement["attempted"] > refinement["succeeded"]
                or result["run"]["summary"]["semantic"]["failed"],
                "overview": admin_overview(),
            }
        finally:
            ctx.evolution_lock.release()

    @router.post("/api/admin/evolution/proposals/{proposal_id}/review")
    def admin_evolution_review(
        proposal_id: str,
        body: ProposalReviewRequest,
        _: BrowserSession = Depends(current_admin),
    ):
        edits = {
            k: getattr(body, k)
            for k in (
                "question",
                "answer",
                "customer_reply",
                "applicability",
                "aliases",
                "required_context",
                "missing_information",
            )
            if getattr(body, k) is not None
        }
        acquire_or_conflict(ctx.evolution_lock, "正在分析经验，请稍后再试。")
        try:
            proposal = ctx.evolution_repo.review_proposal(
                proposal_id,
                body.action,
                edits=edits or None,
                review_note=body.review_note,
                preview_cases=preview_cases() if body.action == "preview" else None,
            )
        except LookupError as exc:
            raise HTTPException(404, str(exc)) from None
        except ValidationError:
            raise HTTPException(
                400, "经验字段格式不合法，请检查标题、回复及条件格式。"
            ) from None
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        finally:
            ctx.evolution_lock.release()
        extra = (
            {"holdout_preview": proposal["comparison"].pop("holdout_preview")}
            if body.action == "preview" and "holdout_preview" in proposal["comparison"]
            else {}
        )
        return {"proposal": proposal, "overview": admin_overview(), **extra}

    @router.post("/api/admin/evolution/weights/{knowledge_id}/reset")
    def admin_evolution_weight_reset(
        knowledge_id: str,
        body: WeightResetRequest,
        _: BrowserSession = Depends(current_admin),
    ):
        try:
            stat = ctx.evolution_repo.reset_weight(knowledge_id, weight=body.weight, lock=body.lock)
        except LookupError as exc:
            raise HTTPException(404, str(exc)) from None
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        return {"stat": stat, "overview": admin_overview()}

    @router.post("/api/admin/evolution/export-ragflow")
    def admin_evolution_export(_: BrowserSession = Depends(current_admin)):
        return ctx.evolution_engine.export_ragflow(
            ctx.settings.resolved_evolution_db_path().parent / "ragflow_export"
        )

    @router.post("/api/admin/evolution/simulate")
    def admin_evolution_simulate(
        body: EvolutionSimulateRequest, _: BrowserSession = Depends(current_admin)
    ):
        """只读模拟本地质量知识检索（融合已发布经验与权重），供管理员即时验证演化效果。"""
        repo = JsonSupportRepository(
            [ctx.settings.support_path], evolution_repository=ctx.evolution_repo
        )
        query = SupportQuery(
            category=body.category,
            issue=body.issue,
            environment=body.environment,
            task="quality",
        )
        matched = repo.find(query)
        weights = ctx.evolution_repo.weight_map()
        explained = (
            repo.explain_skipped_experience(query)
            if matched is None or matched.data_origin != "evolved_experience"
            else None
        )
        skip_reason = explained[0] if explained else None
        skipped_target = explained[1] if explained else None
        if matched is None:
            return {
                "matched": False,
                "result": None,
                "skip_reason": skip_reason,
                "skipped_target_knowledge_id": skipped_target,
            }
        target_id = matched.source.get("target_knowledge_id") or None
        selection_source = (
            ("evolved_target_optimization" if target_id else "evolved_new_solution")
            if matched.data_origin == "evolved_experience"
            else "local_static"
        )
        return {
            "matched": True,
            "skip_reason": skip_reason,
            "skipped_target_knowledge_id": skipped_target,
            "result": {
                "id": matched.id,
                "category": matched.category,
                "question": matched.question,
                "answer": matched.answer,
                "customer_reply": matched.customer_reply,
                "applicability": matched.applicability,
                "data_origin": matched.data_origin,
                "selection_source": selection_source,
                "target_knowledge_id": target_id,
                "handling": matched.source.get("handling", "basic_troubleshooting"),
                "weight": weights.get(matched.id, 1.0),
                "missing_information": matched.missing_information,
            },
        }

    return router
