"""FastAPI 入口：页面 + 文本/JSON 批量推理 + 运行状态。

启动：
  本地：python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000
  容器：docker compose up --build
"""
from __future__ import annotations

import asyncio
import logging
import math
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import __version__, config
from .engine import InferenceService
from .streaming import ndjson_stream

logger = logging.getLogger("defect-lora")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")

service: InferenceService | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global service
    logger.info("加载模型配置 %s", config.MODEL_CONFIG_PATH)
    service = InferenceService(
        model_config_path=config.MODEL_CONFIG_PATH,
        registry_path=config.REGISTRY_PATH,
        weights_dir=config.WEIGHTS_DIR,
    )
    logger.info("共享底模就绪: %s W=%s", service.base.file, service.base.W.shape)
    for item in service.manager.registry_view():
        logger.info("注册表产线 %-12s -> %s exists=%s%s",
                    item["line"], item["file"], item["file_exists"],
                    f" ({item['size_bytes']} bytes)" if item["file_exists"] else "  <-- 缺失")
    logger.info("服务启动完成，页面: http://%s:%s/", config.HOST, config.PORT)
    yield


app = FastAPI(
    title="多产线缺陷分类 LoRA 推理平台",
    version=__version__,
    description=("共享 NumPy 线性分类底模 + 每产线独立 LoRA；每批一次底模前向，LoRA 单槽锁保护。"
                 "页面走 /api/predict/stream/text 逐产线组 NDJSON 出分（算完即填原行、发送不占槽、预取≤1、可中断）；"
                 "原 /api/predict/text 与 /api/predict 阻塞 JSON 接口及分数保持不变。"),
    lifespan=lifespan,
)


class TextRequest(BaseModel):
    text: str = Field(..., description="多行粘贴文本：每行 产线名 + 16 维特征向量")


class StreamTextRequest(TextRequest):
    group_delay_ms: float | None = Field(
        default=None, ge=0, le=10000,
        description="逐组出分组间演示延时（毫秒）；缺省用服务端 GROUP_DELAY_MS")


class RowInput(BaseModel):
    line: str = Field(default="", description="产线名，需在 adapters.json 注册")
    features: list[Any] = Field(default_factory=list, description="特征向量（长度 16 的数字数组）")


class RowsRequest(BaseModel):
    rows: list[RowInput] = Field(default_factory=list)


class StreamAnyRequest(BaseModel):
    """统一流式入参：text（粘贴文本）或 rows（结构化行）二选一。"""

    text: str | None = Field(default=None, description="多行粘贴文本：每行 产线名 + 16 维特征向量")
    rows: list[RowInput] | None = Field(default=None, description="结构化行数组")
    group_delay_ms: float | None = Field(default=None, ge=0, le=10000)


def _validate_text_payload(text: str) -> JSONResponse | None:
    """与 POST /api/predict/text 相同的入参校验；通过返回 None。"""
    if not text or not text.strip():
        return JSONResponse(status_code=400,
                            content={"detail": "粘贴内容为空：请输入至少一行“产线名 + 特征向量”"})
    if len(text.encode("utf-8")) > config.MAX_TEXT_BYTES:
        return JSONResponse(status_code=413,
                            content={"detail": f"文本过大，上限 {config.MAX_TEXT_BYTES} 字节"})
    line_count = sum(1 for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#"))
    if line_count > config.MAX_ROWS:
        return JSONResponse(status_code=413,
                            content={"detail": f"行数 {line_count} 超过单批上限 {config.MAX_ROWS}"})
    return None


def _validate_rows_payload(rows: list[RowInput]) -> JSONResponse | None:
    if not rows:
        return JSONResponse(status_code=400, content={"detail": "rows 为空：请提交至少一行"})
    if len(rows) > config.MAX_ROWS:
        return JSONResponse(status_code=413,
                            content={"detail": f"行数 {len(rows)} 超过单批上限 {config.MAX_ROWS}"})
    return None


def _resolve_delay_s(client_ms: float | None) -> float:
    """逐请求延时覆盖；缺省走环境变量 GROUP_DELAY_MS，并钳制到配置上限。"""
    if client_ms is None:
        ms = config.GROUP_DELAY_MS
    else:
        ms = float(client_ms)
    if not math.isfinite(ms):
        ms = config.GROUP_DELAY_MS
    ms = min(max(ms, 0.0), config.GROUP_DELAY_MAX_MS)
    return ms / 1000.0


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(config.STATIC_DIR / "index.html", media_type="text/html; charset=utf-8")


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> JSONResponse:
    return JSONResponse(status_code=204, content=None)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "version": __version__,
        "service_loaded": service is not None,
        "feature_dim": service.dim if service else None,
    }


@app.get("/api/state")
def state() -> dict[str, Any]:
    assert service is not None, "service not initialized"
    return service.state()


@app.get("/api/example")
def example() -> dict[str, str]:
    try:
        text = config.EXAMPLE_FILE.read_text(encoding="utf-8")
    except OSError as exc:
        return JSONResponse(status_code=404, content={"detail": f"示例文件不可读: {exc}"})
    return {"text": text, "path": str(config.EXAMPLE_FILE)}


@app.post("/api/predict/text")
def predict_text(req: TextRequest) -> dict[str, Any]:
    assert service is not None, "service not initialized"
    bad = _validate_text_payload(req.text)
    if bad is not None:
        return bad
    result = service.process_text(req.text)
    logger.info("batch=%s mode=text rows=%d ok=%d failed=%d base_forward=1 adapter_loaded=%d",
                result["batch_id"], result["total_rows"], result["ok_rows"],
                result["failed_rows"], result["adapter_load_count"])
    return result


@app.post("/api/predict")
def predict_rows(req: RowsRequest) -> dict[str, Any]:
    assert service is not None, "service not initialized"
    bad = _validate_rows_payload(req.rows)
    if bad is not None:
        return bad
    result = service.process_rows([r.model_dump() for r in req.rows])
    logger.info("batch=%s mode=json rows=%d ok=%d failed=%d base_forward=1 adapter_loaded=%d",
                result["batch_id"], result["total_rows"], result["ok_rows"],
                result["failed_rows"], result["adapter_load_count"])
    return result


@app.post("/api/predict/stream/text")
@app.post("/api/predict/text/stream")  # 路径别名：与旧文本接口 /api/predict/text 同构的流式命名
async def predict_stream_text(req: StreamTextRequest, request: Request) -> StreamingResponse:
    """网页逐组出分用：NDJSON 流，每个产线组算完即推一帧；末帧 batch_done 为完整统计。

    原 /api/predict/text 阻塞 JSON 接口保持不变；本接口的 batch_done 帧与其响应同构、
    分数逐行一致。组间演示延时可用请求体 group_delay_ms 覆盖（默认 GROUP_DELAY_MS）。
    """
    assert service is not None, "service not initialized"
    bad = _validate_text_payload(req.text)
    if bad is not None:
        return bad  # type: ignore[return-value]
    delay_s = _resolve_delay_s(req.group_delay_ms)
    # 解析 + 唯一一次底模前向放到线程池，避免大文本占用事件循环
    prep = await asyncio.to_thread(service.prepare_text, req.text, "stream-text")
    logger.info("stream batch=%s mode=text groups=%d rows=%d delay_ms=%.0f",
                prep.batch_id, len(prep.groups), len(prep.parsed), delay_s * 1000.0)
    return StreamingResponse(
        ndjson_stream(request, service, prep, delay_s),
        media_type="application/x-ndjson; charset=utf-8",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@app.post("/api/predict/stream")
async def predict_stream_any(req: StreamAnyRequest, request: Request) -> StreamingResponse:
    """统一流式入口：``{"text": ...}`` 或 ``{"rows": [...]}`` 均可，协议与文本流相同。

    text 形态复用与旧 ``POST /api/predict/text`` 相同的校验；rows 形态复用
    与旧 ``POST /api/predict`` 相同的空列表/行数上限校验。
    """
    assert service is not None, "service not initialized"
    delay_s = _resolve_delay_s(req.group_delay_ms)

    if req.text is not None:
        bad = _validate_text_payload(req.text)
        if bad is not None:
            return bad  # type: ignore[return-value]
        prep = await asyncio.to_thread(service.prepare_text, req.text, "stream-text")
        mode = "stream-text"
    elif req.rows is not None:
        bad = _validate_rows_payload(req.rows)
        if bad is not None:
            return bad  # type: ignore[return-value]
        prep = await asyncio.to_thread(
            service.prepare_rows, [r.model_dump() for r in req.rows], "stream-json")
        mode = "stream-json"
    else:
        return JSONResponse(status_code=400,
                            content={"detail": "请求体需包含 text（多行文本）或 rows（结构化行数组）之一"})

    logger.info("stream batch=%s mode=%s groups=%d rows=%d delay_ms=%.0f",
                prep.batch_id, mode, len(prep.groups), len(prep.parsed), delay_s * 1000.0)
    return StreamingResponse(
        ndjson_stream(request, service, prep, delay_s),
        media_type="application/x-ndjson; charset=utf-8",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )
