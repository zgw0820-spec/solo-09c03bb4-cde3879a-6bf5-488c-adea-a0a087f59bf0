"""逐组流式推理：NDJSON 事件协议 + 有界预取管线 + 断开取消。

页面提交混合批后不再等整批算完：服务按“产线组”逐个产出事件，
前端收到一个组就把该组各行分数填回原输入行；坏权重/未注册组同样以
``group_result`` 事件携带逐行错误（与旧 JSON 接口的行结构完全一致）。

事件协议（HTTP 响应体为 ``application/x-ndjson``，每行一个 JSON 对象）：

    {"type": "batch_start", ...}            准备完成：解析隔离 + 底模已唯一一次前向
    {"type": "group_result", "group_index": i, "line": ...,
     "adapter_event": {...}, "rows": [...]}  一个产线组算完（行结果与 /api/predict 同构）
    {"type": "batch_done", ...}             批次收尾统计，字段与 POST /api/predict/text
                                            的完整响应同构（含 rows/counters/adapter_events）
    {"type": "error", "error": "..."}       管线内部异常（随后结束；页面按中断处理）

三条关键运行约束由本模块结构性保证：

1. 每批有效行仍只做一次底模前向——发生在 ``InferenceService.prepare_batch``；
2. 网络发送等待期间不占 LoRA 槽——每组计算走
   ``AdapterManager.apply_detached``，delta 生成后立即清空单槽；
3. 除“正在发送的一组”外最多提前算一组——worker 线程与消费协程之间用
   ``queue.Queue(maxsize=1)`` 缓冲 + ``threading.Semaphore(1)`` 信用握手：
   消费者取走第 i 组结果后才释放一个信用，worker 拿到信用才会开工第 i+2 组。

客户端断开时，断开看门狗调用 ``GroupPipeline.cancel_now()``：worker 在
下一组开工前检查取消标志，不再启动本批新的 LoRA 组；已经开工（正在做
加载/计算）的组允许跑完。页面若始终收不到 ``batch_done``，自行把本批标为中断。
"""
from __future__ import annotations

import asyncio
import json
import logging
import queue
import threading
import time
from typing import Any, AsyncIterator, Optional

from fastapi import Request

from .engine import GroupOutcome, InferenceService, PreparedBatch

logger = logging.getLogger("defect-lora.stream")


def ndjson_frame(frame: dict[str, Any]) -> str:
    """序列化为一行 NDJSON（不允许 NaN/Inf，保证前端 JSON.parse 可用）。"""
    return json.dumps(frame, ensure_ascii=False, allow_nan=False) + "\n"


class GroupPipeline:
    """单批的“计算 worker + 单槽预取缓冲 + 信用握手”管线（线程模型）。

    用法（在异步生成器中）::

        pipe = GroupPipeline(service, prep, delay_s)
        pipe.start()
        item = await asyncio.to_thread(pipe.next_outcome)  # 逐组取结果
        ...
        pipe.cancel_now()   # 断开时立刻通知 worker
        await asyncio.to_thread(pipe.shutdown, 2.0)         # 收尾线程
    """

    def __init__(self, service: InferenceService, prep: PreparedBatch,
                 delay_s: float = 0.0, tracer: Optional[list[dict[str, Any]]] = None):
        self.service = service
        self.prep = prep
        self.delay_s = max(0.0, float(delay_s))
        # tracer 仅用于交付核对/测试：记录管线关键时间点（perf_counter 时间戳）
        self.tracer: list[dict[str, Any]] = tracer if tracer is not None else []

        self._q: queue.Queue[Any] = queue.Queue(maxsize=1)
        # 信用=1：worker 每算一组前 acquire；消费者每从队列取走一组后 release。
        # 初始 1 允许第 0 组立即开工；此后 worker 永远只能领先消费者“取走”动作一组。
        self._credit = threading.Semaphore(1)
        self.cancel = threading.Event()
        self._closing = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.outcomes: list[GroupOutcome] = []
        self.error: Optional[BaseException] = None

    # ---- 观测/测试轨迹 ----
    def _trace(self, phase: str, group_index: Optional[int] = None, **extra: Any) -> None:
        rec: dict[str, Any] = {"t": time.perf_counter(), "phase": phase, "gi": group_index}
        rec.update(extra)
        self.tracer.append(rec)

    # ---- 生命周期 ----
    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._worker, name=f"lora-stream-{self.prep.batch_id[:8]}", daemon=True)
        self._thread.start()
        self._trace("pipeline_start", groups=len(self.prep.groups), delay_s=self.delay_s)

    def cancel_now(self) -> None:
        """非阻塞取消：置标志并唤醒可能阻塞在信用上的 worker（可从事件循环/看门狗调用）。"""
        self._closing.set()
        self.cancel.set()
        try:
            self._credit.release()
        except ValueError:
            pass

    def shutdown(self, join_timeout: float = 2.0) -> None:
        """取消并等待 worker 退出（已开工的组会先算完）。应在线程中调用以免阻塞事件循环。"""
        self.cancel_now()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=join_timeout)
            if thread.is_alive():
                logger.warning("batch=%s 计算 worker %.1fs 内未退出（daemon，将随进程回收）",
                               self.prep.batch_id, join_timeout)

    # ---- worker 线程 ----
    def _worker(self) -> None:
        bid = self.prep.batch_id
        try:
            for gi, plan in enumerate(self.prep.groups):
                # 组间演示延时（可被取消立即打断；它发生在“下一组开工”之前）
                if gi > 0 and self.delay_s > 0:
                    self._trace("delay_start", gi=gi, delay_s=self.delay_s)
                    if self.cancel.wait(self.delay_s):
                        self._trace("cancel_in_delay", gi=gi)
                        logger.info("stream batch=%s 在组间延时中察觉取消，剩余组不再启动", bid)
                        return
                    self._trace("delay_end", gi=gi)

                if self.cancel.is_set():
                    self._trace("skip_canceled", gi=gi)
                    logger.info("stream batch=%s 取消标志已置，跳过组 %d/%d", bid, gi + 1,
                                len(self.prep.groups))
                    return

                self._credit.acquire()
                if self.cancel.is_set():
                    self._credit.release()
                    self._trace("skip_canceled_after_credit", gi=gi)
                    return

                self._trace("compute_start", gi=gi, line=plan.line)
                outcome = self.service.compute_group(self.prep, gi)
                self._trace("compute_end", gi=gi, line=plan.line,
                            state=outcome.event.get("state"),
                            ms=outcome.compute_ms, resident_after=outcome.resident_after)
                logger.info(
                    "stream batch=%s group=%d/%d line=%s state=%s rows=%d compute_ms=%s "
                    "slot_after=%s",
                    bid, gi + 1, len(self.prep.groups), plan.line,
                    outcome.event.get("state"), len(outcome.rows), outcome.compute_ms,
                    outcome.resident_after or "EMPTY")

                # 无论是否已取消都把结果放入缓冲：已开工的组允许算完；
                # 若消费端已断开，结果随后随管线丢弃。
                self._q.put(outcome)
                self._trace("q_put", gi=gi)
        except BaseException as exc:  # noqa: BLE001 - 任何意外都要通知消费端
            self.error = exc
            self._trace("worker_error", error=repr(exc))
            logger.exception("stream batch=%s 计算 worker 异常", bid)
            try:
                self._q.put(("__error__", exc))  # type: ignore[arg-type]
            except Exception:
                pass

    # ---- 消费端（经 asyncio.to_thread 调用，阻塞但带轮询以便 close 及时返回） ----
    def next_outcome(self, poll_timeout: float = 0.2) -> Optional[GroupOutcome]:
        while not self._closing.is_set():
            try:
                item = self._q.get(timeout=poll_timeout)
            except queue.Empty:
                continue
            if isinstance(item, tuple) and item and item[0] == "__error__":
                raise item[1]  # type: ignore[misc]
            outcome: GroupOutcome = item
            self.outcomes.append(outcome)
            # 消费者已取走一组 → 释放一个预取信用，worker 方可开工再下一组
            self._credit.release()
            self._trace("q_get", gi=outcome.index,
                        received_rows=sum(len(o.rows) for o in self.outcomes))
            return outcome
        return None


async def _watch_disconnect(request: Request, pipe: GroupPipeline) -> None:
    """等待 ASGI http.disconnect；一旦客户端断开，立刻非阻塞取消本批管线。

    请求体在路由处理阶段已由 Pydantic 读完，因此这里再次 await receive()
    只会挂起到连接断开（uvicorn 在连接关闭时投递 http.disconnect）。
    """
    receive = request._receive  # noqa: SLF001 - Starlette Request 的 ASGI receive 可调用对象
    try:
        while True:
            message = await receive()
            if message.get("type") == "http.disconnect":
                logger.info("stream batch=%s 察觉客户端断开，取消本批后续 LoRA 组",
                            pipe.prep.batch_id)
                pipe.cancel_now()
                return
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001 - 看门狗不应杀死响应生成器
        logger.debug("disconnect watcher 异常", exc_info=True)


async def ndjson_stream(request: Request, service: InferenceService,
                        prep: PreparedBatch, delay_s: float) -> AsyncIterator[str]:
    """FastAPI StreamingResponse 的异步生成器：逐组产出 NDJSON 帧。"""
    pipe = GroupPipeline(service, prep, delay_s=delay_s)
    pipe.start()
    watcher = asyncio.create_task(_watch_disconnect(request, pipe))
    get_task: Optional[asyncio.Task[Optional[GroupOutcome]]] = None
    bid = prep.batch_id
    try:
        parse_rows = [r for r in prep.rows_out if r is not None]
        start_frame: dict[str, Any] = {
            "type": "batch_start",
            "batch_id": bid,
            "mode": prep.mode,
            "feature_dim": service.dim,
            "num_classes": service.base.num_classes,
            "classes": service.base.classes,
            "class_labels_zh": service.base.labels_zh,
            "total_rows": len(prep.parsed),
            "parse_failed_rows": len(parse_rows),
            "group_count": len(prep.groups),
            "base_forward_count": prep.base_forward_count,
            "group_delay_ms": round(delay_s * 1000.0, 1),
            "prefetch_groups": 1,
            # 解析即失败的行（维度错/格式错等）不经过 LoRA 组，随首帧直接给出
            "parse_rows": parse_rows,
        }
        yield ndjson_frame(start_frame)
        pipe._trace("start_frame_yielded")

        for gi in range(len(prep.groups)):
            get_task = asyncio.create_task(asyncio.to_thread(pipe.next_outcome))
            done, _pending = await asyncio.wait(
                {get_task, watcher}, return_when=asyncio.FIRST_COMPLETED)

            if watcher in done and watcher.done() and not watcher.cancelled():
                # 已断开：不再产出；finally 会收掉 worker
                get_task.cancel()
                get_task = None
                pipe._trace("generator_stop_on_disconnect", gi=gi)
                return
            if get_task not in done:  # 理论上不会（watcher 先完成时上面已 return）
                get_task.cancel()
                get_task = None
                return

            outcome = get_task.result()
            get_task = None
            if outcome is None:
                pipe._trace("generator_stop_closing", gi=gi)
                return

            frame: dict[str, Any] = {
                "type": "group_result",
                "batch_id": bid,
                "group_index": outcome.index,
                "group_count": len(prep.groups),
                "line": outcome.line,
                "adapter_event": service.event_view(outcome.event),
                "compute_ms": outcome.compute_ms,
                "rows": outcome.rows,
            }
            yield ndjson_frame(frame)
            pipe._trace("group_frame_yielded", gi=gi)

        # 所有组完成 → 组装与旧 JSON 接口同构的收尾统计帧
        final = service.assemble_result(prep, pipe.outcomes)
        done_frame = dict(final)
        done_frame["type"] = "batch_done"
        yield ndjson_frame(done_frame)
        pipe._trace("done_frame_yielded")
        logger.info("stream batch=%s 完成 rows=%d ok=%d failed=%d groups=%d",
                    bid, final["total_rows"], final["ok_rows"], final["failed_rows"],
                    len(prep.groups))
    except asyncio.CancelledError:
        logger.info("stream batch=%s 响应任务被取消（客户端停止接收）", bid)
        pipe.cancel_now()
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("stream batch=%s 生成器异常", bid)
        pipe.cancel_now()
        try:
            yield ndjson_frame({"type": "error", "batch_id": bid, "error": f"{type(exc).__name__}: {exc}"})
        except Exception:
            pass
    finally:
        if get_task is not None:
            get_task.cancel()
        watcher.cancel()
        try:
            await asyncio.to_thread(pipe.shutdown, 2.0)
        except Exception:  # noqa: BLE001
            logger.debug("pipe shutdown 异常", exc_info=True)
