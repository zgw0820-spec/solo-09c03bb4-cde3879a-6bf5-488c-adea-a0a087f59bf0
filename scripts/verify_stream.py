#!/usr/bin/env python3
"""流式逐组出分交付核对：管线不变量 + 真实 HTTP（逐组/慢接收/中途断开）+ 页面契约。

运行：
  .venv/bin/python scripts/verify_stream.py
  STREAM_VERIFY_PORT=8772 .venv/bin/python scripts/verify_stream.py

覆盖：
  段1 进程内：流式组结果与 /api/predict/text 旧接口逐行完全一致；
  段2 进程内：有界预取时间线（发送第 i 组时最多已算第 i+1 组）+ 每组算完槽位即空；
  段3 进程内：消费端取消时，已开工组算完、后续组不再启动；
  段4 真实 uvicorn（GROUP_DELAY_MS=150）：NDJSON 协议/分数/计数、环境延时生效、
       慢接收背压下全程完成且服务端日志 slot_after=EMPTY、中途断开后只跑了第 1 组、
       JSON 流式接口、入参校验、页面包含流式/停止/中断契约。
结果写入 reports/verify-stream-output.txt，退出码 0=全过。
"""
from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.engine import InferenceService  # noqa: E402
from app.streaming import GroupPipeline  # noqa: E402

REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(exist_ok=True)
REPORT_PATH = REPORT_DIR / "verify-stream-output.txt"
SERVER_LOG = REPORT_DIR / "uvicorn-stream.log"
FRAMES_SAMPLE = REPORT_DIR / "stream_frames_sample.jsonl"

BUF: list[str] = []
PASS = 0
FAIL = 0


def out(msg: str = "") -> None:
    print(msg, flush=True)
    BUF.append(msg)


def check(name: str, cond: bool, detail: str = "") -> bool:
    global PASS, FAIL
    if cond:
        PASS += 1
        out(f"  [PASS] {name}" + (f" — {detail}" if detail else ""))
    else:
        FAIL += 1
        out(f"  [FAIL] {name}" + (f" — {detail}" if detail else ""))
    return bool(cond)


def section(title: str) -> None:
    out("")
    out("=" * 78)
    out(title)
    out("=" * 78)


EXAMPLE_TEXT = (ROOT / "examples" / "mixed_batch.txt").read_text(encoding="utf-8")


# ---------------------------------------------------------------- HTTP 工具
def http_request(method: str, url: str, payload=None, timeout: int = 30):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url, data=data, method=method,
        headers={"Content-Type": "application/json"} if data is not None else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            text = raw.decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(text)
            except json.JSONDecodeError:
                return resp.status, text
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError:
            return exc.code, raw


def wait_health(base: str, timeout_s: float = 45.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            status, body = http_request("GET", base + "/api/health", timeout=3)
            if status == 200 and isinstance(body, dict) and body.get("status") == "ok":
                return True
        except Exception:
            pass
        time.sleep(0.4)
    return False


def read_ndjson_urllib(url: str, payload: dict, timeout: int = 60):
    """用 urllib 读完整个 NDJSON 响应，返回 (status, frames, wall_s, gaps_ms)。"""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    frames: list[dict] = []
    arrivals: list[float] = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = resp.status
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line:
                continue
            frames.append(json.loads(line))
            arrivals.append((time.perf_counter() - t0) * 1000.0)
    wall = time.perf_counter() - t0
    return status, frames, wall, arrivals


# ---------------------------------------------------------------- 段1：一致性
def test_inprocess_identity() -> None:
    section("1. 进程内流式管线 vs 原阻塞接口（分数/行序/计数完全一致）")
    svc = InferenceService()
    legacy = svc.process_text(EXAMPLE_TEXT)

    prep = svc.prepare_text(EXAMPLE_TEXT)
    check("准备阶段解析出 8 行、4 个产线组",
          len(prep.parsed) == 8 and [g.line for g in prep.groups] ==
          ["SMT-A1", "ASSY-B2", "PACK-C3", "UNKNOWN-D9"],
          str([g.line for g in prep.groups]))
    check("流式准备仍只做 1 次底模前向", prep.base_forward_count == 1)
    check("解析失败行（#8 维度错）在首帧前已隔离",
          [(r["seq"], r["error_code"]) for r in prep.rows_out if r] == [(8, "PARSE_DIM_MISMATCH")])

    pipe = GroupPipeline(svc, prep, delay_s=0.0)
    pipe.start()
    outcomes = [pipe.next_outcome() for _ in prep.groups]
    pipe.shutdown()
    final = svc.assemble_result(prep, outcomes)

    check("收尾结果 5 成功 / 3 失败", final["ok_rows"] == 5 and final["failed_rows"] == 3,
          f"ok={final['ok_rows']} failed={final['failed_rows']}")
    check("收尾计数与旧接口一致（base=1 loads=2 事件失败=2）",
          final["base_forward_count"] == legacy["base_forward_count"] == 1
          and final["adapter_load_count"] == legacy["adapter_load_count"] == 2
          and final["adapter_load_failures"] == legacy["adapter_load_failures"] == 2)
    check("行序严格 1..8 且逐行 ok/错误码一致",
          [r["seq"] for r in final["rows"]] == list(range(1, 9))
          and all((a["ok"], a["error_code"]) == (b["ok"], b["error_code"])
                  for a, b in zip(final["rows"], legacy["rows"])))
    worst = 0.0
    for a, b in zip(final["rows"], legacy["rows"]):
        if a["ok"]:
            dz = max(abs(x - y) for x, y in zip(a["logits"], b["logits"]))
            worst = max(worst, dz)
            check(f"行#{a['seq']} 流式分数与旧接口逐位一致（logits Δ={dz:.1e}）",
                  a["score"] == b["score"] and a["probs"] == b["probs"]
                  and a["predicted"] == b["predicted"],
                  f"pred={a['predicted_zh']} score={a['score']:.6f}")
    check("全部成功行 logits 与旧接口最大差为 0（同一计算路径）", worst == 0.0, f"max Δ={worst:.2e}")
    check("每个组算完后单槽均为空（apply_detached 释放）",
          all(o.resident_after is None for o in outcomes),
          str([o.resident_after for o in outcomes]))


# ---------------------------------------------------------------- 段2：预取边界
def test_prefetch_bounds_and_slot() -> None:
    section("2. 有界预取时间线：发送第 i 组期间最多提前算第 i+1 组，槽位不被发送占用")
    svc = InferenceService()
    prep = svc.prepare_text(EXAMPLE_TEXT)
    trace: list[dict] = []
    pipe = GroupPipeline(svc, prep, delay_s=0.0, tracer=trace)
    pipe.start()

    # 模拟慢发送消费者：取走一组后“网络发送” 0.25s 才取下一组
    send_hold = 0.25
    for i in range(len(prep.groups)):
        outcome = pipe.next_outcome()
        check(f"消费者取到组 {i}（{outcome.line}）", outcome is not None and outcome.index == i)
        time.sleep(send_hold)
    pipe.shutdown()

    def t(phase: str, gi: int) -> float | None:
        for r in trace:
            if r["phase"] == phase and r["gi"] == gi:
                return r["t"]
        return None

    n = len(prep.groups)
    order_ok = True
    detail = []
    # 组 i+2 的开工必须晚于（或等于）消费者取走组 i+1 —— 信用握手保证
    # “正在发送 i 时，至多只有 i+1 已算好”。
    for i in range(n - 2):
        cs_next2 = t("compute_start", i + 2)
        qget_next1 = t("q_get", i + 1)
        ok = cs_next2 is not None and qget_next1 is not None and cs_next2 >= qget_next1 - 1e-6
        order_ok = order_ok and ok
        detail.append(f"G{i+2}.start={cs_next2 - trace[0]['t']:.3f}s >= G{i+1}.get={qget_next1 - trace[0]['t']:.3f}s -> {ok}")
    check("预取深度 ≤1：G(i+2) 开工不早于 G(i+1) 被消费者取走", order_ok, "; ".join(detail))

    # 每组 compute_end 都记录 slot_after=EMPTY
    ends = [r for r in trace if r["phase"] == "compute_end"]
    check("4 个组的 compute_end 均在槽位清空后记录",
          len(ends) == n and all(r.get("resident_after") is None for r in ends),
          str([(r["gi"], r.get("resident_after")) for r in ends]))

    # 时间线合理性：慢消费总时长 ≈ n*hold，且组计算都在各自窗口内完成
    t0 = trace[0]["t"]
    last_get = max(r["t"] for r in trace if r["phase"] == "q_get") - t0
    check("慢消费模拟墙钟符合预期（4 次取组间隔 0.25s）", last_get >= 3 * send_hold - 0.05,
          f"last q_get at {last_get:.3f}s")
    out(f"  管线轨迹（相对秒）：")
    for r in trace:
        if r["phase"] in ("compute_start", "compute_end", "q_put", "q_get"):
            out(f"    +{r['t'] - t0:7.3f}s {r['phase']:14s} gi={r['gi']} "
                f"{r.get('line', '')} {('slot=' + str(r.get('resident_after'))) if 'resident_after' in r else ''}")


# ---------------------------------------------------------------- 段3：取消语义
def test_cancel_inflight_group_finishes() -> None:
    section("3. 消费端断开/取消：已开工组算完，之后不再启动新 LoRA 组")
    svc = InferenceService()
    prep = svc.prepare_text(EXAMPLE_TEXT)

    orig_compute = svc.compute_group
    slow_started = threading.Event()
    release_slow = threading.Event()

    def slow_compute(prep_obj, gi):
        if gi == 1:  # 给第 2 组（ASSY-B2）的计算人为加窗口，便于在“已开工”时取消
            slow_started.set()
            release_slow.wait(timeout=5)
        return orig_compute(prep_obj, gi)

    svc.compute_group = slow_compute  # type: ignore[method-assign]
    trace: list[dict] = []
    pipe = GroupPipeline(svc, prep, delay_s=0.0, tracer=trace)
    pipe.start()

    g0 = pipe.next_outcome()
    check("取消前已收到第 0 组 SMT-A1", g0 is not None and g0.line == "SMT-A1")

    if not slow_started.wait(timeout=5):
        check("第 1 组计算已开工（spy 窗口）", False, "slow_started 未触发")
        pipe.cancel_now(); pipe.shutdown()
        return
    check("第 1 组已开工（计算窗口中触发取消）", True)

    pipe.cancel_now()          # 模拟服务察觉断开
    release_slow.set()         # 放行已开工组，让它算完
    pipe.shutdown(join_timeout=5.0)

    phases = [(r["phase"], r["gi"]) for r in trace]
    check("已开工的第 1 组完成计算（compute_end gi=1）",
          ("compute_end", 1) in phases, str(phases))
    started = [gi for ph, gi in phases if ph == "compute_start"]
    check("取消后第 2/3 组（gi=2,3）从未开工", 2 not in started and 3 not in started,
          f"compute_started gi={started}")
    check("worker 线程已退出", pipe._thread is not None and not pipe._thread.is_alive())
    out(f"  取消轨迹：{phases}")


# ---------------------------------------------------------------- 段4：真实 HTTP
def test_http_stream(base: str, port: int, log_path: Path) -> None:
    section(f"4. 真实 uvicorn 流式 HTTP（127.0.0.1:{port}，服务端 GROUP_DELAY_MS=150）")

    status, html = http_request("GET", base + "/", timeout=10)
    check("GET / 页面 200 且包含流式/停止/中断契约",
          status == 200 and all(m in html for m in (
              "/api/predict/stream/text", "btn-stop", "停止接收", "markInterrupted",
              "AbortController", "group_delay_ms", "逐组出分")),
          f"status={status} len={len(html) if isinstance(html, str) else '?'}")

    status, state = http_request("GET", base + "/api/state")
    check("/api/state 暴露组间延时默认值 150ms 与预取深度 1",
          status == 200 and state.get("group_delay_ms") == 150.0
          and state.get("stream_prefetch_groups") == 1, str({k: state.get(k) for k in
          ("group_delay_ms", "stream_prefetch_groups")} if isinstance(state, dict) else state))

    _, before = http_request("GET", base + "/api/state")
    base_before = before["counters"]["base_forwards_total"]

    # ---- 4a. 快速全流（逐请求 delay=0），协议与分数 ----
    status, frames, wall, arrivals = read_ndjson_urllib(
        base + "/api/predict/stream/text", {"text": EXAMPLE_TEXT, "group_delay_ms": 0})
    (FRAMES_SAMPLE).write_text(
        "\n".join(json.dumps(f, ensure_ascii=False) for f in frames) + "\n", encoding="utf-8")
    types = [f["type"] for f in frames]
    expected_types = ["batch_start", "group_result", "group_result",
                       "group_result", "group_result", "batch_done"]
    check("NDJSON 状态 200 且帧序为 start + 4 group + done",
          status == 200 and types == expected_types, str(types))
    start = frames[0]
    groups = [f for f in frames if f["type"] == "group_result"]
    done = next(f for f in frames if f["type"] == "batch_done")
    check("batch_start 声明 4 组/8 行/底模 1 次/延时 0",
          start["group_count"] == 4 and start["total_rows"] == 8
          and start["base_forward_count"] == 1 and start["group_delay_ms"] == 0)
    check("首帧携带解析失败行 #8", [r["seq"] for r in start["parse_rows"]] == [8]
          and start["parse_rows"][0]["error_code"] == "PARSE_DIM_MISMATCH")
    check("4 个组帧顺序与产线正确",
          [(f["group_index"], f["line"]) for f in groups] ==
          [(0, "SMT-A1"), (1, "ASSY-B2"), (2, "PACK-C3"), (3, "UNKNOWN-D9")])
    seq_covered = sorted(seq for f in groups for r in f["rows"] for seq in [r["seq"]])
    check("组帧覆盖全部 7 个有效行（1-7），与首帧 #8 合起来是 1..8",
          seq_covered == [1, 2, 3, 4, 5, 6, 7], str(seq_covered))
    code_by_seq = {r["seq"]: r["error_code"] for f in groups for r in f["rows"]}
    check("坏权重/未注册分别落在 #4/#7",
          code_by_seq[4] == "ADAPTER_SHAPE" and code_by_seq[7] == "ADAPTER_NOT_CONFIGURED",
          str(code_by_seq))
    check("batch_done 收尾统计 5/3、base=1、loads=2、事件 4 个",
          done["ok_rows"] == 5 and done["failed_rows"] == 3
          and done["base_forward_count"] == 1 and done["adapter_load_count"] == 2
          and len(done["adapter_events"]) == 4 and len(done["rows"]) == 8)

    # 流式批次本身使服务累计底模前向 +1（此时还没有调用旧接口）
    _, after_stream = http_request("GET", base + "/api/state")
    check("流式批次使服务累计底模前向 +1（每批仍只一次）",
          after_stream["counters"]["base_forwards_total"] - base_before == 1,
          f"before={base_before} after={after_stream['counters']['base_forwards_total']}")

    # 分数与原 JSON 接口逐项一致
    st_legacy, legacy = http_request("POST", base + "/api/predict/text", {"text": EXAMPLE_TEXT})
    same = st_legacy == 200
    max_dz = 0.0
    for a, b in zip(done["rows"], legacy["rows"]):
        same &= a["seq"] == b["seq"] and a["ok"] == b["ok"] and a["error_code"] == b["error_code"]
        if a["ok"]:
            max_dz = max(max_dz, max(abs(x - y) for x, y in zip(a["logits"], b["logits"])))
            same &= a["score"] == b["score"] and a["probs"] == b["probs"]
    check("batch_done 与原 /api/predict/text 响应逐行同构且分数逐位一致", same and max_dz == 0.0,
          f"max logits Δ={max_dz:.2e}")

    # ---- 4b. 服务端环境延时生效（不传 group_delay_ms → 默认 150ms） ----
    t_env0 = time.perf_counter()
    st_env, frames_env, wall_env, arr_env = read_ndjson_urllib(
        base + "/api/predict/stream/text", {"text": EXAMPLE_TEXT})
    t_env_span = time.perf_counter() - t_env0
    g_arrivals = [a for f, a in zip(frames_env, arr_env) if f["type"] == "group_result"]
    gaps = [b - a for a, b in zip(g_arrivals, g_arrivals[1:])]
    check("不传延时参数时使用服务端 GROUP_DELAY_MS=150（首帧声明 150）",
          st_env == 200 and frames_env[0]["group_delay_ms"] == 150.0)
    check("组间到达间隔体现演示延时（3 个间隔均 ≥90ms，总跨度 ≥0.35s）",
          all(g >= 90 for g in gaps) and (g_arrivals[-1] - g_arrivals[0]) >= 350,
          f"gaps_ms={[round(g, 1) for g in gaps]} span={g_arrivals[-1]-g_arrivals[0]:.0f}ms wall={wall_env:.2f}s")

    # ---- 4c. 参数校验 ----
    st_bad, body_bad = http_request(
        "POST", base + "/api/predict/stream/text",
        {"text": EXAMPLE_TEXT, "group_delay_ms": 99999})
    check("group_delay_ms 超上限返回 422", st_bad == 422, f"status={st_bad}")
    st_empty, body_empty = http_request(
        "POST", base + "/api/predict/stream/text", {"text": "   "})
    check("空文本流式请求返回 400（与旧接口一致）", st_empty == 400, f"status={st_empty}")
    st_js, frames_js, _, _ = read_ndjson_urllib(
        base + "/api/predict/stream",
        {"rows": [
            {"line": "SMT-A1", "features": [0.1] * 16},
            {"line": "PACK-C3", "features": [0.2] * 16},
        ], "group_delay_ms": 0})
    check("POST /api/predict/stream（JSON rows）同样产出 start+2group+done 且坏权重行失败",
          st_js == 200 and [f["type"] for f in frames_js][-1] == "batch_done"
          and frames_js[-1]["failed_rows"] == 1 and frames_js[-1]["ok_rows"] == 1,
          f"types={[f['type'] for f in frames_js]}")

    # ---- 4d. 慢接收：小接收缓冲 + 慢速读，背压下全程完成且槽位日志为空 ----
    bid_slow, slow_frames, slow_span, samples = slow_receiver_probe(base, port)
    check("慢接收客户端收齐 6 帧并以 batch_done 收尾",
          [f["type"] for f in slow_frames] ==
          ["batch_start", "group_result", "group_result", "group_result", "group_result", "batch_done"],
          str([f["type"] for f in slow_frames]))
    check("慢接收实际拉开了接收时长（>1.0s，证明背压/节奏真实存在）", slow_span > 1.0,
          f"slow span={slow_span:.2f}s state_samples={len(samples)}")
    non_none = [ln for _, ln in samples if ln]
    out(f"  慢接收期间 /api/state 采样 {len(samples)} 次，非空驻留 {len(non_none)} 次：{non_none[:8]}")
    check("慢接收期间状态采样以空槽为主（发送等待不驻留 LoRA）",
          len(non_none) <= max(1, len(samples) // 2),
          f"non_none={len(non_none)}/{len(samples)}")
    log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    slow_logs = [ln for ln in log_text.splitlines() if bid_slow in ln and "group=" in ln]
    check("服务端日志中慢接收批每个组均 slot_after=EMPTY",
          len(slow_logs) == 4 and all("slot_after=EMPTY" in ln for ln in slow_logs),
          f"group log lines={len(slow_logs)}")

    # ---- 4e. 中途断开：读完前两帧即关连接，服务端不再启动后续组 ----
    bid_disc = disconnect_probe(port)
    time.sleep(1.2)
    log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    disc_lines = [ln for ln in log_text.splitlines() if bid_disc and bid_disc in ln]
    disc_group_lines = [ln for ln in disc_lines if "group=" in ln and "/4" in ln]
    out(f"  断开批 {bid_disc} 服务端日志：")
    for ln in disc_lines[-8:]:
        out("    " + ln.split("defect-lora")[-1].strip())
    check("断开批只启动了第 1 组（group=1/4），第 2-4 组从未开工",
          len(disc_group_lines) == 1 and "group=1/4" in disc_group_lines[0],
          str([ln.split("stream ")[-1][:80] for ln in disc_group_lines]))
    check("服务端记录了察觉断开并取消后续组",
          any("察觉客户端断开" in ln for ln in disc_lines)
          and any(("剩余组不再启动" in ln or "跳过组" in ln or "取消" in ln) for ln in disc_lines))

    # 断开后服务仍健康、新流可正常完成（线程/锁未被拖死）
    ok_health, _ = http_request("GET", base + "/api/health", timeout=5)
    st_after, frames_after, _, _ = read_ndjson_urllib(
        base + "/api/predict/stream/text", {"text": EXAMPLE_TEXT, "group_delay_ms": 0})
    check("断开后服务健康且新的流式批次完整完成",
          ok_health == 200 and st_after == 200
          and frames_after[-1]["type"] == "batch_done"
          and frames_after[-1]["ok_rows"] == 5,
          f"health={ok_health} last={frames_after[-1]['type']}")


# ---------------------------------------------------------------- 慢接收原始套接字
class _ChunkedDecoder:
    """最小增量 chunked 解码（uvicorn 对无 Content-Length 的流式响应使用 chunked）。"""

    def __init__(self) -> None:
        self.buf = b""
        self.remain = 0
        self.state = "size"
        self.body = b""

    def feed(self, data: bytes) -> bytes:
        self.buf += data
        while True:
            if self.state == "size":
                i = self.buf.find(b"\r\n")
                if i < 0:
                    return self.body
                size_txt = self.buf[:i].split(b";", 1)[0].strip()
                try:
                    size = int(size_txt, 16)
                except ValueError:
                    size = 0
                self.buf = self.buf[i + 2:]
                if size == 0:
                    self.state = "end"
                    return self.body
                self.remain = size
                self.state = "data"
            elif self.state == "data":
                take = min(self.remain, len(self.buf))
                self.body += self.buf[:take]
                self.buf = self.buf[take:]
                self.remain -= take
                if self.remain == 0:
                    self.state = "crlf"
                else:
                    return self.body
            elif self.state == "crlf":
                if len(self.buf) < 2:
                    return self.body
                if self.buf[:2] == b"\r\n":
                    self.buf = self.buf[2:]
                else:
                    self.buf = self.buf[1:]
                self.state = "size"
            else:
                return self.body


def slow_receiver_probe(base: str, port: int):
    """小接收缓冲 + 每次只 recv 128B 并 sleep，制造真实 TCP 背压；同时轮询 /api/state。"""
    payload = json.dumps({"text": EXAMPLE_TEXT, "group_delay_ms": 0}).encode()
    sock = socket.create_connection(("127.0.0.1", port), timeout=10)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024)
    except OSError:
        pass
    req = (f"POST /api/predict/stream/text HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
           f"Content-Type: application/json\r\nContent-Length: {len(payload)}\r\n\r\n").encode() + payload
    sock.sendall(req)
    sock.settimeout(1.0)

    samples: list[tuple[float, str | None]] = []
    stop_poll = threading.Event()

    def poll_state() -> None:
        while not stop_poll.is_set():
            try:
                _, st = http_request("GET", f"http://127.0.0.1:{port}/api/state", timeout=3)
                if isinstance(st, dict):
                    samples.append((time.perf_counter(), st.get("resident", {}).get("resident_line")))
            except Exception:
                pass
            time.sleep(0.03)

    poller = threading.Thread(target=poll_state, daemon=True)
    poller.start()

    raw = b""
    while b"\r\n\r\n" not in raw:
        chunk = sock.recv(4096)
        if not chunk:
            break
        raw += chunk
    _head, raw = raw.split(b"\r\n\r\n", 1)
    decoder = _ChunkedDecoder()
    decoder.feed(raw)
    line_buf = b""
    frames: list[dict] = []
    bid = None
    t0 = time.perf_counter()
    deadline = t0 + 30
    try:
        while time.perf_counter() < deadline:
            # 把解码器新产出的 body 字节并入行缓冲，按 NDJSON 换行切帧
            line_buf += decoder.body
            decoder.body = b""
            while b"\n" in line_buf:
                line, line_buf = line_buf.split(b"\n", 1)
                line = line.strip()
                if line:
                    fr = json.loads(line)
                    frames.append(fr)
                    if fr.get("batch_id"):
                        bid = fr["batch_id"]
                    if fr.get("type") == "batch_done":
                        break
            if frames and frames[-1].get("type") == "batch_done":
                break
            time.sleep(0.02)
            try:
                data = sock.recv(128)
            except socket.timeout:
                data = b""
            if not data:
                # 对端关闭：把剩余数据喂完后退出
                break
            decoder.feed(data)
    finally:
        stop_poll.set()
        poller.join(timeout=2)
        sock.close()
    span = time.perf_counter() - t0
    return bid, frames, span, samples


def disconnect_probe(port: int) -> str:
    """发带 500ms 组间延时的流，读到 batch_start + 第 1 组帧后立即关 socket。"""
    payload = json.dumps({"text": EXAMPLE_TEXT, "group_delay_ms": 500}).encode()
    sock = socket.create_connection(("127.0.0.1", port), timeout=10)
    req = (f"POST /api/predict/stream/text HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
           f"Content-Type: application/json\r\nContent-Length: {len(payload)}\r\n\r\n").encode() + payload
    sock.sendall(req)
    sock.settimeout(5)
    buf = b""
    bid = ""
    deadline = time.time() + 6
    while time.time() < deadline:
        try:
            chunk = sock.recv(4096)
        except socket.timeout:
            break
        if not chunk:
            break
        buf += chunk
        m = re.search(rb'"batch_id":\s*"([0-9a-f]{16})"', buf)
        if m:
            bid = m.group(1).decode()
        if b'"type": "group_result"' in buf:
            # 再多读一点点确保第 1 组帧完整进入内核/用户缓冲，然后断开
            time.sleep(0.15)
            break
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    sock.close()
    return bid


# ---------------------------------------------------------------- main
def main() -> int:
    global PASS, FAIL
    out(f"流式核对开始 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    out(f"Python {sys.version.split()[0]} | root={ROOT}")

    for fn in (test_inprocess_identity, test_prefetch_bounds_and_slot,
               test_cancel_inflight_group_finishes):
        try:
            fn()
        except Exception:  # noqa: BLE001
            import traceback
            out(f"  [ERROR] {fn.__name__} 段异常：")
            out(traceback.format_exc())
            FAIL += 1

    port = int(os.environ.get("STREAM_VERIFY_PORT", "8772"))
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONUNBUFFERED"] = "1"
    env["GROUP_DELAY_MS"] = "150"
    log_f = open(SERVER_LOG, "wb")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app",
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "info"],
        cwd=str(ROOT), env=env, stdout=log_f, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    try:
        if wait_health(base):
            out(f"\n流式核对用 uvicorn 已就绪 (pid={proc.pid}, port={port}, GROUP_DELAY_MS=150)")
            try:
                test_http_stream(base, port, SERVER_LOG)
            except Exception:  # noqa: BLE001
                import traceback
                out("  [ERROR] HTTP 流式测试段异常：")
                out(traceback.format_exc())
                FAIL += 1
        else:
            check("流式核对服务器健康检查", False, f"见 {SERVER_LOG}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
        log_f.close()

    section("核对汇总")
    out(f"PASS={PASS}  FAIL={FAIL}")
    out(f"帧样例已写入 {FRAMES_SAMPLE}；服务器日志 {SERVER_LOG}")
    REPORT_PATH.write_text("\n".join(BUF) + "\n", encoding="utf-8")
    print(f"\n报告已写入 {REPORT_PATH}", flush=True)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
