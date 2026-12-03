# 多产线缺陷分类 LoRA 推理平台（FastAPI + NumPy + Docker Compose）

不同产线共用**同一个**缺陷分类底模（固定 NumPy 线性分类头），每条产线挂自己的 LoRA
权重。推理运维在网页文本框里粘贴多行「产线名 + 特征向量」，一次提交整批。
**抽检员不用等整批算完**：页面通过 NDJSON 流式接口按**产线组**逐组接收结果——
每个产线组（同一产线的全部行）一算完，分数就立刻填回表格里对应的原输入行；
坏权重/未注册产线的行同样随组单独报错。页面可随时「停止接收」，已收结果保留，
没收到批次收尾统计的批次自动标为**中断**。

服务保证（原有口径全部保留）：

- **每个提交批次底模只做一次前向**：本批所有有效行堆叠成一个矩阵，一次 `X @ W0.T + b0`；
  流式路径在准备阶段完成这唯一一次前向，逐组只做 LoRA 增量；
- **原 JSON 接口与推理分数照旧**：`POST /api/predict/text`、`POST /api/predict`
  的请求/响应结构与逐行分数完全不变（流式 `batch_done` 帧与该响应同构，
  实测逐行 logits/概率逐位一致，最大差 0）；
- **流式管线的 LoRA 槽约束**：每组计算仍在 `AdapterManager` 锁内完成加载/校验/计算，
  但 `apply_detached` 在 delta 生成后立即清空唯一驻留槽——**等待网络发送期间不占 LoRA 槽**；
  管线用 `Queue(maxsize=1) + Semaphore(1)` 信用握手，
  **除正在发送的一组外，最多再提前算一组**（预取深度=1）；
- **断开即停新组**：服务通过 ASGI `http.disconnect` 看门狗察觉断开后立即置取消标志，
  worker 不再启动本批后续 LoRA 组；已开工（正在计算）的组允许算完；
- **按原行序返回分数**，批量计算与逐行单跑数学等价（历史实测最大 logits 偏差 ~3.6e-15）；
- **权重读不到 / 损坏 / 形状不对时，只把依赖该适配器的产线行标为失败**，
  其他行正常出分；粘贴格式错误同样逐行隔离；
- 页面实时显示**本批底模前向次数、本批适配器加载次数**（流式时随组累计），
  以及服务累计计数和当前单槽驻留的 LoRA（流式每组算完即释放，发送等待时卡片显示“空闲”）；
- 仓库自带**两套不同秩的可用权重（r=2、r=8）和一套坏权重（A/B 秩不一致）**，
  另含未注册产线、维度错误行的混合示例，可直接试跑；
- **组间演示延时可调**：服务端环境变量 `GROUP_DELAY_MS`（Compose 已透传，
  默认 500ms，可用 `GROUP_DELAY_MS=1500 docker compose up --build` 或 `.env` 覆盖），
  页面上的「组间延时(ms)」输入框还可对单次提交临时覆盖（0=最快，上限 10000）。

## 目录结构

```
/workspace
├── app/
│   ├── main.py              # FastAPI 路由：/、/api/health、/api/state、/api/example、
│   │                        #   POST /api/predict/text（阻塞 JSON，照旧）、
│   │                        #   POST /api/predict（阻塞 JSON，照旧）、
│   │                        #   POST /api/predict/stream/text、POST /api/predict/stream（NDJSON 逐组流）
│   ├── streaming.py         # 流式管线：GroupPipeline（worker 线程 + 单槽预取队列 +
│   │                        #   信用握手 + 取消/轨迹）、断开看门狗、NDJSON 异步生成器
│   ├── engine.py            # NumPy 底模 BaseHead、LoRA Adapter、单槽 AdapterManager
│   │                        #   （apply 旧路径 + apply_detached 流式即释放路径）、
│   │                        #   Stats、InferenceService 批处理与流式 prepare/compute/assemble
│   ├── parsing.py           # 多行粘贴解析（逗号/空格/制表符/分号分隔，逐行容错）
│   ├── config.py            # 路径/端口/上限/GROUP_DELAY_MS，全部可用环境变量覆盖
│   └── static/index.html    # 单页网页（原生 HTML/CSS/JS，无外部 CDN，离线可用）：
│                            #   骨架原行 → 逐组填分、停止接收、中断标记、延时输入
├── config/
│   ├── model_config.json    # D=16、C=4、类别名（normal/scratch/dent/stain + 中文）
│   └── adapters.json        # 产线 -> LoRA 权重文件注册表（含中文说明）
├── weights/
│   ├── base_head.npz                # 共享固定线性分类头 W0(4,16)+b0(4)
│   ├── lora_smt_a1_r2.npz           # SMT-A1 可用 LoRA，秩 r=2（示例中 3 行）
│   ├── lora_assy_b2_r8.npz          # ASSY-B2 可用 LoRA，秩 r=8（示例中 2 行）
│   └── lora_pack_c3_bad.npz         # PACK-C3 坏权重：A(2,16) 与 B(4,3) 秩不一致
├── examples/mixed_batch.txt         # 8 行混合示例（5 好行 / 坏权重 / 未注册 / 维度错）
├── scripts/
│   ├── generate_weights.py          # 固定种子重新生成全部权重与示例
│   ├── verify.py                    # 交付核对：73 项检查（一致性/隔离/并发/HTTP，旧接口）
│   ├── verify_stream.py             # 流式交付核对：48 项检查（逐组出分/预取边界/
│   │                                #   槽位释放/取消语义/真实 HTTP 慢接收与中途断开）
│   └── verify_page.cjs              # 可选：jsdom 页面点击核对（完整出分 + 停止/中断，21 项）
├── reports/                          # 验证产物（verify-output.txt、verify-stream-output.txt、
│                                    #   page-jsdom-result.txt、stream_frames_sample.jsonl 等）
├── requirements.txt                # numpy / fastapi / uvicorn 精确版本
├── Dockerfile
├── docker-compose.yml               # 透传 GROUP_DELAY_MS（支持宿主环境/.env 覆盖）
├── .dockerignore / .gitignore
└── README.md
```

## 用 Docker Compose 启动（推荐）

```bash
# 在项目根目录（含 docker-compose.yml）
docker compose up --build
# 浏览器打开 http://localhost:8000
# 停止： docker compose down

# 调大组间演示延时，让逐组出分更醒目（毫秒）：
GROUP_DELAY_MS=1500 docker compose up --build
# 或在项目根放 .env，写一行 GROUP_DELAY_MS=800 后直接 docker compose up --build
```

- 镜像内已 COPY 全部代码与权重（含新增 `app/streaming.py`、`scripts/verify_stream.py`）；
  `docker-compose.yml` 额外把 `./weights`、`./config`、`./examples` 以**只读挂载**进容器，
  替换权重或改 `adapters.json` 后 `docker compose restart`（或 `up -d`）即可生效，无需重建镜像。
- 容器内置 `HEALTHCHECK`（探测 `/api/health`），`docker compose ps` 可看健康状态。
- 端口默认 `8000:8000`，可用 compose 的 ports 映射改宿主端口。
- `GROUP_DELAY_MS` 同时写进了 Dockerfile ENV 与 compose environment
  （compose 用 `${GROUP_DELAY_MS:-500}` 插值，宿主环境变量优先）。

## 本地直接运行（无 Docker 时）

```bash
python3 -m pip install -r requirements.txt        # 仅 numpy / fastapi / uvicorn
python3 scripts/generate_weights.py               # 权重已随仓提供，一般无需重跑
# 可选：调整组间演示延时（毫秒，默认 500；0 = 逐组瞬间到达）
GROUP_DELAY_MS=300 python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000
# 打开 http://127.0.0.1:8000
```

## 网页使用（逐组出分）

1. 打开页面，顶部五张卡片显示：**本批底模前向次数**、**本批适配器加载次数**
   （流式时随组递增）、服务累计底模前向、累计 LoRA 加载/失败、当前单槽驻留的 LoRA
   （每 4 秒自动刷新 `/api/state`；流式每组算完即释放槽位，发送等待时该卡显示“空闲”）。
2. 点「填入混合示例」载入 `examples/mixed_batch.txt`（8 个数据行、4 个产线组），
   或直接粘贴自己的多行数据。
3. 可在「组间延时(ms)」框调整本次提交的演示节奏（默认取服务端 `GROUP_DELAY_MS`，
   容器默认 500；设 0 最快）。
4. 点「提交推理」（或 `Ctrl/Cmd+Enter`）：
   - 结果表立即按粘贴行序铺好 8 个“等待”骨架行（含产线名猜测）；
   - 首帧 `batch_start` 先填入解析即失败的行（示例 #8 维度错）；
   - 每收到一个产线组帧，该组各行**原地替换为完整结果**（状态/预测中文+英文/置信度条/
     四类概率迷你条/LoRA 秩与文件/错误码与原因），行闪一下高亮，事件条追加适配器药丸，
     进度显示“已收 x/8 行 · 组 i/4”；
   - 示例的到达顺序为 `SMT-A1`（#1/#2/#5，r=2）→ `ASSY-B2`（#3/#6，r=8）
     → `PACK-C3`（#4，坏权重 `ADAPTER_SHAPE`）→ `UNKNOWN-D9`（#7，`ADAPTER_NOT_CONFIGURED`）。
5. 点「**■ 停止接收**」（或按 `Esc`）中止本页接收：浏览器 `AbortController` 断开连接；
   已填入的结果全部保留，未收到的骨架行标为琥珀色「● 未收到」，结果标签变为
   「中断 · 已收结果保留」，横幅给出中断说明；JSON 面板保留已收事件帧与中断原因。
   若连接意外结束且始终没有 `batch_done` 收尾统计，页面同样自动标为中断。
6. 正常收齐 `batch_done` 后，页面用与旧接口同构的完整响应做一次整表对账渲染，
   卡片/事件/完整 JSON（含 logits/计数/批次号）定稿。

粘贴格式（每行一条，产线名在前，恰好 16 个浮点数）：

```text
SMT-A1,0.12,-0.34,0.56,...,0.78
ASSY-B2 0.11 -0.22 0.33 ... -0.05
贴片一线: 0.1, 0.2, ..., 0.3
# 这是注释行，空行忽略
```

支持逗号、空格、制表符、分号、冒号作为分隔；中文产线名也可（需在 `config/adapters.json`
注册同一名字）。

## API

### 原有阻塞接口（保持不变）

```bash
# 文本批量（旧页面原先使用，现在页面改用流式接口；接口本身不变）
curl -X POST http://localhost:8000/api/predict/text \
  -H 'Content-Type: application/json' \
  -d '{"text":"SMT-A1,0.1,0.2,...（16 维）\nPACK-C3,0.1,0.2,..."}'

# 结构化 JSON 批量
curl -X POST http://localhost:8000/api/predict \
  -H 'Content-Type: application/json' \
  -d '{"rows":[{"line":"SMT-A1","features":[0.1,...,0.1]}]}'

curl http://localhost:8000/api/state      # 计数、单槽驻留、注册表、group_delay_ms
curl http://localhost:8000/api/example     # 混合示例文本
curl http://localhost:8000/api/health
```

响应关键字段：`base_forward_count`（本批恒为 1，除非没有任何有效行则为 0）、
`adapter_load_count`（本批实际成功读盘加载的适配器数；命中单槽驻留不计）、
`adapter_load_failures`、`adapter_events`（每个产线分组的 loaded/resident_hit/failed 与原因）、
`rows[]`（严格按输入序，含 `ok/predicted/predicted_zh/score/probs/logits/adapter/error_code/error`）、
`counters`（进程级累计）、`resident`（当前唯一驻留适配器）。

### 新增逐组流式接口（网页使用）

```bash
# 文本入参，NDJSON 逐行事件（-N 关闭 curl 输出缓冲，可看到逐组到达）
# 路径 /api/predict/stream/text（另有同义别名 /api/predict/text/stream）
curl -N -X POST http://localhost:8000/api/predict/stream/text \
  -H 'Content-Type: application/json' \
  -d '{"text":"<混合批文本>", "group_delay_ms": 500}'

# 统一入口 /api/predict/stream：{"text": ...} 或 {"rows": [...]} 二选一，协议相同
curl -N -X POST http://localhost:8000/api/predict/stream \
  -H 'Content-Type: application/json' \
  -d '{"rows":[{"line":"SMT-A1","features":[0.1,...16 个]}], "group_delay_ms": 0}'
```

响应 `Content-Type: application/x-ndjson; charset=utf-8`，每行一个 JSON 对象：

| 帧 `type` | 时机 | 关键字段 |
| --- | --- | --- |
| `batch_start` | 解析隔离 + 本批唯一一次底模前向完成后立即发出 | `batch_id`、`total_rows`、`group_count`、`base_forward_count=1`、`group_delay_ms`、`prefetch_groups=1`、`parse_rows[]`（解析即失败的行，结构同 `rows[]` 元素）、`classes`/`class_labels_zh` |
| `group_result` | 每个产线组算完（按组首次出现顺序） | `group_index`、`group_count`、`line`、`adapter_event`（与旧 `adapter_events[]` 元素同构）、`compute_ms`、`rows[]`（该组全部行的完整结果，与旧接口行结构逐字段一致） |
| `batch_done` | 全部组完成、汇总定稿 | **与 `POST /api/predict/text` 响应同构**（`batch_id/total_rows/ok_rows/failed_rows/elapsed_ms/base_forward_count/adapter_load_count/adapter_load_failures/adapter_events/rows/counters/resident`），另带 `"stream": true`、`group_count`、`group_compute_ms` 和 `"type":"batch_done"` |
| `error` | 管线内部意外异常（极少） | `error` 文本；随后流结束，页面按中断处理 |

`group_delay_ms` 可选：缺省用服务端 `GROUP_DELAY_MS`；传入则逐请求覆盖，
Pydantic 约束 `0..10000`，越界返回 HTTP 422；空文本/超大/超行数仍返回 400/413，
校验发生在流开始之前。客户端断开后服务端不会再发帧（连接已死），但服务端日志与
取消轨迹可核对“只跑了已开工的组”。

错误码：`PARSE_LINE_NAME_MISSING`、`PARSE_NO_VALUES`、`PARSE_INVALID_NUMBER`、
`PARSE_DIM_MISMATCH`、`ADAPTER_NOT_CONFIGURED`、`ADAPTER_NOT_FOUND`、
`ADAPTER_UNREADABLE`、`ADAPTER_SHAPE`。底模本身缺失属服务级故障（启动即失败或健康检查异常）。

## 流式管线如何满足三条并发/实时约束

`app/streaming.py::GroupPipeline` + `app/engine.py` 的流式方法：

1. **一次底模前向**：路由把解析交给 `service.prepare_text/prepare_rows`（在线程池执行），
   其中把所有有效行 `np.stack` 后调用一次 `BaseHead.forward` 并 `stats.inc_base_forward()`；
   之后每组只拿自己的 `Xg` 做 LoRA 增量，行 logits = `base_logits[pos] + delta[j]`，
   下标口径与旧 `_run` 完全相同 → 分数逐位一致。
2. **发送不占槽**：worker 对每组调用 `AdapterManager.apply_detached`：与 `apply` 同锁、
   同加载/校验/计算，但在 `delta = adapter.delta_logits(X)` 之后立刻
   `self._resident = None`。事件帧在 worker 把结果放入队列、消费协程取走之后才由
   ASGI 生成器 `yield` 给网络；慢客户端背压发生在 `yield`/`send` 处，此时槽早已清空、
   管理器锁也已释放。
3. **预取至多 1 组**：worker 线程与异步生成器之间是 `queue.Queue(maxsize=1)`
   加 `threading.Semaphore(1)` 信用握手——worker 每组计算前 `acquire` 一个信用
   （初始 1 放行第 0 组），消费端 `next_outcome` 每从队列取走一组才 `release`。
   于是“正在发送第 i 组”时，队列里至多躺着第 i+1 组；第 i+2 组的开工必须等到
   消费端取走第 i+1 组（即第 i 组发送完成、生成器进入下一轮）之后。
4. **断开取消**：`_watch_disconnect` 任务在整个流期间等待 ASGI `receive()` 的
   `http.disconnect`（请求体已由 Pydantic 读完，不会抢 body），一旦触发立即
   `pipe.cancel_now()`（置 `cancel/_closing` 并释放可能阻塞的信用）；worker 在
   组间延时（`cancel.wait(delay)` 可立即唤醒）与每组开工前检查标志，
   已进入 `compute_group` 的组不受影响、正常算完并记录日志。生成器 `finally`
   在 `asyncio.to_thread` 中 `pipe.shutdown()` 回收 worker（daemon 线程，join 2s 兜底）。

## 模型与一致性口径

```
z0   = X @ W0.T + b0                         # 共享固定线性分类头，整批一次
Δz_l = (alpha / r) * (X_l @ A_l.T) @ B_l.T  # 产线 l 的 LoRA 低秩增量
z    = z0(对应行) + Δz_l
p    = softmax(z)
```

- 两套好权重：`SMT-A1` r=2（A 2×16、B 4×2，α=2，scale=1）；
  `ASSY-B2` r=8（A 8×16、B 4×8，α=8，scale=1）。
- 坏权重 `PACK-C3`：A 为 2×16、B 为 4×3，`A.shape[0] != B.shape[1]`，
  服务加载时校验拒绝并返回 `ADAPTER_SHAPE`，只失败 `PACK-C3` 的行。
- 一致性：流式 `batch_done.rows` 与旧 `/api/predict/text` 对同一输入逐行
  `score/probs/logits/predicted` 完全相等（核对脚本中 max Δ = 0）；
  历史 73 项核对中磁盘 gold 复算最大 logits 偏差 3.55e-15、最大概率差 3.05e-16。

## 实测结果（交付前核对，2026-12-03 于本沙箱 Python 3.11.2 + 已安装 requirements 精确版本）

### 1. 旧接口全量回归：`python3 scripts/verify.py` → **73 项全部 PASS，退出码 0**

完整日志 `reports/verify-output.txt`（本次改动后重跑刷新）。覆盖：进程内 14 行
r2+r8 交错批对磁盘 gold/单行路径机器精度一致；随仓混合示例 8 行 → 5 成功/3 失败
（#4 `PACK-C3 ADAPTER_SHAPE`、#7 `UNKNOWN-D9 ADAPTER_NOT_CONFIGURED`、
#8 `SMT-A1 PARSE_DIM_MISMATCH`），`base_forward_count=1`、`adapter_load_count=2`；
临时注册表三种坏权重隔离；单槽淘汰/驻留语义 + 8 线程并发（加载器 spy 最大并发加载=1、
采样槽位恒为 `{1}`）；真实 uvicorn HTTP 端到端、4 批并发累计底模前向恰好 +4。
**新增流式代码未改变任何旧路径行为。**

### 2. 流式专项：`python3 scripts/verify_stream.py` → **48 项全部 PASS，退出码 0**

完整日志 `reports/verify-stream-output.txt`，帧样例 `reports/stream_frames_sample.jsonl`，
服务器日志 `reports/uvicorn-stream.log`。脚本自动在 127.0.0.1:8772 拉起真实 uvicorn
（`GROUP_DELAY_MS=150`），实测要点：

- **逐组出分**：NDJSON 帧序严格为 `batch_start → group_result×4 → batch_done`；
  4 组顺序 `SMT-A1(rows 1,2,5) / ASSY-B2(3,6) / PACK-C3(4 失败) / UNKNOWN-D9(7 失败)`，
  首帧携带 #8 解析失败；组帧覆盖 1..7；`batch_done` 与旧接口响应逐行同构、
  分数**逐位一致（max logits Δ=0）**；流式批使累计底模前向恰好 +1。
- **延时可调生效**：不传 `group_delay_ms` 时首帧声明 150ms，三个组间到达间隔实测
  **151.5 / 150.6 / 150.4 ms**（总跨度 452ms）；逐请求传 0 时全流 ~10ms 内完成；
  超上限 99999 → 422，空文本 → 400；`/api/predict/stream`（JSON rows）同样通过。
- **预取边界（进程内时间线断言）**：模拟消费者每组“发送”持有 0.25s，轨迹显示
  第 1 组在 +0.002s 算完即入队等待，而第 2 组开工时刻 `G2.start=0.251s`
  不早于消费者取走 G1 的 `G1.q_get=0.251s`（G3 同理 0.501s）——
  任意时刻领先已发送组的已算组数 ≤1；4 个 `compute_end` 记录的 `resident_after` 全为 `None`。
- **慢接收（真实 TCP 背压）**：原始套接字设 `SO_RCVBUF=1024`、每次只 recv 128B 并
  sleep 20ms 慢速排空，整段接收被拉到 **2.58s** 并正常收齐 6 帧 + `batch_done`；
  期间后台每 30ms 轮询 `/api/state` 共 **78 次，`resident_line` 全部为 `None`**
  （发送等待不占槽的直接观测）；服务器日志中该批 4 个组均为 `slot_after=EMPTY`。
- **中途断开**：发 `group_delay_ms=500` 的流，读到 `batch_start`+第 1 组帧后立即关套接字；
  服务器日志（批 `db03dff100014ecc`）依次为
  `group=1/4 SMT-A1 ... slot_after=EMPTY` → `察觉客户端断开，取消本批后续 LoRA 组`
  → `在组间延时中察觉取消，剩余组不再启动`；该批**只有 group=1/4 一条计算日志**，
  第 2–4 组从未开工；断开后 `/api/health` 200 且新的流式批完整完成（服务未被拖死）。
- **取消时已开工组算完（进程内 spy）**：给第 2 组计算加 0.25s 窗口，在其
  `compute_start` 后调用取消；轨迹含 `compute_end gi=1`（已开工组跑完），
  `compute_started gi=[0,1]`，gi=2/3 出现 `skip_canceled` 且从未计算，worker 线程退出。
- **并发流式**：另对 8773 服务用 6 线程同时提交 6 个流式批，全部
  `batch_done`、5 成功/3 失败、`base_forward_count=1`，墙钟 0.04s，结束后槽位为 1 槽空。

### 3. 网页 DOM 点击核对：`node scripts/verify_page.cjs`（jsdom 24 + 真实 uvicorn）→ **21 项全部 PASS**

控制台完整输出 `reports/page-jsdom-test.txt`，结构化结果 `reports/page-jsdom-result.txt`
（运行方式见脚本头注释；jsdom 装在临时目录，通过 `NODE_PATH` 引入，不是项目依赖）。
jsdom 加载真实服务返回的 `index.html` 并注入 Node fetch：

- 场景 A（延时 0 点提交）：最终表 5 个 `row-ok` / 3 个 `row-fail`；卡片
  底模前向=1、加载=2；#4/#7/#8 分别可见 `ADAPTER_SHAPE`/`ADAPTER_NOT_CONFIGURED`/
  `PARSE_DIM_MISMATCH` 代码与中文原因（该测试还发现并修复了原页面
  `el("code", 错误码)` 把错误码当成 CSS 类、错误码文本不显示的旧缺陷）；
  #1 显示置信度百分比；meta 出现“已收尾（收到统计）”；JSON 面板含 `batch_done`；事件条 4 药丸。
- 场景 B（延时 400ms，第 1 组 3 行 + 首帧 #8 填入后约 97ms 点「停止接收」）：
  标签变「中断 · 已收结果保留」、琥珀横幅说明手动停止；已收 3 个成功行与 #8 失败行保留；
  其余 4 个未收行全部加 `row-interrupted` 并显示「● 未收到」；停止按钮恢复禁用、
  提交按钮恢复可用；JSON 面板保留 `batch_start` 等已收帧与中断说明。
- 内联 JS 另通过 `node --check` 语法校验。

### 4. Docker Compose 核对

本沙箱**没有 Docker 守护进程/CLI 引擎**（无 `docker`、无 `/var/run/docker.sock`、
无 root/sudo，`download.docker.com` 不可达），因此未能真实 `docker compose up --build`。
已完成的等价/静态核对：

- 用 GitHub 官方发布的 **Docker Compose v2.32.4 插件二进制**在沙箱执行
  `docker-compose -f docker-compose.yml config`：YAML/插值/端口/只读挂载/healthcheck
  全部正确渲染，默认 `GROUP_DELAY_MS: "500"`，宿主 `GROUP_DELAY_MS=1200` 时渲染为 `"1200"`；
  `up --dry-run`/`up` 如预期报 `Cannot connect to the Docker daemon`（仅缺引擎）。
- 镜像基于 `python:3.11-slim-bookworm`，依赖钉版（numpy==2.4.6、fastapi==0.165.0、
  uvicorn[standard]==0.55.0）已在同版本 **Python 3.11.2** 的 venv 中实际安装，
  并用与 Dockerfile CMD 完全相同的 `python -m uvicorn app.main:app` 命令真实启动，
  跑完上述全部 HTTP/页面核对。在带 Docker 的交付环境执行
  `docker compose up --build` 即可得到一致运行结果。

## 未完成项 / 限制（如实说明）

1. **本沙箱无 Docker 引擎**，未真实构建/启动镜像；已用 Compose v2.32.4 校验配置渲染、
   用同版本 Python + 钉版依赖 + 相同 uvicorn 启动命令完成全部运行时验证。
   交付环境的 `docker compose up --build` 是最后一步环境确认。
2. 权重是 `scripts/generate_weights.py` 用固定种子生成的**确定性演示权重**
   （随机线性头 + 随机 LoRA），用于完整验证机制与数值一致性，不是真实产线训练产物；
   接入真实模型时替换 `weights/` 与 `config/adapters.json`（保持 D/C 与 npz 键名
   `A/B/alpha` 约定，或调整 `app/engine.py` 校验）即可。
3. 未做真实浏览器的像素级/截图自动化（环境无 Chromium/Firefox）；
   页面交互已由 jsdom 24 对真实服务做 DOM 点击核对（21 项，含流式渲染与停止中断），
   内联 JS 通过 `node --check`；CSS 动画/布局未在真实浏览器目视确认。
4. 服务为单进程、FastAPI 同步端点跑在 anyio 线程池 + 进程内锁，面向内网运维小批量。
   旧阻塞路径仍是“内存最多一套 LoRA”的单槽驻留 + 锁串行（并发跨线交错会淘汰/重载，
   `verify.py` 第 4/5 段已量化，加载次数随调度变化、事件列表可审计）。
   新增流式路径为每个在途批起一个 daemon worker 线程，靠每批独立的单组预取队列与
   全局 `AdapterManager` 锁协作；流式每组算完即释放槽位，因此流式与旧接口并发时
   不会共存两套适配器，最坏情况是换线重新读盘。多副本/高并发需共享权重存储 + LRU 加载层。
5. **中断批次的计数口径**：流式批只有在全部组跑完、发送 `batch_done` 时才调用
   `Stats.record_batch`（与旧接口批次/行计数口径一致）；中途断开的批次
   `batches_total/rows_*` 不计入，但该批的一次底模前向已计入 `base_forwards_total`，
   服务日志与页面中断状态完整可查。若希望中断批也计入累计行数，可在
   `GroupPipeline.shutdown` 路径补一次部分统计（当前刻意保持旧计数器语义不变）。
6. 未加鉴权、审计持久化与指标导出（Prometheus）；当前定位是可直接交付的运维工具原型。
7. 按约定未自动创建 git commit；全部交付改动位于工作区（`git status` 可核对；
   本环境 git 索引曾被清空为“全部暂存删除 + 工作区未跟踪”状态，不影响文件交付）。

## 重新生成权重 / 重跑核对

```bash
python3 scripts/generate_weights.py     # 重建 weights/、config/model_config.json、示例
python3 scripts/verify.py               # 旧接口 73 项全量核对（VERIFY_PORT 可改端口）
python3 scripts/verify_stream.py        # 流式 48 项核对（STREAM_VERIFY_PORT 可改端口）

# 可选页面 DOM 核对（需另装 jsdom，见 scripts/verify_page.cjs 头注释）
GROUP_DELAY_MS=400 python3 -m uvicorn app.main:app --port 8773 &
NODE_PATH=/tmp/page-test/node_modules PAGE_TEST_BASE=http://127.0.0.1:8773 \
  node scripts/verify_page.cjs
```
