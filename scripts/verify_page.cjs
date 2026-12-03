/* 网页 DOM 级试跑（jsdom + 真实 uvicorn + 真实 NDJSON 流）。
 *
 * 这是 scripts/verify.py / scripts/verify_stream.py 之外的页面点击核对：
 * jsdom 加载真实服务返回的 index.html，注入 Node 的 fetch/AbortController，
 * 模拟“填入示例 → 提交 → 逐组出分”与“第 1 组到达后点击停止接收”。
 *
 * 运行（jsdom 不是本项目 Python 依赖，装在任意临时目录即可）：
 *   mkdir -p /tmp/page-test && cd /tmp/page-test
 *   npm install jsdom@24 --no-audit --no-fund
 *   # 先启动服务：GROUP_DELAY_MS=400 python -m uvicorn app.main:app --port 8773
 *   NODE_PATH=/tmp/page-test/node_modules \
 *     PAGE_TEST_BASE=http://127.0.0.1:8773 \
 *     node scripts/verify_page.cjs
 *
 * 退出码 0 = 全部断言通过；结果同时写入 reports/page-jsdom-result.txt。
 */
"use strict";
const fs = require("fs");
const path = require("path");
const { JSDOM } = require("jsdom");

const BASE = process.env.PAGE_TEST_BASE || "http://127.0.0.1:8000";
const REPORT = path.join(__dirname, "..", "reports", "page-jsdom-result.txt");
let pass = 0, fail = 0;
const log = [];
function check(name, cond, detail = "") {
  if (cond) { pass++; console.log(`  [PASS] ${name}${detail ? " — " + detail : ""}`); }
  else { fail++; console.log(`  [FAIL] ${name} — ${detail}`); }
  log.push(`${cond ? "PASS" : "FAIL"} ${name} ${detail}`);
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function waitFor(fn, timeoutMs, label) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeoutMs) {
    try { if (fn()) return true; } catch (_) { /* 轮询期间 DOM 可能瞬时状态异常 */ }
    await sleep(80);
  }
  throw new Error("等待超时: " + label);
}

async function loadPage() {
  const html = await (await fetch(BASE + "/")).text();
  const dom = new JSDOM(html, { url: BASE + "/", runScripts: "dangerously", pretendToBeVisual: true });
  const w = dom.window;
  // 页面脚本里的相对 fetch / AbortController / TextDecoder 走 Node 实现并指向真实服务器
  w.fetch = (url, opts) => fetch(new URL(url, BASE).toString(), opts);
  w.AbortController = AbortController;
  w.TextDecoder = TextDecoder;
  return dom;
}

async function scenarioComplete(exampleText) {
  console.log("\n=== 场景 A：完整逐组出分（group_delay_ms=0）===");
  const dom = await loadPage();
  const doc = dom.window.document;
  doc.getElementById("input").value = exampleText;
  doc.getElementById("delay-ms").value = "0";
  doc.getElementById("btn-submit").click();

  await waitFor(() => doc.getElementById("result-tag").textContent.includes("已完成"), 20000, "batch_done 渲染");
  await sleep(300); // 等 renderResult 收尾
  check("收尾后结果表 5 行成功", doc.querySelectorAll("table.results tbody tr.row-ok").length === 5,
    `row-ok=${doc.querySelectorAll("tr.row-ok").length}`);
  check("收尾后结果表 3 行失败", doc.querySelectorAll("table.results tbody tr.row-fail").length === 3,
    `row-fail=${doc.querySelectorAll("tr.row-fail").length}`);
  check("本批底模前向卡片=1", doc.getElementById("c-base-batch").textContent === "1",
    doc.getElementById("c-base-batch").textContent);
  check("本批加载卡片=2", doc.getElementById("c-load-batch").textContent === "2",
    doc.getElementById("c-load-batch").textContent);
  const bySeq = {};
  doc.querySelectorAll("table.results tbody tr[data-seq]").forEach((tr) => { bySeq[tr.dataset.seq] = tr.textContent; });
  check("#4 PACK-C3 显示 ADAPTER_SHAPE 代码与原因", (bySeq["4"] || "").includes("ADAPTER_SHAPE")
    && (bySeq["4"] || "").includes("形状校验失败"), (bySeq["4"] || "").slice(0, 160));
  check("#7 UNKNOWN-D9 显示 ADAPTER_NOT_CONFIGURED", (bySeq["7"] || "").includes("ADAPTER_NOT_CONFIGURED"),
    (bySeq["7"] || "").slice(0, 160));
  check("#8 维度错显示 PARSE_DIM_MISMATCH", (bySeq["8"] || "").includes("PARSE_DIM_MISMATCH"),
    (bySeq["8"] || "").slice(0, 160));
  check("#1 显示预测置信度百分比", /\d+\.\d{2}%/.test(bySeq["1"] || ""), (bySeq["1"] || "").slice(0, 80));
  check("meta 栏出现“已收尾（收到统计）”", doc.getElementById("meta-bar").textContent.includes("已收尾"));
  check("JSON 面板含 batch_done 与 adapter_events",
    doc.getElementById("json-out").textContent.includes('"type": "batch_done"') &&
    doc.getElementById("json-out").textContent.includes("adapter_events"));
  check("事件条出现 4 个适配器药丸", doc.querySelectorAll("#events-strip .pill").length >= 4,
    `pills=${doc.querySelectorAll("#events-strip .pill").length}`);
  dom.window.close();
}

async function scenarioStop(exampleText) {
  console.log("\n=== 场景 B：第 1 组出分后点击「停止接收」===");
  const dom = await loadPage();
  const doc = dom.window.document;
  doc.getElementById("input").value = exampleText;
  doc.getElementById("delay-ms").value = "400";
  const tClick = Date.now();
  doc.getElementById("btn-submit").click();

  await waitFor(() => doc.querySelectorAll("tr.row-ok").length >= 3, 10000, "第1组填入");
  const paintedAt = Date.now() - tClick;
  check("停止前已逐行填入 SMT-A1 的 3 个成功行（约 " + paintedAt + "ms）",
    doc.querySelectorAll("tr.row-ok").length === 3, `row-ok=${doc.querySelectorAll("tr.row-ok").length}`);

  const stopBtn = doc.getElementById("btn-stop");
  check("流式期间停止按钮可用", !!stopBtn && !stopBtn.disabled);
  stopBtn.click();

  await waitFor(() => doc.getElementById("result-tag").textContent.includes("中断"), 10000, "中断标记");
  await sleep(300);
  const tag = doc.getElementById("result-tag").textContent;
  const bannerCls = doc.getElementById("banner").className;
  const bannerTxt = doc.getElementById("banner").textContent;
  check("结果标签变为“中断 · 已收结果保留”", tag.includes("中断"), tag);
  check("横幅为 warn 样式且说明手动停止", bannerCls.includes("warn") && bannerTxt.includes("停止接收"),
    `${bannerCls} | ${bannerTxt.slice(0, 80)}`);
  check("已收的 3 个成功行仍保留在表中", doc.querySelectorAll("tr.row-ok").length === 3,
    `row-ok=${doc.querySelectorAll("tr.row-ok").length}`);
  check("已收的 #8 解析失败行仍保留", doc.querySelectorAll("tr.row-fail").length >= 1,
    `row-fail=${doc.querySelectorAll("tr.row-fail").length}`);
  const interrupted = doc.querySelectorAll("tr.row-interrupted");
  check("未收到的行被标为中断（.row-interrupted ≥3 行）", interrupted.length >= 3,
    `row-interrupted=${interrupted.length}`);
  const pendingStatus = Array.from(doc.querySelectorAll("tr.row-interrupted .status.interrupted"))
    .map((n) => n.textContent.trim());
  check("未收到行状态均为“● 未收到”",
    pendingStatus.length === interrupted.length && pendingStatus.every((s) => s.includes("未收到")),
    JSON.stringify(pendingStatus));
  check("停止按钮恢复禁用、提交按钮恢复可用",
    doc.getElementById("btn-stop").disabled === true &&
    doc.getElementById("btn-submit").disabled === false &&
    doc.getElementById("btn-submit").textContent.includes("提交推理"),
    `stop.disabled=${doc.getElementById("btn-stop").disabled} submit.disabled=${doc.getElementById("btn-submit").disabled}`);
  check("JSON 面板记录中断原因与已收帧",
    doc.getElementById("json-out").textContent.includes("中断") &&
    doc.getElementById("json-out").textContent.includes("batch_start"));
  dom.window.close();
}

(async () => {
  try {
    const example = await (await fetch(BASE + "/api/example")).json();
    await scenarioComplete(example.text);
    await sleep(500);
    await scenarioStop(example.text);
  } catch (e) {
    console.error("页面测试脚本异常:", e);
    fail++;
  }
  console.log(`\n页面 DOM 试跑汇总：PASS=${pass} FAIL=${fail}`);
  try {
    fs.writeFileSync(REPORT, `PAGE DOM TEST ${new Date().toISOString()} base=${BASE}\nPASS=${pass} FAIL=${fail}\n` +
      log.join("\n") + "\n", "utf8");
  } catch (e) {
    console.error("写报告失败:", e);
  }
  process.exit(fail === 0 ? 0 : 1);
})();
