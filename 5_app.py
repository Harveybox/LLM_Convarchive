#!/usr/bin/env python3
"""Streamlit GUI for LLM Archive."""

from __future__ import annotations

import html
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from archive_core import (
    format_result,
    load_conversation_text_map,
    load_index,
    load_summaries,
    make_handoff_pack,
    semantic_search,
)
from config import (
    CONVERSATION_TEXTS_FILE,
    DIRECTORY_JSON,
    DIRECTORY_MD,
    EMBEDDINGS_FILE,
    HANDOFF_DIR,
    LEXICAL_INDEX_FILE,
    SUMMARIES_FILE,
    TOKEN_REPORT_JSON,
    TOKEN_REPORT_MD,
    TOP_K,
)
from estimate_tokens import estimate, write_report

st.set_page_config(page_title="LLM Archive", layout="wide")
st.title("LLM Archive：历史对话索引、搜索与信息包")
st.caption("首次摘要/embedding 需要 OpenAI API；建库后可用离线搜索和信息包转接到网页版 ChatGPT。")


def install_copy_shortcut_guard() -> None:
    """Try to stop Streamlit shortcuts from hijacking Ctrl/Cmd+C when copying text.

    The browser's normal copy action is not prevented. We only stop propagation
    when there is a selection or an input/textarea is focused. If the browser
    blocks access to the parent document, this silently does nothing.
    """
    components.html(
        """
<script>
(function() {
  try {
    const doc = window.parent.document;
    if (doc.__llmArchiveCopyGuardInstalled) return;
    doc.__llmArchiveCopyGuardInstalled = true;
    doc.addEventListener('keydown', function(e) {
      const key = (e.key || '').toLowerCase();
      if ((e.ctrlKey || e.metaKey) && key === 'c') {
        const active = doc.activeElement;
        const tag = active && active.tagName ? active.tagName.toLowerCase() : '';
        const selected = doc.getSelection ? doc.getSelection().toString() : '';
        const isTextInput = tag === 'textarea' || tag === 'input' || (active && active.isContentEditable);
        if (selected.length > 0 || isTextInput) {
          e.stopImmediatePropagation();
        }
      }
    }, true);
  } catch (err) {}
})();
</script>
        """,
        height=0,
    )


install_copy_shortcut_guard()


def file_status() -> Dict[str, bool]:
    return {
        "summaries.json": Path(SUMMARIES_FILE).exists(),
        "conversation_texts.jsonl": Path(CONVERSATION_TEXTS_FILE).exists(),
        "embeddings.npz": Path(EMBEDDINGS_FILE).exists(),
        "directory.json": Path(DIRECTORY_JSON).exists(),
        "lexical_index.joblib": Path(LEXICAL_INDEX_FILE).exists(),
    }


LOG_CSS = """
<style>
.log-box {
  background: #0b1020;
  color: #d7deea;
  border: 1px solid #293449;
  border-radius: 12px;
  padding: 12px 14px;
  height: 420px;
  overflow-y: auto;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace;
  font-size: 13px;
  line-height: 1.45;
  white-space: pre-wrap;
}
.log-line { margin: 0; }
.log-ok { color: #66d17a; font-weight: 600; }
.log-error { color: #ff6b6b; font-weight: 700; }
.log-warn { color: #ffd166; font-weight: 600; }
.log-info { color: #8ecaff; }
.log-cmd { color: #c3b1ff; font-weight: 600; }
.log-progress { color: #d7deea; }
.log-muted { color: #a9b4c4; }
</style>
"""


def init_build_logs() -> None:
    if "build_logs" not in st.session_state:
        st.session_state["build_logs"] = []


def classify_log_line(line: str) -> str:
    raw = line.strip()
    low = raw.lower()
    if raw.startswith("$"):
        return "cmd"
    if "traceback" in low or "[error]" in low or "[fail]" in low or "error:" in low:
        return "error"
    if "[warn]" in low or "warning" in low or "retry" in low:
        return "warn"
    if "[ok]" in low:
        return "ok"
    if "[info]" in low or "[next]" in low:
        return "info"
    if raw.startswith("summarizing:") or raw.startswith("embedding:"):
        return "progress"
    return "muted"


def add_log_line(line: str) -> None:
    init_build_logs()
    line = line.strip("\r\n")
    if not line.strip():
        return
    logs = st.session_state["build_logs"]
    # tqdm progress bars update the same logical line; replace the last one.
    progress_prefixes = ("summarizing:", "embedding:")
    if line.startswith(progress_prefixes) and logs and logs[-1].startswith(progress_prefixes):
        logs[-1] = line
    else:
        logs.append(line)
    if len(logs) > 500:
        del logs[: len(logs) - 500]


def render_log_panel(placeholder) -> None:
    init_build_logs()
    lines = []
    for line in st.session_state["build_logs"]:
        cls = classify_log_line(line)
        lines.append(f'<div class="log-line log-{cls}">{html.escape(line)}</div>')
    if not lines:
        lines = ['<div class="log-line log-muted">No build logs yet. Run a step above to see live output here.</div>']
    placeholder.markdown(LOG_CSS + '<div class="log-box">' + "\n".join(lines) + "</div>", unsafe_allow_html=True)


def run_command_live(cmd: List[str], placeholder) -> str:
    """Run a command and stream its output into the colored log panel."""
    init_build_logs()
    add_log_line("$ " + " ".join(cmd))
    render_log_panel(placeholder)

    env = os.environ.copy()
    # Keep subprocess output deterministic for the GUI. CLI logs are ASCII-only,
    # while JSON/Markdown files retain Chinese content as UTF-8.
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env.setdefault("TQDM_ASCII", "1")

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=0,
        env=env,
        cwd=str(Path.cwd()),
    )

    collected: List[str] = []
    buffer = ""
    last_render = 0.0

    assert proc.stdout is not None
    while True:
        ch = proc.stdout.read(1)
        if ch == "" and proc.poll() is not None:
            break
        if not ch:
            time.sleep(0.03)
            continue
        if ch in ("\n", "\r"):
            if buffer.strip():
                add_log_line(buffer)
                collected.append(buffer)
                buffer = ""
        else:
            buffer += ch
        now = time.time()
        if now - last_render > 0.15:
            render_log_panel(placeholder)
            last_render = now

    if buffer.strip():
        add_log_line(buffer)
        collected.append(buffer)

    returncode = proc.wait()
    if returncode != 0:
        add_log_line(f"[ERROR] Command failed with exit code {returncode}")
        render_log_panel(placeholder)
        raise RuntimeError("\n".join(collected[-80:]) or f"Command failed: {cmd}")

    add_log_line(f"[OK] Command finished: {' '.join(cmd)}")
    render_log_panel(placeholder)
    return "\n".join(collected)


def run_command(cmd: List[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    if proc.returncode != 0:
        raise RuntimeError(out)
    return out


def load_directory_df() -> pd.DataFrame:
    if not Path(DIRECTORY_JSON).exists():
        return pd.DataFrame()
    with open(DIRECTORY_JSON, encoding="utf-8") as f:
        directory = json.load(f)
    rows = directory.get("all", [])
    return pd.DataFrame(rows)


def offline_search(query: str, top_k: int) -> List[Tuple[str, float]]:
    idx = joblib.load(LEXICAL_INDEX_FILE)
    qv = idx["vectorizer"].transform([query])
    scores = (idx["matrix"] @ qv.T).toarray().ravel()
    top_idx = np.argsort(scores)[::-1][:top_k]
    return [(idx["uuids"][i], float(scores[i])) for i in top_idx]


def semantic_search_with_api(query: str, top_k: int) -> Tuple[Dict, List[Tuple[str, float]]]:
    from dotenv import load_dotenv
    from openai import OpenAI
    from sklearn.preprocessing import normalize
    from config import EMBEDDING_MODEL

    load_dotenv()
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    summary_map, uuids, vectors = load_index()
    resp = client.embeddings.create(model=EMBEDDING_MODEL, input=[query])
    qv = np.array(resp.data[0].embedding, dtype=np.float32)
    qv = normalize(qv.reshape(1, -1))[0]
    return summary_map, semantic_search(qv, uuids, vectors, top_k)


with st.sidebar:
    st.header("索引状态")
    status = file_status()
    for name, ok in status.items():
        st.write(("OK" if ok else "Pending") + " " + name)
    st.divider()
    st.write("常用命令：")
    st.code("streamlit run 5_app.py\npython estimate_tokens.py conversations.json\npython 4_search.py \"查询\" --mode offline --pack", language="bash")
    st.caption("已加入 Ctrl/Cmd+C 复制保护，尽量避免 Streamlit 快捷键抢占复制操作。")


tab_est, tab_build, tab_browse, tab_search, tab_pack = st.tabs([
    "① Token/费用预估",
    "② 建库流程",
    "③ 目录浏览",
    "④ 搜索",
    "⑤ 网页版信息包",
])

with tab_est:
    st.subheader("Token 与费用预估")
    st.write("上传或指定 `conversations.json` 后，可在真正消耗 API 前先估算 token 和费用。")
    uploaded = st.file_uploader("上传 conversations.json", type=["json"], key="estimate_upload")
    input_path = st.text_input("或输入本地路径", value="conversations.json", key="estimate_path")
    if uploaded:
        with open("conversations.json", "wb") as f:
            f.write(uploaded.getbuffer())
        input_path = "conversations.json"
        st.success("已保存为 conversations.json")
    max_chars = st.number_input("每个对话送入摘要模型的最大字符数", min_value=1000, max_value=50000, value=6000, step=1000)
    if st.button("开始预估", type="primary"):
        try:
            report = estimate(input_path, int(max_chars))
            write_report(report)
            st.success(f"已生成 {TOKEN_REPORT_JSON} / {TOKEN_REPORT_MD}")
            tokens = report["tokens"]
            costs = report["cost_usd_standard_estimate"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("对话数", f"{report['num_conversations']:,}")
            c2.metric("摘要输入 token", f"{tokens['summary_input_tokens']:,}")
            c3.metric("摘要输出 token", f"{tokens['summary_output_tokens']:,}")
            c4.metric("标准费用估计", f"${costs['total']}")
            chart_df = pd.DataFrame({
                "category": ["summary_input", "summary_output", "embedding"],
                "tokens": [tokens["summary_input_tokens"], tokens["summary_output_tokens"], tokens["embedding_input_tokens"]],
            }).set_index("category")
            st.bar_chart(chart_df)
            st.json(report["cost_usd_standard_estimate"])
            with open(TOKEN_REPORT_MD, encoding="utf-8") as f:
                st.download_button("下载 token_report.md", f.read(), file_name="token_report.md")
        except Exception as e:
            st.error(str(e))

with tab_build:
    st.subheader("建库流程")
    st.write("建议顺序：预估 → 摘要/原文库 → embedding → 聚类/离线索引。")
    uploaded2 = st.file_uploader("上传 conversations.json 并保存", type=["json"], key="build_upload")
    if uploaded2:
        with open("conversations.json", "wb") as f:
            f.write(uploaded2.getbuffer())
        st.success("已保存为 conversations.json")

    init_build_logs()
    col1, col2, col3, col4, col5 = st.columns([1, 1, 1, 1, 0.8])
    run_parse = col1.button("运行 1_parse.py", use_container_width=True)
    run_embed = col2.button("运行 2_embed.py", use_container_width=True)
    run_cluster = col3.button("运行 3_cluster.py", use_container_width=True)
    run_all = col4.button("一键建库", type="primary", use_container_width=True)
    clear_logs = col5.button("清空日志", use_container_width=True)

    if clear_logs:
        st.session_state["build_logs"] = []

    st.markdown("### 实时建库日志")
    st.caption("这里实时显示建库进程；日志使用 UTF-8 解码并按 INFO / OK / WARN / ERROR 着色。命令行脚本本身改为 ASCII 日志，避免 Windows 终端乱码。")
    log_placeholder = st.empty()
    render_log_panel(log_placeholder)

    try:
        if run_parse:
            run_command_live([sys.executable, "1_parse.py", "conversations.json"], log_placeholder)
        if run_embed:
            run_command_live([sys.executable, "2_embed.py"], log_placeholder)
        if run_cluster:
            run_command_live([sys.executable, "3_cluster.py"], log_placeholder)
        if run_all:
            for cmd in ([sys.executable, "1_parse.py", "conversations.json"], [sys.executable, "2_embed.py"], [sys.executable, "3_cluster.py"]):
                run_command_live(list(cmd), log_placeholder)
    except Exception as e:
        st.error(str(e))

with tab_browse:
    st.subheader("目录浏览")
    df = load_directory_df()
    if df.empty:
        st.info("还没有 directory.json，请先运行 3_cluster.py。")
    else:
        domains = ["全部"] + sorted([x for x in df.get("domain", pd.Series()).dropna().unique()])
        purposes = ["全部"] + sorted([x for x in df.get("purpose", pd.Series()).dropna().unique()])
        depths = ["全部"] + sorted([x for x in df.get("depth", pd.Series()).dropna().unique()])
        c1, c2, c3 = st.columns(3)
        domain = c1.selectbox("领域", domains)
        purpose = c2.selectbox("用途", purposes)
        depth = c3.selectbox("深度", depths)
        q = st.text_input("标题/摘要关键词过滤", "")
        filtered = df.copy()
        if domain != "全部":
            filtered = filtered[filtered["domain"] == domain]
        if purpose != "全部":
            filtered = filtered[filtered["purpose"] == purpose]
        if depth != "全部":
            filtered = filtered[filtered["depth"] == depth]
        if q:
            mask = filtered["title"].fillna("").str.contains(q, case=False, regex=False) | filtered["summary"].fillna("").str.contains(q, case=False, regex=False)
            filtered = filtered[mask]
        st.write(f"显示 {len(filtered)} / {len(df)} 条")
        cols = [c for c in ["date", "title", "domain", "purpose", "depth", "summary", "uuid"] if c in filtered.columns]
        st.dataframe(filtered[cols], use_container_width=True, height=520)
        if Path(DIRECTORY_MD).exists():
            with open(DIRECTORY_MD, encoding="utf-8") as f:
                st.download_button("下载 directory.md", f.read(), file_name="directory.md")

with tab_search:
    st.subheader("搜索")
    st.write("默认使用离线搜索，不需要 API；语义搜索会调用 OpenAI embedding。")
    query = st.text_input("输入查询", value="")
    mode = st.radio("搜索模式", ["offline", "semantic"], horizontal=True, index=0)
    top_k = st.slider("返回条数", 3, 30, TOP_K)
    if st.button("搜索", type="primary"):
        if not query.strip():
            st.warning("请输入查询")
        else:
            try:
                if mode == "offline":
                    if not Path(LEXICAL_INDEX_FILE).exists():
                        st.error("找不到离线索引 lexical_index.joblib，请先运行 3_cluster.py。")
                    else:
                        summaries = load_summaries()
                        summary_map = {s["uuid"]: s for s in summaries if "uuid" in s}
                        results = offline_search(query, top_k)
                else:
                    summary_map, results = semantic_search_with_api(query, top_k)
                st.session_state["last_query"] = query
                st.session_state["last_results"] = results
                st.session_state["last_summary_map"] = summary_map
                for i, (uid, score) in enumerate(results, 1):
                    s = summary_map.get(uid, {})
                    with st.expander(f"{i}. {s.get('title','（无标题）')} | {score:.3f}"):
                        st.write(f"UUID: `{uid}`")
                        st.write(f"日期：{s.get('date','')} | 领域：{s.get('domain','')} | 用途：{s.get('purpose','')} | 深度：{s.get('depth','')}")
                        st.write(s.get("summary", ""))
                        if s.get("notable"):
                            st.info(s.get("notable"))
            except Exception as e:
                st.error(str(e))

with tab_pack:
    st.subheader("生成网页版 ChatGPT 信息包")
    st.write("这个功能不调用 API。它会把搜索结果的摘要、关键词、UUID 和原文节选打包成 Markdown，方便复制到网页版 ChatGPT 新对话，或直接上传文件。")
    last_results = st.session_state.get("last_results", [])
    last_query = st.session_state.get("last_query", "")
    summaries = load_summaries()
    summary_map = st.session_state.get("last_summary_map") or {s["uuid"]: s for s in summaries if "uuid" in s}
    if last_results:
        st.success(f"当前已有搜索结果 {len(last_results)} 条，查询：{last_query}")
    else:
        st.info("还没有搜索结果。可以先在“搜索”页搜索，或者在下面手动输入 UUID。")
    manual = st.text_area("手动 UUID（每行一个；留空则使用上一页搜索结果）", "")
    max_chars = st.slider("每条原文节选最大字符数", 1000, 15000, 4500, step=500)
    pack_query = st.text_input("信息包中的问题/目标", value=last_query or "请根据这些历史对话继续帮助我分析。")
    if st.button("生成信息包", type="primary"):
        try:
            if manual.strip():
                selected = [(line.strip(), 1.0) for line in manual.splitlines() if line.strip()]
            else:
                selected = last_results
            if not selected:
                st.warning("没有可打包的对话。")
            else:
                text_map = load_conversation_text_map()
                content = make_handoff_pack(pack_query, selected, summary_map, text_map, max_chars)
                os.makedirs(HANDOFF_DIR, exist_ok=True)
                path = os.path.join(HANDOFF_DIR, "handoff_pack.md")
                with open(path, "w", encoding="utf-8") as f:
                    f.write(content)
                st.success(f"已生成：{path}")
                st.download_button("下载 handoff_pack.md", content, file_name="handoff_pack.md")
                st.text_area("可直接复制到网页版 ChatGPT", content[:20000], height=420)
        except Exception as e:
            st.error(str(e))
