#!/usr/bin/env python3
"""Shared utilities for LLM Archive."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from config import (
    CONVERSATION_TEXTS_FILE,
    DIRECTORY_JSON,
    EMBEDDINGS_FILE,
    EMBEDDING_MODEL,
    LEXICAL_INDEX_FILE,
    MODEL_PRICES_PER_1M,
    SUMMARY_MODEL,
    SUMMARIES_FILE,
)


SUMMARY_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "date": {"type": "string"},
        "domain": {"type": "string"},
        "purpose": {"type": "string"},
        "depth": {"type": "string"},
        "keywords": {"type": "array", "items": {"type": "string"}},
        "entities": {"type": "array", "items": {"type": "string"}},
        "tags": {"type": "array", "items": {"type": "string"}},
        "summary": {"type": "string"},
        "notable": {"anyOf": [{"type": "string"}, {"type": "null"}]},
    },
    "required": [
        "title",
        "date",
        "domain",
        "purpose",
        "depth",
        "keywords",
        "entities",
        "tags",
        "summary",
        "notable",
    ],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """你是一个“个人历史对话索引员”。请把用户给出的一段对话记录压缩成可检索、可聚类、可转交给另一个 LLM 使用的结构化元数据。

要求：
1. 严格输出 JSON，不要输出 Markdown 或解释。
2. title 不超过 20 个中文字符。
3. date 使用 YYYY-MM-DD；未知则空字符串。
4. domain 要尽量具体，比如：生物医学/生命科学、编程/数据分析、数学/建模、保险/财富管理、写作/文案、日常生活、情感关系、旅行规划、文献阅读、其他。
5. purpose 从以下风格中选择或概括：学习辅导、报告/论文写作、编程调试、研究建模、文案创作、事实核查、头脑风暴、工具使用、决策建议、情感支持。
6. depth 从以下四类中选一个：浅层/科普、中等/应用、深入/专业、前沿/边界。
7. keywords 3-8 个；entities 0-8 个，放具体对象/软件/论文/模型/地点/人名；tags 3-8 个。
8. summary 用一句话概括核心内容，60 中文字以内。
9. notable 描述这段对话的特殊价值、用户关注点或可复用信息；没有则 null。
"""


@dataclass
class ParsedConversation:
    uuid: str
    title: str
    date: str
    source_format: str
    text: str


def ts_to_date(ts: Any) -> str:
    try:
        if ts is None:
            return ""
        return datetime.fromtimestamp(float(ts)).strftime("%Y-%m-%d")
    except Exception:
        return ""


def iso_to_date(s: Any) -> str:
    if not isinstance(s, str):
        return ""
    # Handles 2026-01-01T... and similar strings.
    m = re.match(r"(\d{4}-\d{2}-\d{2})", s)
    return m.group(1) if m else ""


def safe_uuid(conv: Dict[str, Any], idx: int) -> str:
    return str(conv.get("uuid") or conv.get("id") or conv.get("conversation_id") or f"conv_{idx:06d}")


def extract_content_text(content: Any) -> str:
    """Extract readable text from ChatGPT / Claude-ish message content blocks."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        chunks: List[str] = []
        for part in content:
            chunks.append(extract_content_text(part))
        return "\n".join(x for x in chunks if x).strip()
    if isinstance(content, dict):
        if isinstance(content.get("text"), str):
            return content["text"].strip()
        if isinstance(content.get("parts"), list):
            return "\n".join(
                extract_content_text(p) for p in content.get("parts", []) if extract_content_text(p)
            ).strip()
        # Some exports use content blocks like {type: text, text: ...}
        if "content" in content:
            return extract_content_text(content.get("content"))
        # Fall back to compact JSON for non-text objects only if useful.
        return ""
    return ""


def detect_format(data: Any) -> str:
    if not isinstance(data, list) or not data:
        return "unknown"
    sample = data[0]
    if isinstance(sample, dict) and "chat_messages" in sample:
        return "claude"
    if isinstance(sample, dict) and "mapping" in sample:
        return "chatgpt"
    return "unknown"


def parse_claude(conv: Dict[str, Any], idx: int) -> ParsedConversation:
    title = conv.get("name", "") or conv.get("title", "")
    date = iso_to_date(conv.get("created_at", ""))
    messages = sorted(conv.get("chat_messages", []), key=lambda m: m.get("created_at", ""))
    turns: List[str] = []
    for m in messages:
        sender_raw = m.get("sender") or m.get("author") or ""
        sender = "Human" if sender_raw == "human" else "Assistant"
        text = (m.get("text") or "").strip()
        if not text:
            text = extract_content_text(m.get("content"))
        if text:
            turns.append(f"{sender}: {text}")
    return ParsedConversation(safe_uuid(conv, idx), title, date, "claude", "\n\n".join(turns))


def chatgpt_node_text(node: Dict[str, Any]) -> Tuple[str, str]:
    msg = node.get("message") or {}
    role = msg.get("author", {}).get("role", "")
    if role not in ("user", "assistant"):
        return "", ""
    label = "Human" if role == "user" else "Assistant"
    text = extract_content_text(msg.get("content"))
    return label, text


def parse_chatgpt(conv: Dict[str, Any], idx: int) -> ParsedConversation:
    title = conv.get("title", "") or conv.get("name", "")
    date = ts_to_date(conv.get("create_time") or conv.get("created_at") or conv.get("update_time"))
    mapping: Dict[str, Any] = conv.get("mapping", {}) or {}

    ordered_ids: List[str] = []
    current_node = conv.get("current_node")
    # Preferred path: current visible branch, from current_node back to root.
    if current_node and current_node in mapping:
        cur = current_node
        seen = set()
        while cur and cur in mapping and cur not in seen:
            seen.add(cur)
            ordered_ids.append(cur)
            cur = mapping[cur].get("parent")
        ordered_ids.reverse()
    else:
        # Fallback: choose a root and walk the longest child path.
        roots = [uid for uid, node in mapping.items() if not node.get("parent") or node.get("parent") not in mapping]
        root = roots[0] if roots else (next(iter(mapping.keys())) if mapping else None)

        def longest_path(uid: Optional[str]) -> List[str]:
            if not uid or uid not in mapping:
                return []
            children = mapping[uid].get("children", []) or []
            if not children:
                return [uid]
            child_paths = [longest_path(c) for c in children]
            return [uid] + max(child_paths, key=len, default=[])

        ordered_ids = longest_path(root)

    turns: List[str] = []
    for uid in ordered_ids:
        label, text = chatgpt_node_text(mapping.get(uid, {}))
        if label and text:
            turns.append(f"{label}: {text}")

    return ParsedConversation(safe_uuid(conv, idx), title, date, "chatgpt", "\n\n".join(turns))


def parse_conversations_file(input_file: str | Path) -> List[ParsedConversation]:
    with open(input_file, encoding="utf-8") as f:
        data = json.load(f)
    fmt = detect_format(data)
    if fmt == "unknown":
        raise ValueError("无法识别 conversations.json 格式：需要 Claude 或 ChatGPT 导出格式")
    parsed: List[ParsedConversation] = []
    for idx, conv in enumerate(data):
        if fmt == "claude":
            item = parse_claude(conv, idx)
        else:
            item = parse_chatgpt(conv, idx)
        if item.text.strip():
            parsed.append(item)
    return parsed


def write_jsonl(path: str | Path, rows: Iterable[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    if not Path(path).exists():
        return []
    rows: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_summaries(path: str | Path = SUMMARIES_FILE) -> List[Dict[str, Any]]:
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_summaries(rows: List[Dict[str, Any]], path: str | Path = SUMMARIES_FILE) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)


def make_embedding_text(item: Dict[str, Any]) -> str:
    parts = [
        item.get("title", ""),
        item.get("domain", ""),
        item.get("purpose", ""),
        item.get("depth", ""),
        " ".join(item.get("keywords", []) or []),
        " ".join(item.get("entities", []) or []),
        " ".join(item.get("tags", []) or []),
        item.get("summary", ""),
        item.get("notable", "") or "",
    ]
    return " | ".join(str(p) for p in parts if p)


def get_token_encoder(model: str = SUMMARY_MODEL):
    try:
        import tiktoken

        try:
            return tiktoken.encoding_for_model(model)
        except Exception:
            return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def count_tokens(text: str, model: str = SUMMARY_MODEL) -> int:
    enc = get_token_encoder(model)
    if enc is None:
        # Conservative fallback: CJK is often closer to 1 char/token; English closer to 4 chars/token.
        cjk_chars = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        other_chars = max(0, len(text) - cjk_chars)
        return int(cjk_chars * 0.9 + other_chars / 4) + 1
    return len(enc.encode(text))


def estimate_cost(input_tokens: int, output_tokens: int, model: str) -> float:
    price = MODEL_PRICES_PER_1M.get(model, MODEL_PRICES_PER_1M.get("gpt-5.4-nano", {}))
    return input_tokens / 1_000_000 * price.get("input", 0.0) + output_tokens / 1_000_000 * price.get("output", 0.0)


def load_index(
    summaries_file: str | Path = SUMMARIES_FILE,
    embeddings_file: str | Path = EMBEDDINGS_FILE,
) -> Tuple[Dict[str, Dict[str, Any]], List[str], np.ndarray]:
    summaries = load_summaries(summaries_file)
    summary_map = {s["uuid"]: s for s in summaries if "uuid" in s}
    data = np.load(embeddings_file, allow_pickle=True)
    uuids = [str(u) for u in list(data["uuids"])]
    vectors = data["vectors"].astype(np.float32)
    vectors = normalize(vectors)
    aligned_uuids, aligned_vecs = [], []
    for uid, vec in zip(uuids, vectors):
        if uid in summary_map:
            aligned_uuids.append(uid)
            aligned_vecs.append(vec)
    return summary_map, aligned_uuids, np.array(aligned_vecs, dtype=np.float32)


def semantic_search(query_vec: np.ndarray, uuids: List[str], vectors: np.ndarray, top_k: int = 8) -> List[Tuple[str, float]]:
    if vectors.size == 0:
        return []
    scores = vectors @ query_vec
    top_idx = np.argsort(scores)[::-1][:top_k]
    return [(uuids[i], float(scores[i])) for i in top_idx]


def load_conversation_text_map(path: str | Path = CONVERSATION_TEXTS_FILE) -> Dict[str, Dict[str, Any]]:
    return {row.get("uuid", ""): row for row in load_jsonl(path) if row.get("uuid")}


def format_result(rank: int, uid: str, score: float, summary_map: Dict[str, Dict[str, Any]]) -> str:
    s = summary_map.get(uid, {})
    lines = [
        f"[{rank}] {s.get('title', '（无标题）')}",
        f"    UUID：{uid}",
        f"    日期：{s.get('date', '')}  领域：{s.get('domain', '')}  用途：{s.get('purpose', '')}  深度：{s.get('depth', '')}",
        f"    关键词：{', '.join(s.get('keywords', []) or [])}",
        f"    摘要：{s.get('summary', '')}",
    ]
    if s.get("notable"):
        lines.append(f"    亮点：{s['notable']}")
    lines.append(f"    相关度：{score:.3f}")
    return "\n".join(lines)


def make_handoff_pack(
    query: str,
    results: List[Tuple[str, float]],
    summary_map: Dict[str, Dict[str, Any]],
    text_map: Dict[str, Dict[str, Any]],
    max_chars_per_conversation: int = 4500,
) -> str:
    lines: List[str] = []
    lines.append("# 历史对话信息包 / Handoff Pack")
    lines.append("")
    lines.append("## 给网页版 ChatGPT 的使用说明")
    lines.append("请基于下面的信息回答我的问题。优先使用每条记录的摘要、关键词、亮点和原文节选；如果信息不足，请明确指出缺口，不要编造。回答时可以用 [UUID: ...] 标注依据。")
    lines.append("")
    lines.append("## 当前问题")
    lines.append(query or "（未指定；请根据下面选中的历史对话继续分析。）")
    lines.append("")
    lines.append("## 相关历史对话概览")
    for i, (uid, score) in enumerate(results, 1):
        s = summary_map.get(uid, {})
        lines.append(f"### {i}. {s.get('title', '（无标题）')}")
        lines.append(f"- UUID: {uid}")
        lines.append(f"- 相关度: {score:.3f}")
        lines.append(f"- 日期: {s.get('date', '')}")
        lines.append(f"- 领域/用途/深度: {s.get('domain', '')} / {s.get('purpose', '')} / {s.get('depth', '')}")
        lines.append(f"- 关键词: {', '.join(s.get('keywords', []) or [])}")
        if s.get("entities"):
            lines.append(f"- 实体: {', '.join(s.get('entities', []) or [])}")
        lines.append(f"- 摘要: {s.get('summary', '')}")
        if s.get("notable"):
            lines.append(f"- 特别之处: {s.get('notable')}")
        lines.append("")
    lines.append("## 原文节选")
    for i, (uid, score) in enumerate(results, 1):
        s = summary_map.get(uid, {})
        raw = text_map.get(uid, {}).get("text", "")
        excerpt = raw[:max_chars_per_conversation]
        omitted = len(raw) - len(excerpt)
        lines.append(f"### 原文节选 {i}: {s.get('title', '（无标题）')} [UUID: {uid}]")
        lines.append("```text")
        lines.append(excerpt)
        if omitted > 0:
            lines.append(f"\n...（后续省略 {omitted} 字；如需完整内容，请回到本地索引按 UUID 打开。）")
        lines.append("```")
        lines.append("")
    return "\n".join(lines)


