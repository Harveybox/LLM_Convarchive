#!/usr/bin/env python3
"""Generate a copy-paste/upload handoff pack for ChatGPT web, without API calls.

Examples:
  python 5_pack.py --query "UAV VB IMM" --top-k 8
  python 5_pack.py --uuids uuid1 uuid2 --title "ECG report pack"
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np

from archive_core import load_conversation_text_map, load_summaries, make_handoff_pack
from config import HANDOFF_DIR, LEXICAL_INDEX_FILE, SUMMARIES_FILE


def offline_search(query: str, top_k: int) -> List[Tuple[str, float]]:
    if not Path(LEXICAL_INDEX_FILE).exists():
        raise FileNotFoundError(f"找不到 {LEXICAL_INDEX_FILE}，请先运行 python 3_cluster.py")
    idx = joblib.load(LEXICAL_INDEX_FILE)
    qv = idx["vectorizer"].transform([query])
    scores = (idx["matrix"] @ qv.T).toarray().ravel()
    top_idx = np.argsort(scores)[::-1][:top_k]
    return [(idx["uuids"][i], float(scores[i])) for i in top_idx]


def safe_filename(text: str) -> str:
    text = text.strip() or "handoff_pack"
    return "".join(ch if ch.isalnum() else "_" for ch in text[:50]).strip("_") or "handoff_pack"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", default="", help="用离线 TF-IDF 搜索相关历史对话")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--uuids", nargs="*", default=[], help="直接指定要打包的 UUID")
    parser.add_argument("--title", default="", help="输出文件名/包标题")
    parser.add_argument("--max-chars", type=int, default=4500, help="每条原文节选最大字符数")
    parser.add_argument("--out", default="", help="输出 .md 路径")
    args = parser.parse_args()

    summaries = load_summaries(SUMMARIES_FILE)
    summary_map = {s["uuid"]: s for s in summaries if "uuid" in s}

    if args.uuids:
        results = [(uid, 1.0) for uid in args.uuids if uid in summary_map]
        query = args.query or args.title or "基于指定 UUID 的历史对话信息包"
    elif args.query:
        results = offline_search(args.query, args.top_k)
        query = args.query
    else:
        raise SystemExit("请提供 --query 或 --uuids")

    os.makedirs(HANDOFF_DIR, exist_ok=True)
    text_map = load_conversation_text_map()
    content = make_handoff_pack(query, results, summary_map, text_map, args.max_chars)
    out = args.out or os.path.join(HANDOFF_DIR, safe_filename(args.title or args.query) + ".md")
    with open(out, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"[OK] Handoff pack saved: {out}")


if __name__ == "__main__":
    main()
