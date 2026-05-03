#!/usr/bin/env python3
"""Step 4: search indexed conversations.

Modes:
  - semantic: OpenAI query embedding, best recall, needs API key.
  - offline: local TF-IDF search, no API needed after index is built.

Usage:
  python 4_search.py
  python 4_search.py "ECG 滤波器实验" --mode offline
  python 4_search.py "UAV VB IMM" --mode semantic --pack
  python 4_search.py --open <uuid>
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from sklearn.preprocessing import normalize

from archive_core import (
    format_result,
    load_conversation_text_map,
    load_index,
    load_summaries,
    make_handoff_pack,
    semantic_search,
)
from config import (
    EMBEDDING_MODEL,
    EMBEDDINGS_FILE,
    HANDOFF_DIR,
    LEXICAL_INDEX_FILE,
    SUMMARIES_FILE,
    TOP_K,
)

load_dotenv()


def embed_query(client: OpenAI, query: str) -> np.ndarray:
    resp = client.embeddings.create(model=EMBEDDING_MODEL, input=[query])
    vec = np.array(resp.data[0].embedding, dtype=np.float32)
    return normalize(vec.reshape(1, -1))[0]


def offline_search(query: str, top_k: int = TOP_K) -> List[Tuple[str, float]]:
    if not Path(LEXICAL_INDEX_FILE).exists():
        print(f"[ERROR] Missing {LEXICAL_INDEX_FILE}. Run python 3_cluster.py first.")
        return []
    idx = joblib.load(LEXICAL_INDEX_FILE)
    vectorizer = idx["vectorizer"]
    matrix = idx["matrix"]
    uuids = idx["uuids"]
    qv = vectorizer.transform([query])
    scores = (matrix @ qv.T).toarray().ravel()
    top_idx = np.argsort(scores)[::-1][:top_k]
    return [(uuids[i], float(scores[i])) for i in top_idx if scores[i] > 0 or i < top_k]


def open_by_uuid(uid: str) -> None:
    text_map = load_conversation_text_map()
    item = text_map.get(uid)
    if not item:
        print(f"[ERROR] UUID not found: {uid}")
        return
    print("=" * 80)
    print(f"{item.get('title','(untitled)')} | {item.get('date','')} | UUID:{uid}")
    print("=" * 80)
    print(item.get("text", ""))


def save_pack(query: str, results: List[Tuple[str, float]], summary_map: Dict, max_chars: int = 4500) -> str:
    os.makedirs(HANDOFF_DIR, exist_ok=True)
    text_map = load_conversation_text_map()
    content = make_handoff_pack(query, results, summary_map, text_map, max_chars)
    safe_name = "handoff_" + "".join(ch if ch.isalnum() else "_" for ch in query[:40]).strip("_")
    if not safe_name or safe_name == "handoff_":
        safe_name = "handoff_pack"
    path = os.path.join(HANDOFF_DIR, safe_name + ".md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return path


def run_query(query: str, mode: str, top_k: int) -> Tuple[Dict, List[Tuple[str, float]]]:
    summaries = load_summaries(SUMMARIES_FILE)
    summary_map = {s["uuid"]: s for s in summaries if "uuid" in s}
    if mode == "offline":
        results = offline_search(query, top_k)
    else:
        if not Path(EMBEDDINGS_FILE).exists():
            print(f"[ERROR] Missing {EMBEDDINGS_FILE}; run python 2_embed.py first")
            return summary_map, []
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        summary_map, uuids, vectors = load_index(SUMMARIES_FILE, EMBEDDINGS_FILE)
        query_vec = embed_query(client, query)
        results = semantic_search(query_vec, uuids, vectors, top_k)
    return summary_map, results


def interactive_mode(default_mode: str = "offline") -> None:
    print("\n" + "=" * 64)
    print("  LLM Archive Search")
    print("  Enter query; :open 1 opens first result; :pack creates handoff pack; q exits")
    print(f"  Mode: {default_mode} (offline=no API; semantic=OpenAI query embedding)")
    print("=" * 64)
    last_results: List[Tuple[str, float]] = []
    last_summary_map: Dict = {}
    last_query = ""
    while True:
        try:
            query = input("\nSearch 搜索：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye")
            break
        if not query:
            continue
        if query.lower() in ("q", "quit", "exit", "退出"):
            print("Bye")
            break
        if query.startswith(":open"):
            parts = query.split()
            if len(parts) >= 2 and parts[1].isdigit():
                n = int(parts[1])
                if 1 <= n <= len(last_results):
                    open_by_uuid(last_results[n - 1][0])
                else:
                    print("[WARN] Result number out of range")
            elif len(parts) >= 2:
                open_by_uuid(parts[1])
            else:
                print("Usage: :open 1 or :open <uuid>")
            continue
        if query.startswith(":pack"):
            if not last_results:
                print("[WARN] No search results yet")
                continue
            path = save_pack(last_query, last_results, last_summary_map)
            print(f"[OK] Handoff pack saved: {path}")
            continue

        print("[INFO] Searching...")
        last_query = query
        last_summary_map, last_results = run_query(query, default_mode, TOP_K)
        print(f"\n[INFO] Found {len(last_results)} related conversations:\n")
        for rank, (uid, score) in enumerate(last_results, 1):
            print(format_result(rank, uid, score, last_summary_map))
            print()
        print("Tip: enter :pack to create a ChatGPT web handoff pack.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query", nargs="*", help="自然语言查询")
    parser.add_argument("--mode", choices=["offline", "semantic"], default="offline", help="offline 无需 API；semantic 需要 OpenAI")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--open", dest="open_uuid", help="按 UUID 打开原始对话")
    parser.add_argument("--pack", action="store_true", help="为本次搜索结果生成 handoff markdown 信息包")
    parser.add_argument("--max-chars", type=int, default=4500, help="信息包中每条原文节选最大字符数")
    args = parser.parse_args()

    if args.open_uuid:
        open_by_uuid(args.open_uuid)
        return

    query = " ".join(args.query).strip()
    if not query:
        interactive_mode(args.mode)
        return

    summary_map, results = run_query(query, args.mode, args.top_k)
    for rank, (uid, score) in enumerate(results, 1):
        print(format_result(rank, uid, score, summary_map))
        print()
    if args.pack:
        path = save_pack(query, results, summary_map, args.max_chars)
        print(f"[OK] Handoff pack saved: {path}")


if __name__ == "__main__":
    main()
