#!/usr/bin/env python3
"""Estimate token usage and cost before indexing."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, List

from archive_core import count_tokens, estimate_cost, parse_conversations_file
from config import (
    BATCH_DISCOUNT_FACTOR,
    EMBEDDING_MODEL,
    MAX_CONTENT_CHARS,
    MODEL_PRICES_PER_1M,
    SUMMARY_MODEL,
    TOKEN_REPORT_JSON,
    TOKEN_REPORT_MD,
)

PROMPT_OVERHEAD_TOKENS = 650
EST_OUTPUT_TOKENS_PER_CONV = 330
EST_EMBED_TOKENS_PER_SUMMARY = 140


def estimate(input_file: str, max_content_chars: int = MAX_CONTENT_CHARS, model: str = SUMMARY_MODEL) -> Dict:
    conversations = parse_conversations_file(input_file)
    rows: List[Dict] = []
    total_raw_tokens = 0
    total_capped_tokens = 0
    for c in conversations:
        raw_tokens = count_tokens(c.text, model)
        capped_text = c.text[:max_content_chars]
        capped_tokens = count_tokens(capped_text, model)
        total_raw_tokens += raw_tokens
        total_capped_tokens += capped_tokens
        rows.append(
            {
                "uuid": c.uuid,
                "title": c.title,
                "date": c.date,
                "raw_tokens": raw_tokens,
                "capped_tokens": capped_tokens,
            }
        )
    n = len(conversations)
    summary_input_tokens = total_capped_tokens + n * PROMPT_OVERHEAD_TOKENS
    summary_output_tokens = n * EST_OUTPUT_TOKENS_PER_CONV
    embedding_tokens = n * EST_EMBED_TOKENS_PER_SUMMARY
    summary_cost = estimate_cost(summary_input_tokens, summary_output_tokens, model)
    embed_price = MODEL_PRICES_PER_1M.get(EMBEDDING_MODEL, {"input": 0.02})["input"]
    embedding_cost = embedding_tokens / 1_000_000 * embed_price
    total_cost = summary_cost + embedding_cost
    report = {
        "input_file": input_file,
        "model": model,
        "embedding_model": EMBEDDING_MODEL,
        "max_content_chars": max_content_chars,
        "num_conversations": n,
        "assumptions": {
            "prompt_overhead_tokens_per_conversation": PROMPT_OVERHEAD_TOKENS,
            "estimated_output_tokens_per_conversation": EST_OUTPUT_TOKENS_PER_CONV,
            "estimated_embedding_tokens_per_summary": EST_EMBED_TOKENS_PER_SUMMARY,
        },
        "tokens": {
            "raw_conversation_tokens": total_raw_tokens,
            "capped_conversation_tokens": total_capped_tokens,
            "summary_input_tokens": summary_input_tokens,
            "summary_output_tokens": summary_output_tokens,
            "embedding_input_tokens": embedding_tokens,
            "total_api_tokens": summary_input_tokens + summary_output_tokens + embedding_tokens,
        },
        "cost_usd_standard_estimate": {
            "summary": round(summary_cost, 4),
            "embedding": round(embedding_cost, 4),
            "total": round(total_cost, 4),
        },
        "cost_usd_batch_or_flex_rough_estimate": {
            "summary": round(summary_cost * BATCH_DISCOUNT_FACTOR, 4),
            "embedding": round(embedding_cost, 4),
            "total": round(summary_cost * BATCH_DISCOUNT_FACTOR + embedding_cost, 4),
        },
        "largest_conversations": sorted(rows, key=lambda r: r["capped_tokens"], reverse=True)[:20],
    }
    return report


def write_report(report: Dict) -> None:
    with open(TOKEN_REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    t = report["tokens"]
    c = report["cost_usd_standard_estimate"]
    cb = report["cost_usd_batch_or_flex_rough_estimate"]
    lines = [
        "# Token 与费用预估报告",
        "",
        f"- 输入文件：`{report['input_file']}`",
        f"- 对话数：{report['num_conversations']}",
        f"- 摘要模型：`{report['model']}`",
        f"- Embedding 模型：`{report['embedding_model']}`",
        f"- 单个对话传给摘要模型的字符上限：{report['max_content_chars']}",
        "",
        "## Token 预估",
        "",
        f"- 原始对话总 token：{t['raw_conversation_tokens']:,}",
        f"- 截断后对话 token：{t['capped_conversation_tokens']:,}",
        f"- 摘要输入 token：{t['summary_input_tokens']:,}",
        f"- 摘要输出 token：{t['summary_output_tokens']:,}",
        f"- Embedding 输入 token：{t['embedding_input_tokens']:,}",
        f"- 合计 API token：{t['total_api_tokens']:,}",
        "",
        "## 费用预估（USD）",
        "",
        f"- 标准模式：摘要 ${c['summary']}, embedding ${c['embedding']}, 合计 **${c['total']}**",
        f"- Batch/Flex 粗略估计：摘要 ${cb['summary']}, embedding ${cb['embedding']}, 合计 **${cb['total']}**",
        "",
        "## 最大的 20 条对话（按截断后 token）",
        "",
    ]
    for r in report["largest_conversations"]:
        lines.append(f"- {r['capped_tokens']:,} token | {r.get('date','')} | {r.get('title','（无标题）')} | `{r['uuid']}`")
    with open(TOKEN_REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    input_file = sys.argv[1] if len(sys.argv) > 1 else "conversations.json"
    if not os.path.exists(input_file):
        print(f"[ERROR] File not found: {input_file}")
        sys.exit(1)
    report = estimate(input_file)
    write_report(report)
    print(f"[OK] Reports saved: {TOKEN_REPORT_JSON}, {TOKEN_REPORT_MD}")
    print(json.dumps(report["tokens"], ensure_ascii=True, indent=2))
    print("Cost estimate:", json.dumps(report["cost_usd_standard_estimate"], ensure_ascii=True))


if __name__ == "__main__":
    main()
