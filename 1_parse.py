#!/usr/bin/env python3
"""Step 1: parse conversations.json and generate structured summaries with OpenAI."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

from archive_core import (
    SUMMARY_SCHEMA,
    SYSTEM_PROMPT,
    parse_conversations_file,
    save_summaries,
    load_summaries,
    write_jsonl,
)
from config import (
    CONVERSATION_TEXTS_FILE,
    MAX_CONTENT_CHARS,
    MAX_OUTPUT_TOKENS,
    RESUME,
    SUMMARY_MODEL,
    SUMMARIES_FILE,
)

load_dotenv()


def extract_output_text(resp: Any) -> str:
    txt = getattr(resp, "output_text", None)
    if txt:
        return txt.strip()
    # Fallback for older SDK object shapes.
    try:
        chunks = []
        for item in resp.output:
            for c in getattr(item, "content", []) or []:
                if getattr(c, "type", "") in ("output_text", "text"):
                    chunks.append(getattr(c, "text", ""))
        if chunks:
            return "".join(chunks).strip()
    except Exception:
        pass
    return str(resp).strip()


def clean_json_text(raw: str) -> str:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("```", 2)[1]
        if raw.lstrip().startswith("json"):
            raw = raw.lstrip()[4:]
    # Keep only the first JSON object if the model wrapped anything around it.
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        raw = raw[start : end + 1]
    return raw.strip()


def call_openai_summary(client: OpenAI, content: str, title: str, date: str) -> Dict[str, Any]:
    preview = content[:MAX_CONTENT_CHARS]
    user_msg = f"标题：{title or '（无）'}\n日期：{date or '（未知）'}\n\n对话内容：\n{preview}"

    for attempt in range(4):
        try:
            try:
                resp = client.responses.create(
                    model=SUMMARY_MODEL,
                    input=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                    text={
                        "format": {
                            "type": "json_schema",
                            "name": "conversation_summary",
                            "schema": SUMMARY_SCHEMA,
                            "strict": True,
                        }
                    },
                    max_output_tokens=MAX_OUTPUT_TOKENS,
                )
                raw = extract_output_text(resp)
            except TypeError:
                # SDK/API fallback: JSON object mode, less strict but widely supported.
                resp = client.chat.completions.create(
                    model=SUMMARY_MODEL,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                    response_format={"type": "json_object"},
                    max_tokens=MAX_OUTPUT_TOKENS,
                )
                raw = resp.choices[0].message.content or "{}"
            return json.loads(clean_json_text(raw))
        except json.JSONDecodeError as e:
            return {
                "title": title or "（无标题）",
                "date": date,
                "domain": "其他",
                "purpose": "工具使用",
                "depth": "中等/应用",
                "keywords": [],
                "entities": [],
                "tags": [],
                "summary": f"JSON解析失败：{str(e)[:80]}",
                "notable": None,
                "error": "json_parse_failed",
            }
        except Exception as e:
            wait = min(60, 2**attempt * 5)
            print(f"\n    [WARN] API error: {e}; retrying in {wait}s...")
            time.sleep(wait)
    return {
        "title": title or "（无标题）",
        "date": date,
        "domain": "其他",
        "purpose": "工具使用",
        "depth": "中等/应用",
        "keywords": [],
        "entities": [],
        "tags": [],
        "summary": "摘要生成失败，已保留原始对话，可稍后重跑。",
        "notable": None,
        "error": "failed_after_retries",
    }


def main() -> None:
    input_file = sys.argv[1] if len(sys.argv) > 1 else "conversations.json"
    if not os.path.exists(input_file):
        print(f"[ERROR] File not found: {input_file}")
        sys.exit(1)

    parsed = parse_conversations_file(input_file)
    print(f"[INFO] Input file: {input_file}")
    print(f"[INFO] Valid conversations: {len(parsed)}")

    # Save raw readable texts first, so offline handoff works even if summarization stops midway.
    write_jsonl(
        CONVERSATION_TEXTS_FILE,
        [
            {
                "uuid": c.uuid,
                "title": c.title,
                "date": c.date,
                "source_format": c.source_format,
                "text": c.text,
            }
            for c in parsed
        ],
    )
    print(f"[OK] Raw text library saved: {CONVERSATION_TEXTS_FILE}")

    existing = {}
    if RESUME and Path(SUMMARIES_FILE).exists():
        existing_list = load_summaries(SUMMARIES_FILE)
        existing = {r["uuid"]: r for r in existing_list if "uuid" in r}
        print(f"[INFO] Existing summaries: {len(existing)}; skipped")

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    results = list(existing.values())
    to_process = [c for c in parsed if c.uuid not in existing]
    print(f"[INFO] To process: {len(to_process)}\n")

    for c in tqdm(to_process, desc="summarizing", ascii=True, dynamic_ncols=False):
        summary = call_openai_summary(client, c.text, c.title, c.date)
        summary["uuid"] = c.uuid
        summary["source_format"] = c.source_format
        if not summary.get("title"):
            summary["title"] = c.title or "（无标题）"
        if not summary.get("date"):
            summary["date"] = c.date
        results.append(summary)
        if len(results) % 10 == 0:
            save_summaries(results, SUMMARIES_FILE)

    save_summaries(results, SUMMARIES_FILE)
    print(f"\n[OK] Summaries saved: {SUMMARIES_FILE} (total={len(results)})")
    print("[NEXT] python 2_embed.py")


if __name__ == "__main__":
    main()
