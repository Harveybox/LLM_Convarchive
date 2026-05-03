#!/usr/bin/env python3
"""Step 2: generate OpenAI embeddings for summaries."""

from __future__ import annotations

import os
import sys
import time

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

from archive_core import load_summaries, make_embedding_text
from config import EMBED_BATCH_SIZE, EMBEDDING_MODEL, EMBEDDINGS_FILE, SUMMARIES_FILE

load_dotenv()


def main() -> None:
    if not os.path.exists(SUMMARIES_FILE):
        print(f"[ERROR] Missing {SUMMARIES_FILE}; run python 1_parse.py first")
        sys.exit(1)

    summaries = load_summaries(SUMMARIES_FILE)
    print(f"[INFO] Summaries: {len(summaries)}")

    existing_uuids = []
    existing_vecs = []
    if os.path.exists(EMBEDDINGS_FILE):
        data = np.load(EMBEDDINGS_FILE, allow_pickle=True)
        existing_uuids = [str(u) for u in list(data["uuids"])]
        existing_vecs = list(data["vectors"])
        print(f"[INFO] Existing vectors: {len(existing_uuids)}; skipped")

    existing_set = set(existing_uuids)
    to_process = [s for s in summaries if s.get("uuid", "") not in existing_set]
    print(f"[INFO] To embed: {len(to_process)}\n")
    if not to_process:
        print("[OK] All summaries already have vectors")
        return

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    all_uuids = list(existing_uuids)
    all_vecs = list(existing_vecs)

    for i in tqdm(range(0, len(to_process), EMBED_BATCH_SIZE), desc="embedding", ascii=True, dynamic_ncols=False):
        batch = to_process[i : i + EMBED_BATCH_SIZE]
        texts = [make_embedding_text(item) for item in batch]
        uuids = [item.get("uuid", f"item_{i+j}") for j, item in enumerate(batch)]
        for attempt in range(4):
            try:
                resp = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
                vecs = [e.embedding for e in resp.data]
                all_uuids.extend(uuids)
                all_vecs.extend(vecs)
                np.savez(
                    EMBEDDINGS_FILE,
                    uuids=np.array(all_uuids),
                    vectors=np.array(all_vecs, dtype=np.float32),
                    model=np.array([EMBEDDING_MODEL]),
                )
                break
            except Exception as e:
                wait = min(60, 2**attempt * 5)
                print(f"\n    [WARN] Error: {e}; retrying in {wait}s...")
                time.sleep(wait)
        else:
            print("    [WARN] This batch failed; continuing to next batch.")

    print(f"\n[OK] Vectors saved: {EMBEDDINGS_FILE} (total={len(all_uuids)})")
    print("[NEXT] python 3_cluster.py")


if __name__ == "__main__":
    main()
