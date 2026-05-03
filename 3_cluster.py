#!/usr/bin/env python3
"""Step 3: cluster summaries and build human/machine readable directories.

Also builds a local TF-IDF index so later search and handoff-pack generation can work without API.
"""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from typing import Any, Dict, List

import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from archive_core import load_summaries, make_embedding_text
from config import (
    DIRECTORY_JSON,
    DIRECTORY_MD,
    EMBEDDINGS_FILE,
    LEXICAL_INDEX_FILE,
    N_CLUSTERS,
    SUMMARIES_FILE,
)


def load_data():
    summaries = load_summaries(SUMMARIES_FILE)
    summary_map = {s["uuid"]: s for s in summaries if "uuid" in s}
    data = np.load(EMBEDDINGS_FILE, allow_pickle=True)
    uuids = [str(u) for u in list(data["uuids"])]
    vectors = data["vectors"].astype(np.float32)
    vectors = normalize(vectors)
    aligned_uuids, aligned_vecs, aligned_summaries = [], [], []
    for uid, vec in zip(uuids, vectors):
        if uid in summary_map:
            aligned_uuids.append(uid)
            aligned_vecs.append(vec)
            aligned_summaries.append(summary_map[uid])
    return aligned_uuids, np.array(aligned_vecs, dtype=np.float32), aligned_summaries


def cluster_label(cluster_summaries: List[Dict[str, Any]]) -> str:
    domains = Counter(s.get("domain", "") for s in cluster_summaries if s.get("domain"))
    keywords = Counter()
    for s in cluster_summaries:
        for field in ("keywords", "entities", "tags"):
            for kw in s.get(field, []) or []:
                keywords[str(kw)] += 1
    top_domain = domains.most_common(1)[0][0] if domains else ""
    top_kws = [k for k, _ in keywords.most_common(4)]
    return f"{top_domain}：{' · '.join(top_kws)}" if top_kws else top_domain or "杂项"


def entry_from_summary(s: Dict[str, Any], cluster_id: int) -> Dict[str, Any]:
    return {
        "uuid": s.get("uuid"),
        "title": s.get("title", "（无标题）"),
        "date": s.get("date", ""),
        "domain": s.get("domain", ""),
        "purpose": s.get("purpose", ""),
        "depth": s.get("depth", ""),
        "keywords": s.get("keywords", []) or [],
        "entities": s.get("entities", []) or [],
        "tags": s.get("tags", []) or [],
        "summary": s.get("summary", ""),
        "notable": s.get("notable"),
        "cluster_id": int(cluster_id),
    }


def build_directory(summaries: List[Dict[str, Any]], cluster_labels: np.ndarray) -> Dict[str, Any]:
    directory: Dict[str, Any] = {
        "all": [],
        "by_semantic_cluster": defaultdict(list),
        "by_domain": defaultdict(list),
        "by_purpose": defaultdict(list),
        "by_depth": defaultdict(list),
        "by_date": defaultdict(list),
        "by_keyword": defaultdict(list),
        "by_entity": defaultdict(list),
        "by_tag": defaultdict(list),
    }
    for s, cid in zip(summaries, cluster_labels):
        entry = entry_from_summary(s, int(cid))
        directory["all"].append(entry)
        directory["by_semantic_cluster"][str(cid)].append(entry)
        directory["by_domain"][entry["domain"] or "其他"].append(entry)
        directory["by_purpose"][entry["purpose"] or "其他"].append(entry)
        directory["by_depth"][entry["depth"] or "未知"].append(entry)
        directory["by_date"][(entry["date"] or "未知")[:7]].append(entry)
        for kw in entry["keywords"]:
            directory["by_keyword"][kw].append(entry)
        for ent in entry["entities"]:
            directory["by_entity"][ent].append(entry)
        for tag in entry["tags"]:
            directory["by_tag"][tag].append(entry)
    return directory


def write_markdown(directory: Dict[str, Any], cluster_name_map: Dict[str, str]) -> str:
    lines = ["# 对话历史目录纲要", "", f"**总计：{len(directory['all'])} 个对话**", ""]
    lines += ["## 一、按领域分布", ""]
    for domain, items in sorted(directory["by_domain"].items(), key=lambda x: -len(x[1])):
        lines.append(f"### {domain}（{len(items)} 个）")
        for item in sorted(items, key=lambda x: x.get("date", ""), reverse=True)[:8]:
            lines.append(f"- **{item['title']}** ({item['date']}) — {item['summary']} `UUID:{item['uuid']}`")
        if len(items) > 8:
            lines.append(f"  *…及其他 {len(items)-8} 个*")
        lines.append("")

    lines += ["## 二、语义聚类", ""]
    for cid, items in sorted(directory["by_semantic_cluster"].items(), key=lambda x: -len(x[1])):
        lines.append(f"### 聚类 {int(cid)+1}：{cluster_name_map.get(cid, '未命名')}（{len(items)} 个）")
        for item in sorted(items, key=lambda x: x.get("date", ""), reverse=True)[:6]:
            lines.append(f"- **{item['title']}** ({item['date']}): {item['summary']} `UUID:{item['uuid']}`")
        if len(items) > 6:
            lines.append(f"  *…及其他 {len(items)-6} 个*")
        lines.append("")

    lines += ["## 三、按讨论深度", ""]
    for depth, items in sorted(directory["by_depth"].items(), key=lambda x: -len(x[1])):
        lines.append(f"- **{depth}**：{len(items)} 个")
    lines.append("")

    lines += ["## 四、按使用目的", ""]
    for purpose, items in sorted(directory["by_purpose"].items(), key=lambda x: -len(x[1])):
        lines.append(f"- **{purpose}**：{len(items)} 个")
    lines.append("")

    lines += ["## 五、高频关键词", ""]
    kw_counts = sorted(((kw, len(items)) for kw, items in directory["by_keyword"].items()), key=lambda x: -x[1])[:50]
    lines.append("、".join(f"{kw}×{n}" for kw, n in kw_counts))
    lines.append("")

    lines += ["## 六、时间线", ""]
    for ym, items in sorted(directory["by_date"].items()):
        domains = Counter(i["domain"] for i in items)
        top = ", ".join(f"{d}×{n}" for d, n in domains.most_common(3))
        lines.append(f"- **{ym}**：{len(items)} 个对话 — {top}")
    lines.append("")
    return "\n".join(lines)


def build_lexical_index(summaries: List[Dict[str, Any]]) -> None:
    texts = [make_embedding_text(s) for s in summaries]
    uuids = [s.get("uuid", "") for s in summaries]
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1, max_features=120_000)
    matrix = vectorizer.fit_transform(texts)
    joblib.dump({"vectorizer": vectorizer, "matrix": matrix, "uuids": uuids}, LEXICAL_INDEX_FILE)
    print(f"[OK] Offline keyword/TF-IDF index saved: {LEXICAL_INDEX_FILE}")


def main() -> None:
    if not os.path.exists(SUMMARIES_FILE) or not os.path.exists(EMBEDDINGS_FILE):
        print("[ERROR] Missing summaries.json or embeddings.npz; run python 1_parse.py and python 2_embed.py first")
        raise SystemExit(1)
    print("[INFO] Loading data...")
    uuids, vectors, summaries = load_data()
    print(f"[INFO] Valid records: {len(summaries)}")
    if not summaries:
        print("[ERROR] No valid records")
        return

    n_clusters = max(1, min(N_CLUSTERS, len(summaries)))
    print(f"[INFO] Semantic clustering: K={n_clusters}")
    if n_clusters == 1:
        labels = np.zeros(len(summaries), dtype=int)
    else:
        km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = km.fit_predict(vectors)

    groups = defaultdict(list)
    for s, cid in zip(summaries, labels):
        groups[str(cid)].append(s)
    cluster_name_map = {cid: cluster_label(items) for cid, items in groups.items()}

    print("[INFO] Building directory...")
    directory = build_directory(summaries, labels)
    directory["cluster_names"] = cluster_name_map
    with open(DIRECTORY_JSON, "w", encoding="utf-8") as f:
        json.dump(directory, f, ensure_ascii=False, indent=2, default=list)
    print(f"[OK] Directory JSON saved: {DIRECTORY_JSON}")

    md = write_markdown(directory, cluster_name_map)
    with open(DIRECTORY_MD, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"[OK] Directory markdown saved: {DIRECTORY_MD}")

    build_lexical_index(summaries)

    print("\n[INFO] Domain counts saved in directory.md; top counts:")
    for i, (_domain, count) in enumerate(Counter(s.get("domain", "other") for s in summaries).most_common(), 1):
        print(f"  #{i}: {count} conversations")
    print("\n[NEXT] python 4_search.py or streamlit run 5_app.py")


if __name__ == "__main__":
    main()
