#!/usr/bin/env python3
"""Step 0: environment and OpenAI connection check."""

from __future__ import annotations

import os
import sys
from dotenv import load_dotenv

from config import EMBEDDING_MODEL, SUMMARY_MODEL

print("=" * 58)
print("LLM Archive - OpenAI-only environment check")
print("=" * 58)

print(f"\n[1] Python version: {sys.version.split()[0]}", end="")
if sys.version_info >= (3, 9):
    print(" [OK]")
else:
    print(" [FAIL] Python 3.9+ required")
    sys.exit(1)

print("\n[2] Checking dependencies...")
missing = []
packages = {
    "openai": "openai",
    "numpy": "numpy",
    "sklearn": "scikit-learn",
    "dotenv": "python-dotenv",
    "tqdm": "tqdm",
    "pydantic": "pydantic",
    "tiktoken": "tiktoken",
    "streamlit": "streamlit",
    "pandas": "pandas",
    "joblib": "joblib",
}
for mod, pkg in packages.items():
    try:
        __import__(mod)
        print(f"    {pkg} [OK]")
    except ImportError:
        print(f"    {pkg} [FAIL] missing")
        missing.append(pkg)

if missing:
    print(f"\nRun: pip install {' '.join(missing)}")
    sys.exit(1)

print("\n[3] Checking API key...")
load_dotenv()
openai_key = os.getenv("OPENAI_API_KEY", "")
if not openai_key:
    print("    OPENAI_API_KEY [FAIL] not set")
    print("    -> Create a .env file in the project directory: OPENAI_API_KEY=sk-xxxx")
    print("    -> Offline browsing/search/pack does not need API; first summary and vectors do.")
    sys.exit(1)
print(f"    OPENAI_API_KEY [OK] ({openai_key[:8]}...)")

print("\n[4] Testing OpenAI API connection...")
try:
    from openai import OpenAI

    client = OpenAI(api_key=openai_key)
    # Cheapest reliable connection test: one embedding request.
    resp = client.embeddings.create(model=EMBEDDING_MODEL, input="test")
    dim = len(resp.data[0].embedding)
    print(f"    Embedding API [OK] model={EMBEDDING_MODEL}, dim={dim}")
except Exception as e:
    print(f"    Embedding API [FAIL] {e}")
    sys.exit(1)

try:
    from openai import OpenAI

    client = OpenAI(api_key=openai_key)
    # Tiny text request. Prefer Responses API; fallback to chat completions.
    try:
        r = client.responses.create(model=SUMMARY_MODEL, input="Reply with exactly: ok", max_output_tokens=16)
        text = getattr(r, "output_text", "") or str(r)
    except Exception:
        r = client.chat.completions.create(
            model=SUMMARY_MODEL,
            messages=[{"role": "user", "content": "Reply with exactly: ok"}],
            max_tokens=16,
        )
        text = r.choices[0].message.content or ""
    print(f"    Text API [OK] model={SUMMARY_MODEL}, reply={text.strip()[:20]!r}")
except Exception as e:
    print(f"    Text API [FAIL] {e}")
    sys.exit(1)

print("\n" + "=" * 58)
print("[OK] Ready. CLI: python 1_parse.py conversations.json")
print("[OK] GUI: streamlit run 5_app.py")
print("=" * 58)
