"""Tests for incremental local indexer and OpenAI-compatible HTTP server."""
from __future__ import annotations

import json
import tempfile
import threading
import urllib.request
from pathlib import Path

from redknot_mini.backends.mlx.gemma4_exec import RedKnotEngine
from redknot_mini.server import run_server
from redknot_mini.store import LocalKnowledgeStore


def test_incremental_local_indexer_only_rebuilds_modified_file(tiny_e4b_model):
    model, tok = tiny_e4b_model
    engine = RedKnotEngine(model, tok, model_id="tiny-e4b", chunk_size=32)

    with tempfile.TemporaryDirectory() as td:
        docs_dir = Path(td) / "docs"
        docs_dir.mkdir()
        bank_dir = Path(td) / "banks"

        f1 = docs_dir / "note1.md"
        f2 = docs_dir / "note2.md"
        f1.write_text("alpha beta gamma " * 25, encoding="utf-8")
        f2.write_text("delta epsilon zeta " * 25, encoding="utf-8")

        store = LocalKnowledgeStore(engine, bank_dir=bank_dir, chunk_tokens=128)
        r1 = store.index_paths([docs_dir])
        assert r1["files_indexed"] == 2
        assert r1["rebuilt_chunks"] == 2 and r1["cached_chunks"] == 0

        # Re-index unchanged -> 100% cache hit!
        r2 = store.index_paths([docs_dir])
        assert r2["rebuilt_chunks"] == 0 and r2["cached_chunks"] == 2

        # Modify ONLY f1 -> ONLY f1 rebuilt, f2 remains cached!
        f1.write_text("alpha beta modified content " * 25, encoding="utf-8")
        r3 = store.index_paths([docs_dir])
        assert r3["rebuilt_chunks"] == 1 and r3["cached_chunks"] == 1


def test_openai_compatible_server_endpoints(tiny_e4b_model):
    model, tok = tiny_e4b_model
    engine = RedKnotEngine(model, tok, model_id="tiny-e4b", chunk_size=32)

    with tempfile.TemporaryDirectory() as td:
        srv = run_server(engine, bank_dir=Path(td) / "banks", host="127.0.0.1", port=0)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            # 1. /health and /v1/models
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as resp:
                assert json.loads(resp.read())["status"] == "ok"
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models") as resp:
                models = json.loads(resp.read())
                assert models["data"][0]["id"] == "tiny-e4b"

            # 2. /v1/redknot/index
            req_idx = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/redknot/index",
                data=json.dumps({
                    "documents": [
                        {"id": "docA", "text": "mars orbital survey report " * 20},
                        {"id": "docB", "text": "lunar crater catalog data " * 20},
                    ]
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_idx) as resp:
                idx_out = json.loads(resp.read())
                assert idx_out["total_chunks"] == 2

            # 3. /v1/chat/completions with indexed documents
            req_chat = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({
                    "model": "tiny-e4b",
                    "messages": [{"role": "user", "content": "Summarize mars orbital survey."}],
                    "max_tokens": 6,
                    "temperature": 0.0,
                    "redknot": {"use_indexed": True, "method": "progressive12", "use_router": False},
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_chat) as resp:
                chat_out = json.loads(resp.read())
                assert chat_out["object"] == "chat.completion"
                assert "redknot" in chat_out["usage"]
                assert chat_out["usage"]["completion_tokens"] > 0

            # 4. /v1/redknot/stats
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/redknot/stats") as resp:
                stats = json.loads(resp.read())
                assert stats["indexed_chunks"] == 2
                assert stats["topology"]["num_kv_shared_layers"] == 4
        finally:
            srv.shutdown()
            srv.server_close()
