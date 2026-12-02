"""Zero-dependency OpenAI-compatible local HTTP server for RedKnot-mini (MLX).

Endpoints:
- ``GET  /health``
- ``GET  /v1/models``
- ``GET  /v1/redknot/stats``
- ``POST /v1/redknot/index``  — incrementally index local files/directories or raw texts
- ``POST /v1/chat/completions`` — OpenAI-compatible chat completions with optional
  ``redknot`` extension for non-prefix multi-document KV reuse and SSE streaming.
"""
from __future__ import annotations

from concurrent.futures import Future
import json
import queue
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar

import mlx.core as mx

from .backends.mlx.gemma4_exec import RedKnotEngine, get_memory_snapshot
from .core.selector import SelectionConfig
from .store import LocalKnowledgeStore, encode_no_bos, format_prompt_with_documents

T = TypeVar("T")


class _MetalWorker:
    """Single persistent Metal worker thread to avoid per-thread MLX stream errors."""

    def __init__(self) -> None:
        self._q: "queue.Queue[Tuple[Callable[[], Any], Future]]" = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="redknot-metal-worker", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        stream = mx.new_stream(mx.default_device())
        mx.set_default_stream(stream)
        while True:
            fn, fut = self._q.get()
            try:
                with mx.stream(stream):
                    res = fn()
                fut.set_result(res)
            except BaseException as exc:
                fut.set_exception(exc)

    def submit(self, fn: Callable[[], T]) -> T:
        fut: Future = Future()
        self._q.put((fn, fut))
        return fut.result()


class RedKnotServerState:
    """Thread-safe shared state wrapping one Metal-resident RedKnotEngine."""

    def __init__(
        self,
        engine: RedKnotEngine,
        knowledge_store: LocalKnowledgeStore,
    ):
        mx.eval(engine.outer_model.parameters())
        self.engine = engine
        self.store = knowledge_store
        self.worker = _MetalWorker()
        self.started_at = time.time()


def _extract_user_question(messages: List[Dict[str, Any]]) -> Tuple[str, str]:
    sys_parts: List[str] = []
    user_parts: List[str] = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, list):
            content = "\n".join(
                str(p.get("text", "")) for p in content if isinstance(p, dict)
            )
        if role == "system":
            sys_parts.append(str(content))
        elif role == "user":
            user_parts.append(str(content))
        elif role == "assistant":
            user_parts.append(f"Assistant: {content}")
    system_prompt = (
        "\n".join(sys_parts)
        if sys_parts
        else "Answer the user's question accurately and concisely based on the provided documents."
    )
    question = "\n".join(user_parts)
    return system_prompt, question


def make_handler(state: RedKnotServerState):
    class RedKnotHTTPHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "model": state.engine.model_id})
                return
            if self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": state.engine.model_id,
                                "object": "model",
                                "created": int(state.started_at),
                                "owned_by": "redknot-mini",
                            }
                        ],
                    },
                )
                return
            if self.path == "/v1/redknot/stats":
                self._send_json(
                    200,
                    {
                        "model_id": state.engine.model_id,
                        "topology": state.engine.topology.to_dict(),
                        "memory": get_memory_snapshot(),
                        "indexed_chunks": len(state.store.chunks),
                        "bank_disk_mb": round(state.store.bank_store.disk_usage_bytes() / 1e6, 2),
                        "router": state.engine.router.stats.to_dict(),
                    },
                )
                return
            self._send_json(404, {"error": f"Unknown endpoint {self.path}"})

        def do_POST(self) -> None:
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON body: {exc}"})
                return

            if self.path == "/v1/redknot/index":
                self._handle_index(body)
                return
            if self.path == "/v1/chat/completions":
                self._handle_chat_completions(body)
                return
            self._send_json(404, {"error": f"Unknown endpoint {self.path}"})

        def _handle_index(self, body: Dict[str, Any]) -> None:
            if "paths" in body:
                res = state.worker.submit(lambda: state.store.index_paths(body["paths"]))
                self._send_json(200, res)
                return
            if "documents" in body:
                docs = body["documents"]

                def _do_docs() -> Dict[str, Any]:
                    out = []
                    for i, doc in enumerate(docs):
                        name = str(doc.get("id", f"doc_{i}"))
                        text = str(doc.get("text", ""))
                        _, st = state.store.index_text(name, text)
                        out.append(st)
                    return {"indexed": out, "total_chunks": len(state.store.chunks)}

                self._send_json(200, state.worker.submit(_do_docs))
                return
            self._send_json(400, {"error": "Provide either 'paths' or 'documents'."})

        def _handle_chat_completions(self, body: Dict[str, Any]) -> None:
            messages = body.get("messages", [])
            max_tokens = int(body.get("max_tokens", 256))
            temperature = float(body.get("temperature", 0.0))
            stream = bool(body.get("stream", False))
            rk = body.get("redknot") or {}
            method = str(rk.get("method", "progressive12"))
            use_router = bool(rk.get("use_router", True))
            anti_rumination = bool(rk.get("anti_rumination", True))
            enable_thinking = bool(rk.get("enable_thinking", False))

            sys_prompt, question = _extract_user_question(messages)
            req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()

            def _run_completion() -> Tuple[Any, int, float]:
                selected_chunks = []
                if "documents" in rk and rk["documents"]:
                    for i, doc in enumerate(rk["documents"]):
                        name = str(doc.get("id", f"inline_{i}"))
                        text = str(doc.get("text", doc)) if isinstance(doc, dict) else str(doc)
                        chunks, _ = state.store.index_text(name, text)
                        selected_chunks.extend(chunks)
                elif "chunk_ids" in rk and rk["chunk_ids"]:
                    for cid in rk["chunk_ids"]:
                        if cid in state.store.chunks:
                            selected_chunks.append(state.store.chunks[cid])
                elif rk.get("use_indexed", False):
                    selected_chunks = list(state.store.chunks.values())

                bank_load_s = 0.0
                if selected_chunks:
                    bank_map, bank_load_s = state.store.load_banks_for_chunks(selected_chunks)
                    doc_entries = [(c.chunk_id, c.token_ids) for c in selected_chunks]
                    prompt_ids, spans, q_pos = format_prompt_with_documents(
                        state.engine.tokenizer,
                        doc_entries,
                        question,
                        system_prompt=sys_prompt,
                        enable_thinking=enable_thinking,
                    )
                else:
                    bank_map = {}
                    spans = []
                    q_pos = None
                    prompt_ids = encode_no_bos(
                        state.engine.tokenizer, f"{sys_prompt}\n\n{question}\n"
                    )

                sel_cfg = SelectionConfig(method=method)

                def emit(tok_id: int) -> None:
                    piece = state.engine.tokenizer.decode([tok_id], skip_special_tokens=True)
                    if not piece:
                        return
                    chunk_obj = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": state.engine.model_id,
                        "choices": [
                            {"index": 0, "delta": {"content": piece}, "finish_reason": None}
                        ],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk_obj, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                res = state.engine.generate(
                    prompt_ids,
                    documents=spans,
                    bank_map=bank_map,
                    selection_cfg=sel_cfg,
                    question_positions=q_pos,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    anti_rumination=anti_rumination,
                    use_router=use_router,
                    keep_prefix_cache=use_router,
                    on_token=emit if stream else None,
                )
                return res, len(prompt_ids), bank_load_s

            res, n_prompt, bank_load_s = state.worker.submit(_run_completion)

            if stream:
                done_obj = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": state.engine.model_id,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": res.stop_reason}],
                }
                self.wfile.write(f"data: {json.dumps(done_obj)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            payload = {
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": state.engine.model_id,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": res.text},
                        "finish_reason": res.stop_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": n_prompt,
                    "completion_tokens": len(res.token_ids),
                    "total_tokens": n_prompt + len(res.token_ids),
                    "redknot": {
                        "route": res.route_decision.route if res.route_decision else res.prefill_stats.method,
                        "ttft_s": round(res.ttft_s, 4),
                        "bank_load_s": round(bank_load_s, 4),
                        "decode_tok_s": round(res.decode_tok_s, 2),
                        "peak_metal_gb": res.prefill_stats.peak_metal_gb,
                        "swap_used_mb": res.prefill_stats.swap_used_mb,
                        "final_body_rows": res.prefill_stats.final_body_rows,
                        "rumination_triggered": res.rumination_event is not None,
                    },
                },
            }
            self._send_json(200, payload)

    return RedKnotHTTPHandler


def run_server(
    engine: RedKnotEngine,
    *,
    bank_dir: Path | str = ".redknot_banks",
    host: str = "127.0.0.1",
    port: int = 8080,
    swa_bits: int = 4,
    global_bits: int = 16,
) -> ThreadingHTTPServer:
    store = LocalKnowledgeStore(
        engine, bank_dir=bank_dir, swa_bits=swa_bits, global_bits=global_bits
    )
    state = RedKnotServerState(engine, store)
    server = ThreadingHTTPServer((host, port), make_handler(state))
    return server
