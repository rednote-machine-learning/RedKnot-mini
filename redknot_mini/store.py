"""Incremental local file & codebase indexer backed by content-addressed KV banks."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .backends.mlx.bank_io import BankStore, DocumentBank
from .backends.mlx.gemma4_exec import RedKnotEngine
from .core.selector import DocumentSpan


DEFAULT_EXTENSIONS = {
    ".md", ".markdown", ".txt", ".rst", ".py", ".js", ".ts", ".tsx", ".jsx",
    ".rs", ".go", ".c", ".cc", ".cpp", ".h", ".hpp", ".java", ".kt", ".swift",
    ".json", ".yaml", ".yml", ".toml", ".sh", ".sql", ".tex", ".csv",
}

SKIP_DIRS = {
    ".git", ".hg", ".svn", ".venv", "venv", "node_modules", "__pycache__",
    ".pytest_cache", ".mypy_cache", "dist", "build", ".redknot_banks", ".redknot_cache",
}


@dataclass
class IndexedChunk:
    chunk_id: str
    source_path: str
    chunk_index: int
    bank_key: str
    token_ids: List[int]
    left_trim: int
    disk_bytes: int
    file_sha256: str


def iter_local_files(
    paths: Sequence[Path | str],
    *,
    extensions: Optional[set[str]] = None,
    max_file_bytes: int = 2_000_000,
) -> List[Path]:
    exts = DEFAULT_EXTENSIONS if extensions is None else extensions
    found: List[Path] = []
    for raw in paths:
        p = Path(raw).expanduser().resolve()
        if p.is_file():
            if p.stat().st_size <= max_file_bytes:
                found.append(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if any(part in SKIP_DIRS for part in child.parts):
                    continue
                if child.is_file() and child.suffix.lower() in exts:
                    if child.stat().st_size <= max_file_bytes:
                        found.append(child)
    return found


def encode_no_bos(tokenizer: Any, text: str) -> List[int]:
    """Encode a raw text fragment without prepending BOS/special tokens."""
    if hasattr(tokenizer, "encode"):
        try:
            ids = tokenizer.encode(text, add_special_tokens=False)
        except TypeError:
            ids = tokenizer.encode(text)
        return [int(x) for x in ids]
    raise TypeError(f"Unsupported tokenizer {type(tokenizer).__name__}")


def format_prompt_with_documents(
    tokenizer: Any,
    doc_token_chunks: Sequence[Tuple[str, Sequence[int]]],
    question: str,
    *,
    system_prompt: str = "Answer the user's question accurately and concisely based strictly on the provided documents.",
    enable_thinking: bool = False,
) -> Tuple[List[int], List[DocumentSpan], List[int]]:
    """Assemble exact ``(prompt_ids, document_spans, question_positions)`` with zero BPE drift.

    Each document chunk's exact token IDs are spliced verbatim between short
    delimiters so offline KV banks align 1-to-1 with online token positions.
    """
    prefix_text = f"<bos><start_of_turn>user\n{system_prompt}\n\n"
    if hasattr(tokenizer, "bos_token") and tokenizer.bos_token:
        bos = tokenizer.bos_token
        # Use Gemma turn format cleanly if present in vocab
        vocab = getattr(tokenizer, "vocab", None) or {}
        if "<|turn>" in vocab:
            # Gemma 4 native turn markers
            prefix_ids = encode_no_bos(tokenizer, f"{bos}<|turn>user\n{system_prompt}\n\n")
            q_open = f"\n\nQuestion: {question}\n<turn|>\n<|turn>model\n"
            if enable_thinking:
                q_open += "<|thought|>\n"
            else:
                q_open += "<|thought|><|thought|>" if False else ""
            suffix_ids = encode_no_bos(tokenizer, q_open)
        else:
            prefix_ids = encode_no_bos(tokenizer, prefix_text)
            suffix_ids = encode_no_bos(
                tokenizer, f"\n\nQuestion: {question}<end_of_turn>\n<start_of_turn>model\n"
            )
    else:
        prefix_ids = encode_no_bos(tokenizer, f"{system_prompt}\n\n")
        suffix_ids = encode_no_bos(tokenizer, f"\n\nQuestion: {question}\nAnswer:")

    sep_ids = encode_no_bos(tokenizer, "\n\n")
    ids: List[int] = list(prefix_ids)
    spans: List[DocumentSpan] = []

    for idx, (doc_id, tok_seq) in enumerate(doc_token_chunks):
        if idx > 0 and sep_ids:
            ids.extend(sep_ids)
        start = len(ids)
        ids.extend(int(t) for t in tok_seq)
        end = len(ids)
        spans.append(DocumentSpan(doc_id=doc_id, start=start, end=end))

    q_start = len(ids)
    # Locate just the question tokens inside suffix_ids (excluding assistant turn marker if possible)
    q_only = encode_no_bos(tokenizer, f"\n\nQuestion: {question}")
    ids.extend(suffix_ids)
    q_end = min(len(ids), q_start + max(1, len(q_only)))
    q_positions = list(range(q_start, q_end))
    return ids, spans, q_positions


class LocalKnowledgeStore:
    """Manages incremental indexing of local folders/files into RedKnot KV banks."""

    def __init__(
        self,
        engine: RedKnotEngine,
        bank_dir: Path | str = ".redknot_banks",
        *,
        swa_bits: int = 4,
        global_bits: int = 16,
        group_size: int = 64,
        chunk_tokens: int = 4096,
        left_overlap: int = 0,
    ):
        self.engine = engine
        self.chunk_tokens = int(chunk_tokens)
        self.left_overlap = int(left_overlap)
        self.bank_store = BankStore(
            bank_dir,
            model_id=engine.model_id,
            topology=engine.topology,
            swa_bits=swa_bits,
            global_bits=global_bits,
            group_size=group_size,
        )
        self.manifest_path = self.bank_store.root / "index_manifest.json"
        self.chunks: Dict[str, IndexedChunk] = {}
        self._load_manifest()

    def _load_manifest(self) -> None:
        if not self.manifest_path.is_file():
            return
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            for item in data.get("chunks", []):
                c = IndexedChunk(**item)
                if self.bank_store.has(c.bank_key):
                    self.chunks[c.chunk_id] = c
        except Exception:
            self.chunks.clear()

    def _save_manifest(self) -> None:
        payload = {
            "model_id": self.engine.model_id,
            "updated_at": time.time(),
            "chunks": [asdict(c) for c in self.chunks.values()],
        }
        tmp = self.manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.manifest_path)

    def index_text(
        self,
        source_name: str,
        text: str,
        *,
        keep_in_memory: bool = False,
    ) -> Tuple[List[IndexedChunk], Dict[str, Any]]:
        """Chunk and incrementally index a single text document (reuses cached banks on hit)."""
        raw_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        header = f"[Document: {source_name}]\n"
        full_tokens = encode_no_bos(self.engine.tokenizer, header + text)
        if not full_tokens:
            return [], {"rebuilt": 0, "cached": 0, "tokens": 0, "capture_s": 0.0, "disk_bytes": 0}

        built_chunks: List[IndexedChunk] = []
        rebuilt = 0
        cached = 0
        capture_s = 0.0
        disk_bytes = 0

        n = len(full_tokens)
        step = max(256, self.chunk_tokens)
        chunk_idx = 0
        for start in range(0, n, step):
            end = min(n, start + step)
            # Merge tiny trailing tail (< 256 tokens) into previous chunk if possible
            if end - start < 256 and built_chunks:
                prev = built_chunks.pop()
                merged_start = max(0, start - step)
                start = merged_start
                chunk_idx -= 1

            overlap = min(self.left_overlap, start) if chunk_idx > 0 else 0
            capture_ids = full_tokens[start - overlap : end]
            kept_ids = full_tokens[start:end]

            bank, info = self.bank_store.get_or_build(
                self.engine.outer_model,
                capture_ids,
                left_trim=overlap,
                chunk_size=self.engine.chunk_size,
                keep_in_memory=keep_in_memory,
            )
            if info["hit"]:
                cached += 1
            else:
                rebuilt += 1
                capture_s += float(info["capture_s"])
            disk_bytes += int(info["disk_bytes"])

            cid = f"{source_name}#chunk{chunk_idx}"
            ic = IndexedChunk(
                chunk_id=cid,
                source_path=source_name,
                chunk_index=chunk_idx,
                bank_key=str(info["bank_key"]),
                token_ids=kept_ids,
                left_trim=overlap,
                disk_bytes=int(info["disk_bytes"]),
                file_sha256=raw_sha,
            )
            self.chunks[cid] = ic
            built_chunks.append(ic)
            chunk_idx += 1

        self._save_manifest()
        return built_chunks, {
            "source": source_name,
            "chunks": len(built_chunks),
            "tokens": n,
            "rebuilt": rebuilt,
            "cached": cached,
            "capture_s": round(capture_s, 4),
            "disk_bytes": disk_bytes,
        }

    def index_paths(
        self,
        paths: Sequence[Path | str],
        *,
        keep_in_memory: bool = False,
    ) -> Dict[str, Any]:
        """Recursively index local files and folders, rebuilding ONLY modified files."""
        t0 = time.perf_counter()
        files = iter_local_files(paths)
        per_file: List[Dict[str, Any]] = []
        total_rebuilt = 0
        total_cached = 0
        total_tokens = 0
        total_disk = 0

        for fp in files:
            text = fp.read_text(encoding="utf-8", errors="ignore")
            _, st = self.index_text(str(fp), text, keep_in_memory=keep_in_memory)
            per_file.append(st)
            total_rebuilt += st["rebuilt"]
            total_cached += st["cached"]
            total_tokens += st["tokens"]
            total_disk += st["disk_bytes"]

        return {
            "files_indexed": len(files),
            "total_chunks": sum(x["chunks"] for x in per_file),
            "total_tokens": total_tokens,
            "rebuilt_chunks": total_rebuilt,
            "cached_chunks": total_cached,
            "disk_bytes": total_disk,
            "kb_per_token": round((total_disk / max(1, total_tokens)) / 1024.0, 3),
            "wall_s": round(time.perf_counter() - t0, 4),
            "files": per_file,
        }

    def load_banks_for_chunks(
        self, chunks: Sequence[IndexedChunk], *, keep_in_memory: bool = False
    ) -> Tuple[Dict[str, DocumentBank], float]:
        """Zero-copy mmap load all banks required for ``chunks``."""
        t0 = time.perf_counter()
        bank_map: Dict[str, DocumentBank] = {}
        for c in chunks:
            bank, _, _ = self.bank_store.get(c.bank_key, keep_in_memory=keep_in_memory)
            bank_map[c.chunk_id] = bank
        return bank_map, time.perf_counter() - t0
