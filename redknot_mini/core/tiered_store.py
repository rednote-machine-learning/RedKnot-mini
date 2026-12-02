"""Strict Hot/Cold TieredStore — NEVER synchronous full-workspace KV indexing.

Implements the three-temperature local context lifecycle (Pure Python + NumPy):
  - Cold: millisecond metadata scan (path, mtime, size, chunk offsets, sha256) with 0 GPU!
  - Hot:  dirty/edited files, tool outputs, and first-miss cold chunks run 100% online
          with zero blocking bank build latency and zero stale reads.
  - Warm: stable frequently-accessed chunks (hits >= promote_after_hits and stable >= stable_s)
          or explicitly pinned files are promoted asynchronously in the background into
          atomic content-addressed ``.rkbank`` files with dual Disk + RAM LRU caps.
"""
from __future__ import annotations

import hashlib
import json
import os
import queue
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .contracts import BankArtifact, BankFormatSpec, ContextSpan, InferenceBackend

SUPPORTED_EXTENSIONS = {
    ".md", ".markdown", ".txt", ".rst",
    ".py", ".ts", ".tsx", ".js", ".jsx", ".rs", ".go", ".java",
    ".c", ".cc", ".cpp", ".h", ".hpp", ".metal", ".cu",
    ".json", ".yaml", ".yml", ".toml", ".sh", ".sql", ".html", ".css",
}


def sha256_tokens(token_ids: Sequence[int]) -> str:
    arr = np.asarray(token_ids, dtype=np.int32)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def encode_no_bos(tokenizer: Any, text: str) -> List[int]:
    try:
        return [int(t) for t in tokenizer.encode(text, add_special_tokens=False)]
    except TypeError:
        return [int(t) for t in tokenizer.encode(text)]


def chunk_token_ids(
    token_ids: Sequence[int], *, chunk_tokens: int = 4096, overlap_tokens: int = 256
) -> List[Tuple[List[int], List[int], int]]:
    """Split tokens into ``(encode_tokens, kept_tokens, left_trim)`` chunks."""
    ids = [int(t) for t in token_ids]
    n = len(ids)
    if n == 0:
        return []
    if n <= chunk_tokens:
        return [(ids, ids, 0)]
    out: List[Tuple[List[int], List[int], int]] = []
    pos = 0
    while pos < n:
        end = min(n, pos + chunk_tokens)
        left_trim = min(overlap_tokens, pos) if pos > 0 else 0
        enc = ids[pos - left_trim : end]
        kept = ids[pos:end]
        out.append((enc, kept, left_trim))
        pos = end
    return out


def format_prompt_with_documents(
    tokenizer: Any,
    doc_entries: Sequence[Tuple[str, Sequence[int]]],
    question: str,
    *,
    system_prompt: str = "Answer the user's question accurately and concisely based on the provided documents.",
    enable_thinking: bool = False,
    temperatures: Optional[Dict[str, str]] = None,
    pinned_ids: Optional[set[str]] = None,
) -> Tuple[List[int], List[ContextSpan], np.ndarray]:
    """Assemble a prompt with exact token offsets, Hot/Warm tags, and pure-question indices."""
    ids: List[int] = []
    bos = getattr(tokenizer, "bos_token_id", None)
    if bos is not None:
        ids.append(int(bos))
    ids.extend(encode_no_bos(tokenizer, f"<|turn>system\n{system_prompt}<turn|>\n<|turn>user\n"))

    spans: List[ContextSpan] = []
    for doc_id, doc_toks in doc_entries:
        ids.extend(encode_no_bos(tokenizer, f"\n[Document: {doc_id}]\n"))
        start = len(ids)
        ids.extend(int(t) for t in doc_toks)
        end = len(ids)
        temp = temperatures.get(doc_id, "warm") if temperatures else "warm"
        pinned = (doc_id in pinned_ids) if pinned_ids else False
        spans.append(
            ContextSpan(
                doc_id=doc_id,
                start=start,
                end=end,
                temperature=temp,
                pinned_online=pinned,
            )
        )
        ids.extend(encode_no_bos(tokenizer, "\n"))

    q_header = encode_no_bos(tokenizer, "\nQuestion: ")
    ids.extend(q_header)
    q_start = len(ids)
    ids.extend(encode_no_bos(tokenizer, question.strip()))
    q_end = len(ids)
    ids.extend(encode_no_bos(tokenizer, "<turn|>\n<|turn>model\n"))
    if not enable_thinking:
        ids.extend(encode_no_bos(tokenizer, "<|thought|>\n<|thought|>"))

    q_positions = np.arange(q_start, max(q_start + 1, q_end), dtype=np.int32)
    return ids, spans, q_positions


@dataclass
class ColdChunkRecord:
    """Lightweight Cold-tier metadata record (zero KV tensors on disk or RAM)."""

    chunk_id: str
    source_path: str
    chunk_index: int
    token_ids: List[int]
    encode_token_ids: List[int]
    left_trim: int
    content_sha256: str
    file_mtime: float = 0.0
    file_size: int = 0
    access_count: int = 0
    last_access_ts: float = 0.0
    stable_since_ts: float = 0.0
    bank_key: str = ""
    bank_path: str = ""
    bank_bytes: int = 0
    pinned: bool = False

    @property
    def num_tokens(self) -> int:
        return len(self.token_ids)

    def to_manifest_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "source_path": self.source_path,
            "chunk_index": self.chunk_index,
            "token_ids": self.token_ids,
            "encode_token_ids": self.encode_token_ids,
            "left_trim": self.left_trim,
            "content_sha256": self.content_sha256,
            "file_mtime": self.file_mtime,
            "file_size": self.file_size,
            "access_count": self.access_count,
            "stable_since_ts": self.stable_since_ts,
            "bank_key": self.bank_key,
            "bank_path": self.bank_path,
            "bank_bytes": self.bank_bytes,
            "pinned": self.pinned,
        }

    @classmethod
    def from_manifest_dict(cls, d: Dict[str, Any]) -> "ColdChunkRecord":
        return cls(**d)


@dataclass
class ScanReport:
    """Result of a zero-GPU Cold directory scan (plus any explicitly pinned Warm preheats)."""

    files_scanned: int
    files_changed: int
    total_chunks: int
    total_tokens: int
    pinned_promoted: int
    scan_s: float
    gpu_calls: int = 0


class AsyncBankBuilder:
    """Low-priority background worker that promotes hot chunks into Warm ``.rkbank`` files."""

    def __init__(
        self,
        promote_fn: Callable[[str], Optional[BankArtifact]],
        *,
        idle_lock: Optional[threading.Lock] = None,
    ):
        self._promote_fn = promote_fn
        self._idle_lock = idle_lock
        self._q: "queue.Queue[Optional[str]]" = queue.Queue()
        self._queued: set[str] = set()
        self._mu = threading.Lock()
        self._completed = 0
        self._failed = 0
        self.last_error: Optional[str] = None
        self._thread = threading.Thread(
            target=self._loop, name="redknot-async-promoter", daemon=True
        )
        self._thread.start()

    def submit(self, chunk_id: str) -> bool:
        with self._mu:
            if chunk_id in self._queued:
                return False
            self._queued.add(chunk_id)
        self._q.put(chunk_id)
        return True

    def _loop(self) -> None:
        while True:
            cid = self._q.get()
            if cid is None:
                self._q.task_done()
                return
            try:
                if self._idle_lock is not None:
                    with self._idle_lock:
                        res = self._promote_fn(cid)
                else:
                    res = self._promote_fn(cid)
                with self._mu:
                    if res is not None:
                        self._completed += 1
            except Exception as exc:
                with self._mu:
                    self._failed += 1
                    self.last_error = repr(exc)
            finally:
                with self._mu:
                    self._queued.discard(cid)
                self._q.task_done()

    def wait_idle(self, timeout: Optional[float] = None) -> None:
        if timeout is None:
            self._q.join()
            return
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._q.unfinished_tasks == 0:
                return
            time.sleep(0.01)

    def stop(self) -> None:
        self._q.put(None)

    @property
    def stats(self) -> Dict[str, int]:
        with self._mu:
            return {
                "pending": len(self._queued),
                "completed": self._completed,
                "failed": self._failed,
            }


class TieredStore:
    """Three-tier Cold / Hot / Warm local store with dual Disk + RAM LRU eviction."""

    def __init__(
        self,
        backend: Optional[InferenceBackend],
        tokenizer: Any,
        *,
        bank_dir: Path | str = ".redknot_banks",
        chunk_tokens: int = 4096,
        overlap_tokens: int = 256,
        max_disk_gb: float = 4.0,
        max_ram_gb: float = 2.0,
        promote_after_hits: int = 2,
        min_promote_tokens: int = 512,
        stable_seconds_before_promote: float = 0.0,
        bank_format: Optional[BankFormatSpec] = None,
        enable_async_promoter: bool = True,
        gpu_lock: Optional[threading.Lock] = None,
    ):
        self.backend = backend
        self.tokenizer = tokenizer
        self.bank_dir = Path(bank_dir)
        self.bank_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.bank_dir / "tiered_manifest.json"

        self.chunk_tokens = int(chunk_tokens)
        self.overlap_tokens = int(overlap_tokens)
        self.max_disk_bytes = int(max_disk_gb * (1024**3))
        self.max_ram_bytes = int(max_ram_gb * (1024**3))
        self.promote_after_hits = int(promote_after_hits)
        self.min_promote_tokens = int(min_promote_tokens)
        self.stable_seconds_before_promote = float(stable_seconds_before_promote)
        self.bank_format = bank_format

        self.records: Dict[str, ColdChunkRecord] = {}
        self._ram_warm: "OrderedDict[str, Tuple[Any, int]]" = OrderedDict()
        self._ram_bytes = 0
        self._disk_lru: "OrderedDict[str, Tuple[Path, int]]" = OrderedDict()
        self._disk_bytes = 0
        self._lock = threading.Lock()
        self._gpu_lock = gpu_lock if gpu_lock is not None else threading.Lock()

        self._load_manifest()
        self.promoter: Optional[AsyncBankBuilder] = (
            AsyncBankBuilder(self.promote_chunk_sync, idle_lock=self._gpu_lock)
            if enable_async_promoter
            else None
        )

    def _bank_key_for(self, content_sha: str, left_trim: int) -> str:
        model_id = self.backend.spec.model_id if self.backend is not None else "unknown"
        fmt = self.bank_format or BankFormatSpec(schema="rkbank_v1")
        raw = f"{model_id}|{fmt.schema}|g{fmt.global_bits}|l{fmt.local_bits}|s{fmt.state_bits}|t{left_trim}|{content_sha}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def _load_manifest(self) -> None:
        if not self.manifest_path.is_file():
            return
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            for cid, raw in data.get("records", {}).items():
                rec = ColdChunkRecord.from_manifest_dict(raw)
                self.records[cid] = rec
                if rec.bank_path and Path(rec.bank_path).is_file():
                    sz = Path(rec.bank_path).stat().st_size
                    rec.bank_bytes = sz
                    self._disk_lru[rec.bank_key] = (Path(rec.bank_path), sz)
                    self._disk_bytes += sz
        except Exception:
            self.records = {}

    def _save_manifest(self) -> None:
        payload = {
            "schema": "redknot_tiered_manifest_v2",
            "records": {cid: r.to_manifest_dict() for cid, r in self.records.items()},
        }
        tmp = self.manifest_path.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.manifest_path)

    # ------------------------------------------------------------------
    # Step 1: Millisecond Zero-GPU Cold Scan (+ optional explicit pin)
    # ------------------------------------------------------------------
    def register_text_cold(
        self,
        name: str,
        text: str,
        *,
        mtime: float = 0.0,
        size: int = 0,
        pin: bool = False,
    ) -> Tuple[List[ColdChunkRecord], bool]:
        """Register text into Cold metadata (0 GPU calls!). Returns ``(chunks, changed)``."""
        now = time.time()
        all_ids = encode_no_bos(self.tokenizer, text)
        pieces = chunk_token_ids(
            all_ids, chunk_tokens=self.chunk_tokens, overlap_tokens=self.overlap_tokens
        )
        out: List[ColdChunkRecord] = []
        changed = False

        with self._lock:
            old_ids = [cid for cid, r in self.records.items() if r.source_path == name]
            new_cids: set[str] = set()
            for idx, (enc_ids, kept_ids, left_trim) in enumerate(pieces):
                cid = name if len(pieces) == 1 else f"{name}#c{idx}"
                new_cids.add(cid)
                sha = sha256_tokens(kept_ids)
                prev = self.records.get(cid)
                if prev is not None and prev.content_sha256 == sha:
                    prev.file_mtime = mtime
                    prev.file_size = size
                    if pin:
                        prev.pinned = True
                    out.append(prev)
                    continue

                changed = True
                # If modified, invalidate previous warm RAM handle immediately (0 stale reads!)
                if prev is not None and prev.bank_key in self._ram_warm:
                    _, bsz = self._ram_warm.pop(prev.bank_key)
                    self._ram_bytes = max(0, self._ram_bytes - bsz)

                bkey = self._bank_key_for(sha, left_trim)
                bpath = self.bank_dir / f"{bkey}.safetensors"
                has_disk = bpath.is_file()
                rec = ColdChunkRecord(
                    chunk_id=cid,
                    source_path=name,
                    chunk_index=idx,
                    token_ids=kept_ids,
                    encode_token_ids=enc_ids,
                    left_trim=left_trim,
                    content_sha256=sha,
                    file_mtime=mtime,
                    file_size=size,
                    access_count=0,
                    last_access_ts=0.0,
                    stable_since_ts=now,
                    bank_key=bkey,
                    bank_path=str(bpath) if has_disk else "",
                    bank_bytes=bpath.stat().st_size if has_disk else 0,
                    pinned=pin,
                )
                self.records[cid] = rec
                out.append(rec)

            # Drop removed trailing chunks if file shrank
            for old_cid in old_ids:
                if old_cid not in new_cids:
                    changed = True
                    old_rec = self.records.pop(old_cid, None)
                    if old_rec is not None and old_rec.bank_key in self._ram_warm:
                        _, bsz = self._ram_warm.pop(old_rec.bank_key)
                        self._ram_bytes = max(0, self._ram_bytes - bsz)

            self._save_manifest()
        return out, changed

    def scan_cold(
        self,
        paths: Iterable[Path | str],
        *,
        pin_paths: Iterable[Path | str] = (),
    ) -> ScanReport:
        """Scan local files/folders into Cold metadata in milliseconds (0 GPU unless pinned)."""
        t0 = time.perf_counter()
        pin_set = {str(Path(p).resolve()) for p in pin_paths}
        files: List[Path] = []
        for raw in paths:
            p = Path(raw).resolve()
            if p.is_file():
                files.append(p)
            elif p.is_dir():
                for sub in sorted(p.rglob("*")):
                    if sub.is_file() and sub.suffix.lower() in SUPPORTED_EXTENSIONS:
                        if any(part.startswith(".") or part in ("node_modules", "__pycache__") for part in sub.parts):
                            continue
                        files.append(sub)

        files_changed = 0
        to_pin_cids: List[str] = []
        for fpath in files:
            st = fpath.stat()
            skey = str(fpath)
            # Fast stat short-circuit when unmodified
            existing = [r for r in self.records.values() if r.source_path == skey]
            is_pin = skey in pin_set or any(skey.startswith(pp + os.sep) for pp in pin_set)
            if existing and all(
                abs(r.file_mtime - st.st_mtime) < 1e-6 and r.file_size == st.st_size
                for r in existing
            ):
                if is_pin:
                    for r in existing:
                        r.pinned = True
                        if not self._has_valid_warm_bank(r):
                            to_pin_cids.append(r.chunk_id)
                continue
            try:
                text = fpath.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            if not text.strip():
                continue
            recs, chg = self.register_text_cold(
                skey, text, mtime=st.st_mtime, size=st.st_size, pin=is_pin
            )
            if chg:
                files_changed += 1
            if is_pin:
                for r in recs:
                    if not self._has_valid_warm_bank(r):
                        to_pin_cids.append(r.chunk_id)

        pinned_promoted = 0
        for cid in to_pin_cids:
            if self.promote_chunk_sync(cid) is not None:
                pinned_promoted += 1

        total_toks = sum(r.num_tokens for r in self.records.values())
        return ScanReport(
            files_scanned=len(files),
            files_changed=files_changed,
            total_chunks=len(self.records),
            total_tokens=total_toks,
            pinned_promoted=pinned_promoted,
            scan_s=round(time.perf_counter() - t0, 4),
            gpu_calls=pinned_promoted,
        )

    # ------------------------------------------------------------------
    # Step 2: Millisecond Dirty Check + Hot/Warm Resolution
    # ------------------------------------------------------------------
    def _has_valid_warm_bank(self, rec: ColdChunkRecord) -> bool:
        return bool(rec.bank_path) and Path(rec.bank_path).is_file()

    def mark_dirty(self, source_path: Path | str) -> int:
        """Instantly invalidate any Warm banks for ``source_path`` (< 0.1 ms, 0 stale reads!)."""
        skey = str(Path(source_path).resolve()) if Path(source_path).exists() else str(source_path)
        invalidated = 0
        with self._lock:
            for rec in self.records.values():
                if rec.source_path in (skey, str(source_path)):
                    if rec.bank_key in self._ram_warm:
                        _, bsz = self._ram_warm.pop(rec.bank_key)
                        self._ram_bytes = max(0, self._ram_bytes - bsz)
                    rec.bank_path = ""
                    rec.bank_bytes = 0
                    rec.stable_since_ts = time.time()
                    invalidated += 1
        return invalidated

    def refresh_if_file_modified(self, source_path: Path | str) -> bool:
        """Millisecond ``stat(mtime, size)`` dirty check; re-tokenizes changed files as Hot."""
        p = Path(source_path)
        if not p.is_file():
            return False
        skey = str(p.resolve())
        st = p.stat()
        existing = [r for r in self.records.values() if r.source_path == skey]
        if existing and all(
            abs(r.file_mtime - st.st_mtime) < 1e-6 and r.file_size == st.st_size
            for r in existing
        ):
            return False
        text = p.read_text(encoding="utf-8", errors="ignore")
        _, changed = self.register_text_cold(skey, text, mtime=st.st_mtime, size=st.st_size)
        return changed

    def resolve_chunks(
        self, chunk_ids: Optional[Sequence[str]] = None, *, check_disk_mtime: bool = True
    ) -> Tuple[List[ColdChunkRecord], Dict[str, Any], Dict[str, str], float]:
        """Resolve chunks into Warm banked handles + Hot unbanked flags (0 blocking build!).

        Returns ``(records, bank_map, temperatures, mmap_load_s)``.
        """
        t0 = time.perf_counter()
        target_ids = list(self.records.keys()) if chunk_ids is None else list(chunk_ids)

        # Millisecond dirty check against real files on disk
        if check_disk_mtime:
            checked_paths: set[str] = set()
            for cid in list(target_ids):
                rec = self.records.get(cid)
                if rec and rec.source_path not in checked_paths and Path(rec.source_path).is_file():
                    checked_paths.add(rec.source_path)
                    self.refresh_if_file_modified(rec.source_path)

        resolved: List[ColdChunkRecord] = []
        bank_map: Dict[str, Any] = {}
        temperatures: Dict[str, str] = {}
        now = time.time()

        for cid in target_ids:
            rec = self.records.get(cid)
            if rec is None:
                continue
            rec.access_count += 1
            rec.last_access_ts = now
            resolved.append(rec)

            if self._has_valid_warm_bank(rec) and self.backend is not None:
                handle = self._get_or_load_warm(rec)
                if handle is not None:
                    bank_map[cid] = handle
                    temperatures[cid] = "warm"
                    continue

            # Cold miss or freshly dirty file -> Hot online (0 blocking build wait!)
            temperatures[cid] = "hot"

        return resolved, bank_map, temperatures, time.perf_counter() - t0

    def maybe_schedule_promotions(self, records: Sequence[ColdChunkRecord]) -> List[str]:
        """Enqueue stable hot chunks that crossed the access threshold for async promotion."""
        if self.promoter is None or self.backend is None:
            return []
        now = time.time()
        scheduled: List[str] = []
        for rec in records:
            if self._has_valid_warm_bank(rec):
                continue
            if rec.num_tokens < self.min_promote_tokens and not rec.pinned:
                continue
            age = now - rec.stable_since_ts
            if rec.pinned or (
                rec.access_count >= self.promote_after_hits
                and age >= self.stable_seconds_before_promote
            ):
                if self.promoter.submit(rec.chunk_id):
                    scheduled.append(rec.chunk_id)
        return scheduled

    # ------------------------------------------------------------------
    # Warm Promotion + Dual-Budget (Disk + RAM) LRU Eviction
    # ------------------------------------------------------------------
    def promote_chunk_sync(self, chunk_id: str) -> Optional[BankArtifact]:
        """Encode one chunk into a Warm ``.rkbank`` file and enforce Disk LRU cap."""
        if self.backend is None:
            return None
        with self._lock:
            rec = self.records.get(chunk_id)
            if rec is None:
                return None
            if self._has_valid_warm_bank(rec):
                return BankArtifact(
                    bank_key=rec.bank_key,
                    path=Path(rec.bank_path),
                    num_tokens=rec.num_tokens,
                    disk_bytes=rec.bank_bytes,
                    capture_s=0.0,
                    schema=(self.bank_format.schema if self.bank_format else "rkbank_v1"),
                )
            enc_ids = list(rec.encode_token_ids)
            left_trim = rec.left_trim
            bkey = rec.bank_key
            out_path = self.bank_dir / f"{bkey}.safetensors"

        artifact = self.backend.encode_chunk_bank(
            enc_ids,
            out_path,
            bank_key=bkey,
            fmt=self.bank_format,
            left_trim=left_trim,
        )
        with self._lock:
            cur = self.records.get(chunk_id)
            if cur is not None and cur.bank_key == bkey:
                cur.bank_path = str(artifact.path)
                cur.bank_bytes = artifact.disk_bytes
                self._touch_disk_lru(bkey, artifact.path, artifact.disk_bytes)
                self._evict_disk_lru_locked()
                self._save_manifest()
        return artifact

    def _get_or_load_warm(self, rec: ColdChunkRecord) -> Any:
        assert self.backend is not None
        with self._lock:
            if rec.bank_key in self._ram_warm:
                self._ram_warm.move_to_end(rec.bank_key)
                return self._ram_warm[rec.bank_key][0]
        p = Path(rec.bank_path)
        if not p.is_file():
            return None
        handle = self.backend.load_bank(p)
        sz = p.stat().st_size
        with self._lock:
            self._ram_warm[rec.bank_key] = (handle, sz)
            self._ram_warm.move_to_end(rec.bank_key)
            self._ram_bytes += sz
            self._touch_disk_lru(rec.bank_key, p, sz)
            self._evict_ram_lru_locked()
        return handle

    def _touch_disk_lru(self, bank_key: str, path: Path, size_bytes: int) -> None:
        if bank_key in self._disk_lru:
            _, old_sz = self._disk_lru.pop(bank_key)
            self._disk_bytes = max(0, self._disk_bytes - old_sz)
        self._disk_lru[bank_key] = (path, size_bytes)
        self._disk_bytes += size_bytes

    def _evict_ram_lru_locked(self) -> None:
        while self._ram_bytes > self.max_ram_bytes and len(self._ram_warm) > 1:
            _, (_, sz) = self._ram_warm.popitem(last=False)
            self._ram_bytes = max(0, self._ram_bytes - sz)

    def _evict_disk_lru_locked(self) -> None:
        while self._disk_bytes > self.max_disk_bytes and len(self._disk_lru) > 1:
            ev_key, (ev_path, ev_sz) = self._disk_lru.popitem(last=False)
            self._disk_bytes = max(0, self._disk_bytes - ev_sz)
            if ev_key in self._ram_warm:
                _, rsz = self._ram_warm.pop(ev_key)
                self._ram_bytes = max(0, self._ram_bytes - rsz)
            try:
                if ev_path.is_file():
                    ev_path.unlink()
            except OSError:
                pass
            for rec in self.records.values():
                if rec.bank_key == ev_key:
                    rec.bank_path = ""
                    rec.bank_bytes = 0

    def stats(self) -> Dict[str, Any]:
        warm_n = sum(1 for r in self.records.values() if self._has_valid_warm_bank(r))
        return {
            "total_chunks": len(self.records),
            "warm_chunks": warm_n,
            "cold_chunks": len(self.records) - warm_n,
            "disk_mb": round(self._disk_bytes / (1024**2), 3),
            "ram_mb": round(self._ram_bytes / (1024**2), 3),
            "max_disk_gb": round(self.max_disk_bytes / (1024**3), 2),
            "max_ram_gb": round(self.max_ram_bytes / (1024**3), 2),
            "async_promoter": self.promoter.stats if self.promoter is not None else None,
        }
