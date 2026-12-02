"""Unified consumer facade: RedKnotRuntime (1. Cold/Hot Indexing + 2. Zero-Config Adaptive Ask).

Sits cleanly on top of ``core/`` (TieredStore + AdaptivePlanner) and any
``InferenceBackend`` (MLXBackend today; LlamaCppBackend / ExLlamaV3Backend next).
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .core.contracts import (
    DecodeConfig,
    HardwareProfile,
    InferenceBackend,
    check_cancelled,
)
from .core.planner import AdaptivePlan, AdaptivePlanner
from .core.tiered_store import (
    ScanReport,
    TieredStore,
    encode_no_bos,
    format_prompt_with_documents,
)


class RedKnotRuntime:
    """Two-step local engine: strict Hot/Cold indexing + four-axis adaptive inference."""

    def __init__(
        self,
        backend: InferenceBackend,
        *,
        bank_dir: Path | str = ".redknot_banks",
        max_disk_gb: float = 4.0,
        max_ram_gb: float = 2.0,
        promote_after_hits: int = 2,
        min_promote_tokens: int = 512,
        min_sparse_tokens: int = 4096,
        prefer_contiguous_blocks: bool = True,
        enable_async_promoter: bool = True,
        hardware: Optional[HardwareProfile] = None,
    ):
        self.backend = backend
        self.hardware = (
            hardware
            if hardware is not None
            else HardwareProfile.detect(prefer_contiguous_blocks=prefer_contiguous_blocks)
        )
        self.planner = AdaptivePlanner(
            hardware=self.hardware,
            min_sparse_tokens=min_sparse_tokens,
            prefer_contiguous_blocks=prefer_contiguous_blocks,
        )
        self._gpu_lock = threading.Lock()
        self.store = TieredStore(
            backend,
            backend.tokenizer,
            bank_dir=bank_dir,
            max_disk_gb=max_disk_gb,
            max_ram_gb=max_ram_gb,
            promote_after_hits=promote_after_hits,
            min_promote_tokens=min_promote_tokens,
            bank_format=getattr(backend, "default_format", None),
            enable_async_promoter=enable_async_promoter,
            gpu_lock=self._gpu_lock,
        )
        self.last_plan: Optional[AdaptivePlan] = None

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        *,
        backend_name: str = "auto",
        bank_dir: Path | str = ".redknot_banks",
        **kwargs: Any,
    ) -> "RedKnotRuntime":
        hw = HardwareProfile.detect()
        if backend_name in ("auto", "mlx"):
            from .backends.mlx.backend import MLXBackend

            be: InferenceBackend = MLXBackend.from_pretrained(
                model_path,
                chunk_size=hw.recommended_chunk_size,
                cache_limit_gb=hw.cache_limit_gb,
            )
        elif backend_name == "llamacpp":
            from .backends.llamacpp.backend import LlamaCppBackend

            be = LlamaCppBackend(model_path)
        elif backend_name == "exllamav3":
            from .backends.exllamav3.backend import ExLlamaV3Backend

            be = ExLlamaV3Backend(model_path)
        else:
            raise ValueError(f"Unknown backend_name: {backend_name!r}")
        return cls(be, bank_dir=bank_dir, hardware=hw, **kwargs)

    # ------------------------------------------------------------------
    # Step 1: Strict Hot/Cold Local Index (0 GPU unless explicitly pinned!)
    # ------------------------------------------------------------------
    def index(
        self,
        paths: Iterable[Path | str],
        *,
        pin_paths: Iterable[Path | str] = (),
    ) -> ScanReport:
        """Scan local files/folders into Cold metadata in milliseconds (never full sync!)."""
        return self.store.scan_cold(paths, pin_paths=pin_paths)

    def mark_dirty(self, source_path: Path | str) -> int:
        """Instantly downgrade a modified file from Warm to Hot online (< 0.1 ms)."""
        return self.store.mark_dirty(source_path)

    # ------------------------------------------------------------------
    # Step 2: Zero-Config Four-Axis Adaptive Inference
    # ------------------------------------------------------------------
    def ask(
        self,
        question: str,
        *,
        chunk_ids: Optional[Sequence[str]] = None,
        system_prompt: str = "Answer the user's question accurately and concisely based on the provided documents.",
        decode_cfg: Optional[DecodeConfig] = None,
        enable_thinking: bool = False,
        keep_prefix_cache: bool = False,
        schedule_async_promote: bool = True,
        cancel_event: Optional[threading.Event] = None,
    ) -> Tuple[Any, AdaptivePlan]:
        """Run end-to-end adaptive inference (Hybrid Hot/Warm + Prefix-First + Score Entropy)."""
        check_cancelled(cancel_event)
        dcfg = DecodeConfig() if decode_cfg is None else decode_cfg
        records, bank_map, temperatures, _ = self.store.resolve_chunks(chunk_ids)

        if records:
            doc_entries = [(r.chunk_id, r.token_ids) for r in records]
            prompt_ids, spans, q_pos = format_prompt_with_documents(
                self.backend.tokenizer,
                doc_entries,
                question,
                system_prompt=system_prompt,
                enable_thinking=enable_thinking,
                temperatures=temperatures,
            )
        else:
            spans = []
            q_pos = []
            prompt_ids = encode_no_bos(
                self.backend.tokenizer, f"{system_prompt}\n\n{question}\n"
            )

        has_warm_prefix = getattr(self.backend, "has_warm_prefix_cache", False)
        plan = self.planner.plan_initial(
            prompt_ids,
            spec=self.backend.spec,
            documents=spans,
            has_warm_prefix_cache=has_warm_prefix,
        )

        with self._gpu_lock:
            check_cancelled(cancel_event)
            if plan.route == "prefix_cache":
                pout = self.backend.prefill_prefix_cache(
                    prompt_ids, plan.prefix_match_tokens, cancel_event=cancel_event
                )
            elif plan.route == "full_compact":
                pout = self.backend.prefill_lossless(prompt_ids, cancel_event=cancel_event)
            else:
                front = self.backend.prefill_front_and_score(
                    prompt_ids, q_pos, need_scores=True, cancel_event=cancel_event
                )
                if front.anchor_scores is not None:
                    plan = self.planner.adapt_budget_from_anchor(
                        plan,
                        anchor_scores=front.anchor_scores,
                        documents=spans,
                        prompt_tokens=len(prompt_ids),
                        has_kv_sharing=self.backend.spec.supports_minimal_cone,
                    )
                pout = self.backend.prefill_hybrid_tail(
                    front,
                    prompt_ids,
                    spans,
                    bank_map,
                    plan.selection_cfg,
                    question_positions=q_pos,
                    minimal_cone=self.backend.spec.supports_minimal_cone,
                    cancel_event=cancel_event,
                )

            result = self.backend.decode(
                pout,
                dcfg,
                prompt_tokens=prompt_ids,
                keep_prefix_cache=keep_prefix_cache,
                cancel_event=cancel_event,
            )
            if keep_prefix_cache:
                self.planner.router.update_warm_prefix(list(prompt_ids) + list(result.token_ids))

        self.last_plan = plan
        # Lazy background promotion strictly AFTER response completes (never blocks query!)
        if schedule_async_promote and records:
            self.store.maybe_schedule_promotions(records)
        return result, plan
