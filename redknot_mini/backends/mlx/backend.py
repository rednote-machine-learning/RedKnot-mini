"""Unified MLXBackend implementing ``InferenceBackend`` for Gemma 4 & Qwen3.8/3.5."""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import mlx.core as mx

from ...core.contracts import (
    BankArtifact,
    BankFormatSpec,
    ContextSpan,
    DecodeConfig,
    FrontState,
    ModelSpec,
    PrefillOutput,
    check_cancelled,
)
from ...models.registry import detect_model_adapter
from .bank_io import capture_document_bank, load_bank, save_bank
from .gemma4_exec import GenerationResult, RedKnotEngine
from .qwen35_exec import (
    Qwen35RedKnotEngine,
    capture_qwen35_bank,
    load_qwen35_bank,
    save_qwen35_bank,
)


_THREAD_LOCAL = threading.local()


def _ensure_thread_stream() -> Any:
    """Guarantee a valid MLX stream when called from background worker threads."""
    if threading.current_thread() is threading.main_thread():
        return mx.default_stream(mx.default_device())
    st = getattr(_THREAD_LOCAL, "stream", None)
    if st is None:
        st = mx.new_stream(mx.default_device())
        mx.set_default_stream(st)
        _THREAD_LOCAL.stream = st
    return st


class MLXBackend:
    """Implements :class:`InferenceBackend` on Apple Silicon Metal & Linux ``mlx[cuda]``."""

    name = "mlx"

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        model_id: str = "gemma-4",
        chunk_size: int = 1024,
        attn_backend: str = "auto",
        cache_limit_gb: Optional[float] = None,
    ):
        if cache_limit_gb is not None and cache_limit_gb > 0 and hasattr(mx, "set_cache_limit"):
            mx.set_cache_limit(int(cache_limit_gb * 1e9))

        self.model = model
        self.tokenizer = tokenizer
        self.adapter = detect_model_adapter(model)
        self.spec: ModelSpec = self.adapter.inspect(model, model_id=model_id)
        self.default_format: BankFormatSpec = self.adapter.default_bank_format(self.spec)

        if self.spec.family == "gemma4":
            self._exec: Any = RedKnotEngine(
                model,
                tokenizer,
                model_id=model_id,
                chunk_size=chunk_size,
                attn_backend=attn_backend,
            )
        elif self.spec.family == "qwen3_5":
            self._exec = Qwen35RedKnotEngine(
                model, tokenizer, model_id=model_id, chunk_size=chunk_size
            )
        else:
            raise ValueError(f"Unsupported model family for MLXBackend: {self.spec.family}")

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        *,
        chunk_size: int = 1024,
        attn_backend: str = "auto",
        cache_limit_gb: Optional[float] = 1.5,
    ) -> "MLXBackend":
        from mlx_lm import load

        model, tokenizer = load(model_path)
        mx.eval(model.parameters())
        return cls(
            model,
            tokenizer,
            model_id=model_path,
            chunk_size=chunk_size,
            attn_backend=attn_backend,
            cache_limit_gb=cache_limit_gb,
        )

    @property
    def has_warm_prefix_cache(self) -> bool:
        return getattr(self._exec, "_warm_prefix_cache", None) is not None

    def encode_chunk_bank(
        self,
        token_ids: Sequence[int],
        output_path: Path,
        *,
        bank_key: str,
        fmt: Optional[BankFormatSpec] = None,
        left_trim: int = 0,
        cancel_event: Optional[threading.Event] = None,
    ) -> BankArtifact:
        check_cancelled(cancel_event)
        f = fmt or self.default_format
        with mx.stream(_ensure_thread_stream()):
            if self.spec.family == "gemma4":
                gs = min(f.group_size, self._exec.topology.head_dim)
                bank, cap_s = capture_document_bank(
                    self.model,
                    token_ids,
                    doc_id=bank_key,
                    topology=self._exec.topology,
                    swa_bits=f.local_bits,
                    global_bits=f.global_bits,
                    group_size=gs,
                    chunk_size=self._exec.chunk_size,
                    left_trim=left_trim,
                )
                disk_b = save_bank(output_path, bank)
                return BankArtifact(
                    bank_key=bank_key,
                    path=output_path,
                    num_tokens=bank.num_tokens,
                    disk_bytes=disk_b,
                    capture_s=cap_s,
                    schema=f.schema,
                    handle=bank,
                )

            # Qwen3.8 / Qwen3.5 affine + Pre-pRoPE chunk capture
            trimmed_ids = list(token_ids)[left_trim:] if left_trim > 0 else list(token_ids)
            qbank, cap_s = capture_qwen35_bank(
                self.model,
                trimmed_ids,
                full_bits=f.global_bits,
                state_bits=f.state_bits,
                group_size=min(f.group_size, self._exec.topology.linear_key_head_dim),
                prune_eps=f.prune_eps,
            )
            disk_b = save_qwen35_bank(qbank, output_path)
            return BankArtifact(
                bank_key=bank_key,
                path=output_path,
                num_tokens=qbank.num_tokens,
                disk_bytes=disk_b,
                capture_s=cap_s,
                schema=f.schema,
                handle=qbank,
            )

    def load_bank(self, path: Path) -> Any:
        if self.spec.family == "gemma4":
            bank, _ = load_bank(path)
            return bank
        qbank, _ = load_qwen35_bank(path)
        return qbank

    def prefill_prefix_cache(
        self,
        token_ids: Sequence[int],
        prefix_len: int,
        *,
        cancel_event: Optional[threading.Event] = None,
    ) -> PrefillOutput:
        check_cancelled(cancel_event)
        if self.spec.family == "gemma4" and self.has_warm_prefix_cache:
            logits, cache, stats = self._exec._prefill_with_prefix_cache(token_ids, prefix_len)
            return PrefillOutput(first_logits=logits, cache=cache, stats=stats)
        return self.prefill_lossless(token_ids, cancel_event=cancel_event)

    def prefill_lossless(
        self,
        token_ids: Sequence[int],
        *,
        cancel_event: Optional[threading.Event] = None,
    ) -> PrefillOutput:
        if self.spec.family == "gemma4":
            logits, cache, stats = self._exec.prefill_full_tail_compact(
                token_ids, cancel_event=cancel_event
            )
        else:
            logits, cache, stats = self._exec.prefill_full_native(
                token_ids, cancel_event=cancel_event
            )
        return PrefillOutput(first_logits=logits, cache=cache, stats=stats)

    def prefill_front_and_score(
        self,
        token_ids: Sequence[int],
        question_positions: Sequence[int],
        *,
        need_scores: bool = True,
        cancel_event: Optional[threading.Event] = None,
    ) -> FrontState:
        return self._exec.prefill_front_and_score(
            token_ids,
            question_positions,
            need_scores=need_scores,
            cancel_event=cancel_event,
        )

    def prefill_hybrid_tail(
        self,
        front: FrontState,
        token_ids: Sequence[int],
        spans: Sequence[ContextSpan],
        bank_map: Dict[str, Any],
        selection_cfg: Any,
        *,
        question_positions: Optional[Sequence[int]] = None,
        minimal_cone: bool = True,
        cancel_event: Optional[threading.Event] = None,
    ) -> PrefillOutput:
        if self.spec.family == "gemma4":
            logits, cache, stats = self._exec.prefill_hybrid_tail(
                front,
                spans,
                bank_map,
                selection_cfg=selection_cfg,
                question_positions=question_positions,
                minimal_cone=minimal_cone,
                cancel_event=cancel_event,
            )
        else:
            logits, cache, stats = self._exec.prefill_hybrid_tail(
                front,
                spans,
                bank_map,
                selection_cfg=selection_cfg,
                cancel_event=cancel_event,
            )
        return PrefillOutput(first_logits=logits, cache=cache, stats=stats)

    def decode(
        self,
        prefill_out: PrefillOutput,
        cfg: DecodeConfig,
        *,
        prompt_tokens: Sequence[int] = (),
        keep_prefix_cache: bool = False,
        cancel_event: Optional[threading.Event] = None,
    ) -> GenerationResult:
        if self.spec.family == "gemma4":
            start_in_thought = bool(
                self._exec.thought_start_ids
                and len(prompt_tokens) >= 1
                and int(prompt_tokens[-1]) in self._exec.thought_start_ids
            )
            out_ids, dec_s, stop_reason, rum_ev = self._exec.decode(
                prefill_out.first_logits,
                prefill_out.cache,
                max_tokens=cfg.max_tokens,
                temperature=cfg.temperature,
                anti_rumination=cfg.anti_rumination,
                max_thought_tokens=cfg.max_thought_tokens,
                early_close_answer_tokens=cfg.early_close_answer_tokens,
                start_in_thought=start_in_thought,
                on_token=cfg.on_token,
                cancel_event=cancel_event,
            )
            if keep_prefix_cache:
                self._exec._warm_prefix_cache = prefill_out.cache
            else:
                mx.clear_cache()
        else:
            out_ids, dec_s, stop_reason, rum_ev = self._exec.decode(
                prefill_out.first_logits,
                prefill_out.cache,
                max_tokens=cfg.max_tokens,
                temperature=cfg.temperature,
                on_token=cfg.on_token,
                cancel_event=cancel_event,
            )
            mx.clear_cache()

        text = self.tokenizer.decode(out_ids, skip_special_tokens=True) if self.tokenizer else ""
        ttft_s = prefill_out.stats.prefill_s
        decode_tok_s = (max(0, len(out_ids) - 1) / dec_s) if dec_s > 0 else 0.0
        return GenerationResult(
            text=text,
            token_ids=out_ids,
            ttft_s=ttft_s,
            decode_s=dec_s,
            total_s=ttft_s + dec_s,
            decode_tok_s=decode_tok_s,
            stop_reason=stop_reason,
            prefill_stats=prefill_out.stats,
            rumination_event=rum_ev,
            route_decision=None,
        )
