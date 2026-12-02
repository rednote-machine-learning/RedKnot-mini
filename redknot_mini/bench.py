"""Reproducible zero-archive benchmarks and statistical evaluation for RedKnot-mini.

Includes:
1. Deterministic RULER Multi-Key NIAH (4-key) & 4-Hop Variable Tracking (5-var chain)
   split into independent cacheable document chunks with strict 0% prefix hit.
2. Deterministic Multi-Document 2-Hop Bridge QA (zero external data required).
3. Optional official LongBench v1 multi-hop zip loader (2wikimqa / hotpotqa / musique)
   with deterministic document shuffling to guarantee 0% prefix hit.
4. Official QA Token F1, RULER string_match_all, and 5,000-draw paired Bootstrap 95% CI.
"""
from __future__ import annotations

import json
import random
import re
import string
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .core.selector import DocumentSpan
from .core.tiered_store import encode_no_bos, format_prompt_with_documents


@dataclass
class BenchCase:
    case_id: str
    task: str
    prompt_ids: List[int]
    documents: List[DocumentSpan]
    doc_tokens: Dict[str, List[int]]
    question_positions: List[int]
    references: List[str]
    score_type: str  # "f1" | "string_match_all"
    prefix_order_seed: int = 0


_ADJECTIVES = (
    "amber brisk cobalt coral crisp dusty faint gentle golden hazy ivory keen "
    "lilac lunar mellow misty pale quiet rustic silver steady swift violet vivid"
).split()
_NOUNS = (
    "atlas beacon bridge canal candle cedar compass crane delta dune fern harbor "
    "lantern maple meadow mirror orchid pebble planet raven ridge river stone willow"
).split()
_FILLER_PARAGRAPHS = [
    "Maritime navigation logs from the northern observatory record steady barometric pressure across the coastal stations during autumn surveys. Instrument readings were archived weekly for calibration.",
    "Municipal forestry reports document seasonal growth across upland cedar reserves, noting soil moisture patterns and trail maintenance schedules prepared by regional botanists.",
    "Architectural inventories of nineteenth-century harbor warehouses emphasize masonry archways, timber trusses, and slate roofing constructed to withstand winter gales.",
    "Hydrological stations along the eastern watershed measure turbidity, sediment drift, and tributary inflow rates throughout snowmelt transitions in early spring.",
    "Geological field notebooks catalog basalt strata, quartz veins, and coastal erosion terraces observed across the peninsula during multi-year mapping expeditions.",
    "Astronomical transit tables compiled at mountain observatories track seasonal parallax shifts, mirror coating intervals, and atmospheric seeing indices.",
]

_CITIES = [
    "Valdoria", "Kestrelia", "Morwenna", "Solstice", "Bramford", "Oakhaven",
    "Lindenport", "Crestholm", "Vespera", "Thornwick", "Aurelia", "Dunmore",
    "Calderon", "Harrowgate", "Silverson", "Mirefield", "Alabaster", "Westmere",
]
_PERSONS = [
    "Elena Rostova", "Marcus Vance", "Clara Lindqvist", "Julian Thorne",
    "Nadia Okafor", "Arthur Pendelton", "Sora Takahashi", "Viktor Kovalenko",
    "Miriam Haddad", "Devon Holloway", "Freya Solberg", "Mateo Castellanos",
    "Priya Subramanian", "Henrik Lindholm", "Tessa Gallagher", "Kenji Watanabe",
]
_PROJECTS = [
    "Project Helios", "Project Borealis", "Project Meridien", "Project Halcyon",
    "Project Zephyr", "Project Solstice", "Project Sentinel", "Project Catalyst",
    "Project Pelagic", "Project Veridian", "Project Albatross", "Project Horizon",
]
_CODES = [
    "KRN-419", "VLT-802", "MRD-537", "HLC-294", "ZPH-618", "SLT-745",
    "SNT-183", "CTL-950", "PLG-362", "VRD-471", "ALB-826", "HRZ-509",
]


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(ch for ch in s if ch not in string.punctuation)
    return " ".join(s.split())


def qa_f1_score(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(pred_tokens)
    rec = num_same / len(gold_tokens)
    return 100.0 * (2 * prec * rec) / (prec + rec)


def string_match_all_score(prediction: str, required_items: Sequence[str]) -> float:
    if not required_items:
        return 0.0
    pred_low = prediction.lower()
    hits = sum(1 for item in required_items if item.lower() in pred_low)
    return 100.0 * hits / len(required_items)


def score_prediction(prediction: str, references: Sequence[str], score_type: str) -> float:
    # Strip any Gemma thinking block before scoring final answer
    cleaned = prediction
    for end_tag in ("<|thought|>", "</thought>", "</think>"):
        if end_tag in cleaned:
            cleaned = cleaned.rsplit(end_tag, 1)[-1]
    cleaned = cleaned.strip()

    if score_type == "string_match_all":
        return string_match_all_score(cleaned, references)
    if not references:
        return 0.0
    return max(qa_f1_score(cleaned, ref) for ref in references)


def paired_bootstrap_ci(
    a: Sequence[float],
    b: Sequence[float],
    *,
    draws: int = 5000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap 95% confidence interval for mean(a - b) using NumPy PCG64."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    diff = arr_a - arr_b
    n = len(diff)
    if n == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(draws, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean": round(float(diff.mean()), 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
    }


def _make_filler_chunk_text(
    rng: random.Random,
    doc_idx: int,
    target_chars: int,
    inserted_sentence: Optional[str] = None,
) -> str:
    parts: List[str] = [f"=== Document {doc_idx + 1} ===\n"]
    cur = len(parts[0])
    while cur < target_chars:
        p = rng.choice(_FILLER_PARAGRAPHS)
        parts.append(p + " ")
        cur += len(p) + 1
    if inserted_sentence:
        pos = rng.randint(1, max(1, len(parts) - 1))
        parts.insert(pos, f"\n{inserted_sentence}\n")
    return "".join(parts)


def generate_ruler_cases(
    tokenizer: Any,
    *,
    target_tokens: int = 16384,
    num_chunks: int = 8,
    per_task: int = 4,
    seed: int = 42,
) -> List[BenchCase]:
    """Generate deterministic multi-chunk RULER MK-NIAH & 4-Hop VT cases (0% prefix hit)."""
    cases: List[BenchCase] = []
    keys = [f"{a}-{n}" for a in _ADJECTIVES for n in _NOUNS]
    chunk_tok_budget = max(512, (target_tokens - 256) // num_chunks)
    approx_chars_per_chunk = chunk_tok_budget * 4

    for task in ("niah_multikey_4", "variable_tracking_4hop"):
        for i in range(per_task):
            rng = random.Random(f"redknot-mini/{task}/{target_tokens}/{seed}/{i}")
            chunk_inserts: Dict[int, str] = {}

            if task == "niah_multikey_4":
                terms = rng.sample(keys, 4)
                vals = rng.sample(range(1000000, 9999999), 4)
                target_idx = rng.randrange(4)
                chosen_chunks = rng.sample(range(num_chunks), min(4, num_chunks))
                for c_idx, (term, val) in zip(chosen_chunks, zip(terms, vals)):
                    chunk_inserts[c_idx] = (
                        f"Special archival entry: the secret magic number for {term} is {val}."
                    )
                question = f"What is the secret magic number for {terms[target_idx]}? Reply with only the number."
                refs = [str(vals[target_idx])]
            else:
                names: List[str] = []
                while len(names) < 5:
                    cand = "".join(rng.choices(string.ascii_uppercase, k=5))
                    if cand not in names:
                        names.append(cand)
                val = str(rng.randrange(10000, 99999))
                facts = [f"Assignment record: VAR {names[0]} = {val}."] + [
                    f"Assignment record: VAR {b} = VAR {a}." for a, b in zip(names, names[1:])
                ]
                chosen_chunks = rng.sample(range(num_chunks), min(len(facts), num_chunks))
                for c_idx, fact in zip(chosen_chunks, facts):
                    chunk_inserts[c_idx] = fact
                question = (
                    f"List all five variables that are assigned the value {val} "
                    f"(directly or transitively). Reply with the 5 variable names separated by commas."
                )
                refs = names

            doc_entries: List[Tuple[str, List[int]]] = []
            doc_tokens: Dict[str, List[int]] = {}
            for c_idx in range(num_chunks):
                txt = _make_filler_chunk_text(
                    rng, c_idx, approx_chars_per_chunk, inserted_sentence=chunk_inserts.get(c_idx)
                )
                toks = encode_no_bos(tokenizer, txt)[:chunk_tok_budget]
                # Ensure inserted fact was not truncated by placing it safely inside budget
                if c_idx in chunk_inserts:
                    fact_toks = encode_no_bos(tokenizer, "\n" + chunk_inserts[c_idx] + "\n")
                    insert_at = min(len(toks) // 2, max(128, len(toks) - len(fact_toks) - 128))
                    toks = toks[:insert_at] + fact_toks + toks[insert_at + len(fact_toks) :]
                    toks = toks[:chunk_tok_budget]
                doc_id = f"{task}_q{i}_c{c_idx}"
                doc_entries.append((doc_id, toks))
                doc_tokens[doc_id] = toks

            # Shuffle chunk order deterministically per question -> strict 0% prefix overlap
            rng.shuffle(doc_entries)
            prompt_ids, spans, q_pos = format_prompt_with_documents(
                tokenizer, doc_entries, question
            )
            cases.append(
                BenchCase(
                    case_id=f"{task}_{i}",
                    task=task,
                    prompt_ids=prompt_ids,
                    documents=spans,
                    doc_tokens=doc_tokens,
                    question_positions=q_pos,
                    references=refs,
                    score_type="string_match_all",
                    prefix_order_seed=seed + i,
                )
            )
    return cases


def generate_multihop_qa_cases(
    tokenizer: Any,
    *,
    target_tokens: int = 16384,
    num_chunks: int = 8,
    num_cases: int = 8,
    seed: int = 42,
) -> List[BenchCase]:
    """Generate deterministic 2-hop cross-document bridge QA cases with shared distractor pool.

    Mimics real multi-doc RAG (like 2WikiMQA/HotpotQA): a shared library of background
    documents is recombined in shuffled orders across questions (0% prefix hit,
    high document-bank reuse across queries so break-even N* is measured faithfully!).
    """
    rng = random.Random(f"redknot-mini/multihop/{target_tokens}/{seed}")
    chunk_tok_budget = max(512, (target_tokens - 256) // num_chunks)
    approx_chars = chunk_tok_budget * 4

    # Build a shared pool of distractor documents reused across queries (models real RAG corpus!)
    pool_size = max(num_chunks + 4, 16)
    distractor_pool: List[Tuple[str, List[int]]] = []
    for p_idx in range(pool_size):
        txt = _make_filler_chunk_text(rng, p_idx, approx_chars)
        toks = encode_no_bos(tokenizer, txt)[:chunk_tok_budget]
        distractor_pool.append((f"shared_bg_{p_idx}", toks))

    cases: List[BenchCase] = []
    for i in range(num_cases):
        qrng = random.Random(f"redknot-mini/multihop-q/{target_tokens}/{seed}/{i}")
        person = _PERSONS[i % len(_PERSONS)]
        project = _PROJECTS[(i * 3 + 1) % len(_PROJECTS)]
        city = _CITIES[(i * 5 + 2) % len(_CITIES)]
        code = _CODES[(i * 7 + 3) % len(_CODES)]

        # Hop-1 fact in doc A, Hop-2 fact in doc B (zero lexical overlap between question and doc B!)
        hop1_fact = (
            f"Personnel directory update: {person} was appointed chief lead of {project} "
            f"during the fiscal review in {city}."
        )
        hop2_fact = (
            f"Vault security registry: the emergency override code assigned to {project} "
            f"is {code} (verified by headquarters)."
        )

        # Build two evidence chunks of size chunk_tok_budget
        def make_ev_chunk(doc_id: str, fact: str, idx_seed: int) -> Tuple[str, List[int]]:
            base_txt = _make_filler_chunk_text(qrng, idx_seed, approx_chars)
            base_toks = encode_no_bos(tokenizer, base_txt)[:chunk_tok_budget]
            fact_toks = encode_no_bos(tokenizer, "\n" + fact + "\n")
            pos = qrng.randint(256, max(257, len(base_toks) - len(fact_toks) - 256))
            merged = (base_toks[:pos] + fact_toks + base_toks[pos + len(fact_toks) :])[:chunk_tok_budget]
            return doc_id, merged

        ev1 = make_ev_chunk(f"mh_q{i}_hop1", hop1_fact, 100 + i)
        ev2 = make_ev_chunk(f"mh_q{i}_hop2", hop2_fact, 200 + i)

        # Sample num_chunks - 2 shared background chunks & shuffle all chunks (0% prefix hit!)
        bg_sample = qrng.sample(distractor_pool, max(0, num_chunks - 2))
        doc_entries = [ev1, ev2] + bg_sample
        qrng.shuffle(doc_entries)
        doc_tokens = {doc_id: toks for doc_id, toks in doc_entries}

        question = (
            f"What is the emergency override code assigned to the project led by {person}? "
            f"Reply with only the code."
        )
        prompt_ids, spans, q_pos = format_prompt_with_documents(
            tokenizer, doc_entries, question
        )
        cases.append(
            BenchCase(
                case_id=f"multihop_bridge_{i}",
                task="multihop_2hop",
                prompt_ids=prompt_ids,
                documents=spans,
                doc_tokens=doc_tokens,
                question_positions=q_pos,
                references=[code],
                score_type="string_match_all",
                prefix_order_seed=seed + i,
            )
        )
    return cases


def load_longbench_multihop_cases(
    longbench_frozen_dir: Path | str,
    tokenizer: Any,
    *,
    datasets: Sequence[str] = ("2wikimqa", "hotpotqa", "musique"),
    per_dataset: int = 8,
    max_tokens: int = 32768,
    chunk_tokens: int = 4096,
    seed: int = 42,
) -> List[BenchCase]:
    """Load public LongBench v1 multi-hop QA cases and shuffle chunks for 0% prefix hit."""
    frozen = Path(longbench_frozen_dir)
    cases: List[BenchCase] = []
    rng = random.Random(seed)

    for ds in datasets:
        zpath = frozen / f"{ds}.zip"
        if not zpath.is_file():
            continue
        with zipfile.ZipFile(zpath) as zf:
            jsonl_names = [n for n in zf.namelist() if n.endswith(".jsonl") or n.endswith(".json")]
            if not jsonl_names:
                continue
            rows: List[Dict[str, Any]] = []
            for name in sorted(jsonl_names):
                raw = zf.read(name).decode("utf-8", errors="ignore")
                if name.endswith(".jsonl"):
                    for line in raw.splitlines():
                        if line.strip():
                            rows.append(json.loads(line))
                else:
                    obj = json.loads(raw)
                    if isinstance(obj, list):
                        rows.extend(obj)
                    elif isinstance(obj, dict):
                        rows.append(obj)

        picked = 0
        for row in rows:
            if picked >= per_dataset:
                break
            context = row.get("context") or ""
            question = row.get("input") or row.get("question") or ""
            answers = row.get("answers") or row.get("references") or []
            if isinstance(answers, str):
                answers = [answers]
            if not context or not question or not answers:
                continue

            # Split context by Passage boundaries if present, else fixed token chunks
            ctx_tokens = encode_no_bos(tokenizer, context)
            budget = max_tokens - 512
            if len(ctx_tokens) > budget:
                ctx_tokens = ctx_tokens[:budget]
            if len(ctx_tokens) < 2048:
                continue

            doc_entries: List[Tuple[str, List[int]]] = []
            for c_idx, s in enumerate(range(0, len(ctx_tokens), chunk_tokens)):
                e = min(len(ctx_tokens), s + chunk_tokens)
                if e - s < 256 and doc_entries:
                    prev_id, prev_toks = doc_entries.pop()
                    doc_entries.append((prev_id, prev_toks + ctx_tokens[s:e]))
                else:
                    doc_entries.append((f"{ds}_{picked}_c{c_idx}", ctx_tokens[s:e]))

            # Shuffle chunks so prefix match is strictly 0%
            rng.shuffle(doc_entries)
            doc_tokens = {doc_id: toks for doc_id, toks in doc_entries}
            prompt_ids, spans, q_pos = format_prompt_with_documents(
                tokenizer, doc_entries, question
            )
            cases.append(
                BenchCase(
                    case_id=f"{ds}_{row.get('index', picked)}",
                    task=ds,
                    prompt_ids=prompt_ids,
                    documents=spans,
                    doc_tokens=doc_tokens,
                    question_positions=q_pos,
                    references=[str(a) for a in answers],
                    score_type="f1",
                    prefix_order_seed=seed + picked,
                )
            )
            picked += 1

    return cases
