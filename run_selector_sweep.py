from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from agentkv_selector_mre.longmem_data import (
    LONG_MEMORY_PREAMBLE,
    _build_store,
    _extract_prediction,
    _read_examples,
    _score,
    _answer_memory_segment_ids,
)


def _effective_cfg(cfg):
    return getattr(cfg, "text_config", None) or cfg


def _get_language_layers(model):
    candidates = [
        lambda m: getattr(getattr(m, "model", None), "layers", None),
        lambda m: getattr(getattr(getattr(m, "model", None), "model", None), "layers", None),
        lambda m: getattr(getattr(getattr(m, "model", None), "language_model", None), "layers", None),
        lambda m: getattr(getattr(getattr(getattr(m, "model", None), "model", None), "language_model", None), "layers", None),
    ]
    for fn in candidates:
        layers = fn(model)
        if layers is not None:
            return layers
    raise RuntimeError("Cannot find language decoder layers on model wrapper")




def _get_signal_backbone(model):
    candidates = [
        lambda m: getattr(getattr(m, "model", None), "language_model", None),
        lambda m: getattr(getattr(getattr(m, "model", None), "model", None), "language_model", None),
        lambda m: getattr(getattr(getattr(getattr(m, "model", None), "model", None), "model", None), "language_model", None),
        lambda m: getattr(getattr(m, "model", None), "model", None),
    ]
    for fn in candidates:
        b = fn(model)
        if b is not None and hasattr(b, "layers"):
            return b
    return None

def _load_model_and_tokenizer(model_id: str):
    p = Path(model_id)
    model_dir = str(p) if p.exists() else model_id
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    if (Path(model_dir) / "quantize_config.json").exists():
        from gptqmodel.models.definitions.qwen3_5 import Qwen3_5QModel
        Qwen3_5QModel.require_load_processor = False
        from gptqmodel import GPTQModel
        model = GPTQModel.from_quantized(str(model_dir), device="cuda:0", trust_remote_code=True)
    else:
        # HF, AWQ, and other Transformers-compatible quantized checkpoints share
        # this path. If a quantized backend is unavailable, Transformers raises
        # a clear load-time error instead of silently changing selector logic.
        use_cuda = torch.cuda.is_available()
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            trust_remote_code=True,
            dtype=torch.bfloat16 if use_cuda else torch.float32,
            device_map="auto" if use_cuda else None,
            low_cpu_mem_usage=True,
        )
    model.eval()
    return tok, model, str(model_dir)



def _runtime_ids(segments):
    return [s.segment_id for s in segments if "runtime_envelope" in set(s.tags)]


def _memory_ids(segments):
    protected = set(_runtime_ids(segments))
    return [s.segment_id for s in segments if s.segment_id not in protected]


def _segment_token_len(tok, text: str) -> int:
    return len(tok.encode(text, add_special_tokens=False))


def _render_prompt(tok, segments, visible_ids: set[str], *, with_spans: bool = False):
    parts = [LONG_MEMORY_PREAMBLE.strip(), "\nActive memory pages:"]
    spans = {}
    ids: list[int] = tok.encode(parts[0] + parts[1], add_special_tokens=False)
    for seg in segments:
        if seg.segment_id not in visible_ids:
            continue
        text = f"\n[{seg.segment_id} | {seg.role} | {seg.segment_type}]\n{seg.text}\n"
        seg_ids = tok.encode(text, add_special_tokens=False)
        start = len(ids)
        ids.extend(seg_ids)
        spans[seg.segment_id] = (start, len(ids))
    tail = "\nAnswer:\n"
    ids.extend(tok.encode(tail, add_special_tokens=False))
    if with_spans:
        return ids, spans
    return tok.decode(ids, skip_special_tokens=False)


def _query_positions(spans: dict[str, tuple[int,int]], segments) -> list[int]:
    qids = [s.segment_id for s in segments if s.segment_type in {"current_input", "answer_request"}]
    pos = []
    for sid in qids:
        if sid in spans:
            a,b = spans[sid]
            pos.extend(range(a,b))
    return pos[-96:] if len(pos) > 96 else pos


def _install_projection_hooks(model, cfg):
    records = []
    hooks = []
    layers = _get_language_layers(model)
    cfg = _effective_cfg(cfg)
    layer_types = list(getattr(cfg, "layer_types", []))
    for idx, layer in enumerate(layers):
        ltype = layer_types[idx] if idx < len(layer_types) else ""
        if hasattr(layer, "self_attn"):
            rec = {"idx": idx, "type": "full_attention", "q": None, "k": None}
            def make_q(r):
                def hook(_m, _inp, out):
                    r["q"] = out.detach().to(torch.float32).cpu()
                return hook
            def make_k(r):
                def hook(_m, _inp, out):
                    r["k"] = out.detach().to(torch.float32).cpu()
                return hook
            hooks.append(layer.self_attn.q_proj.register_forward_hook(make_q(rec)))
            hooks.append(layer.self_attn.k_proj.register_forward_hook(make_k(rec)))
            records.append(rec)
        if ltype == "linear_attention" and hasattr(layer, "linear_attn") and (hasattr(layer.linear_attn, "in_proj_qkvz") or hasattr(layer.linear_attn, "in_proj_qkv")):
            rec = {"idx": idx, "type": "linear_attention", "qkvz": None}
            def make_qkvz(r):
                def hook(_m, _inp, out):
                    r["qkvz"] = out.detach().to(torch.float32).cpu()
                return hook
            proj = getattr(layer.linear_attn, "in_proj_qkvz", None) or getattr(layer.linear_attn, "in_proj_qkv")
            hooks.append(proj.register_forward_hook(make_qkvz(rec)))
            records.append(rec)
    return records, hooks



def _collect_projection_records_pagewise(model, tok, segments, max_segment_tokens: int = 0):
    """Collect Q/K-like projections page by page.

    This follows the KVMem setting more closely than one long prompt pass:
    each history page exposes a compact selector signal, so old pages are not
    dropped merely because a signal-only prompt exceeded the local window.
    """
    spans = {}
    records, hooks = _install_projection_hooks(model, model.config)
    accum = []
    for rec in records:
        item = {"idx": rec["idx"], "type": rec["type"]}
        if rec["type"] == "full_attention":
            item["q_parts"] = []
            item["k_parts"] = []
        else:
            item["qkvz_parts"] = []
        accum.append(item)
    backbone = _get_signal_backbone(model)
    device = next(model.parameters()).device
    offset = 0
    try:
        with torch.inference_mode():
            for seg in segments:
                text = f"\n[{seg.segment_id} | {seg.role} | {seg.segment_type}]\n{seg.text}\n"
                ids = tok.encode(text, add_special_tokens=False)
                if max_segment_tokens > 0 and len(ids) > max_segment_tokens:
                    if seg.segment_type in {"current_input", "answer_request"}:
                        ids = ids[-max_segment_tokens:]
                    else:
                        ids = ids[:max_segment_tokens]
                if not ids:
                    continue
                spans[seg.segment_id] = (offset, offset + len(ids))
                offset += len(ids)
                input_tensor = torch.tensor([ids], dtype=torch.long, device=device)
                mask = torch.ones_like(input_tensor)
                if backbone is not None:
                    _ = backbone(input_ids=input_tensor, attention_mask=mask, use_cache=False)
                else:
                    _ = model(input_ids=input_tensor, attention_mask=mask, use_cache=False, logits_to_keep=1)
                for rec, item in zip(records, accum):
                    if rec["type"] == "full_attention":
                        if rec.get("q") is not None and rec.get("k") is not None:
                            item["q_parts"].append(rec["q"])
                            item["k_parts"].append(rec["k"])
                        rec["q"] = None
                        rec["k"] = None
                    else:
                        if rec.get("qkvz") is not None:
                            item["qkvz_parts"].append(rec["qkvz"])
                        rec["qkvz"] = None
    finally:
        for h in hooks:
            h.remove()
    final_records = []
    for item in accum:
        rec = {"idx": item["idx"], "type": item["type"]}
        if item["type"] == "full_attention":
            rec["q"] = torch.cat(item["q_parts"], dim=1) if item["q_parts"] else None
            rec["k"] = torch.cat(item["k_parts"], dim=1) if item["k_parts"] else None
        else:
            rec["qkvz"] = torch.cat(item["qkvz_parts"], dim=1) if item["qkvz_parts"] else None
        final_records.append(rec)
    return final_records, spans


def _collect_projection_mean_summaries_pagewise(model, tok, segments, max_segment_tokens: int = 0):
    """Collect only page-level mean Q/K summaries.

    Mean-K does not need token-level Q/K tensors. Keeping full projection
    records over 100K-token memories can exhaust host/GPU memory before the
    selector is evaluated. This collector immediately reduces each page to a
    per-layer mean-K summary and each current-query page to a mean-Q summary.
    """
    records, hooks = _install_projection_hooks(model, model.config)
    summaries = []
    for rec in records:
        summaries.append({
            "idx": rec["idx"],
            "type": rec["type"],
            "q_parts": [],
            "k_means": {},
        })
    backbone = _get_signal_backbone(model)
    device = next(model.parameters()).device
    cfg = _effective_cfg(model.config)
    query_types = {"current_input", "answer_request"}
    try:
        with torch.inference_mode():
            for seg in segments:
                text = f"\n[{seg.segment_id} | {seg.role} | {seg.segment_type}]\n{seg.text}\n"
                ids = tok.encode(text, add_special_tokens=False)
                if max_segment_tokens > 0 and len(ids) > max_segment_tokens:
                    if seg.segment_type in query_types:
                        ids = ids[-max_segment_tokens:]
                    else:
                        ids = ids[:max_segment_tokens]
                if not ids:
                    continue
                input_tensor = torch.tensor([ids], dtype=torch.long, device=device)
                mask = torch.ones_like(input_tensor)
                if backbone is not None:
                    _ = backbone(input_ids=input_tensor, attention_mask=mask, use_cache=False)
                else:
                    _ = model(input_ids=input_tensor, attention_mask=mask, use_cache=False, logits_to_keep=1)
                for rec, item in zip(records, summaries):
                    pair = _full_layer_qk(rec, cfg) if rec["type"] == "full_attention" else _linear_layer_qk(rec, cfg)
                    rec["q"] = None
                    rec["k"] = None
                    rec["qkvz"] = None
                    if pair is None:
                        continue
                    q, k = pair
                    if seg.segment_type in query_types:
                        item["q_parts"].append(q.mean(dim=0))
                    elif seg.segment_id in _memory_ids(segments):
                        item["k_means"][seg.segment_id] = k.mean(dim=0)
    finally:
        for h in hooks:
            h.remove()
    final = []
    for item in summaries:
        q_mean = torch.stack(item["q_parts"], dim=0).mean(dim=0) if item["q_parts"] else None
        final.append({
            "idx": item["idx"],
            "type": item["type"],
            "q_mean": q_mean,
            "k_means": item["k_means"],
        })
    return final


def _collect_projection_records(model, tok, segments, max_signal_tokens: int = 32768):
    visible = {s.segment_id for s in segments}
    input_ids, spans = _render_prompt(tok, segments, visible, with_spans=True)
    if max_signal_tokens > 0 and len(input_ids) > max_signal_tokens:
        offset = len(input_ids) - max_signal_tokens
        input_ids = input_ids[offset:]
        new_spans = {}
        for sid, (a, b) in spans.items():
            aa, bb = max(0, a - offset), b - offset
            if bb > 0 and aa < len(input_ids):
                new_spans[sid] = (aa, min(len(input_ids), bb))
        spans = new_spans
    input_tensor = torch.tensor([input_ids], dtype=torch.long, device=next(model.parameters()).device)
    mask = torch.ones_like(input_tensor)
    records, hooks = _install_projection_hooks(model, model.config)
    try:
        with torch.inference_mode():
            # Selector signal collection only needs intermediate Q/K-like projections.
            # Calling the CausalLM wrapper materializes lm_head logits for every
            # prompt token, which is unnecessary and can OOM on 9B/long-memory inputs.
            backbone = _get_signal_backbone(model)
            if backbone is not None:
                _ = backbone(input_ids=input_tensor, attention_mask=mask, use_cache=False)
            else:
                _ = model(input_ids=input_tensor, attention_mask=mask, use_cache=False, logits_to_keep=1)
    finally:
        for h in hooks:
            h.remove()
    return records, spans


def _full_layer_qk(rec, cfg):
    q = rec.get("q")
    k = rec.get("k")
    if q is None or k is None:
        return None
    q = q[0]
    k = k[0]
    cfg = _effective_cfg(cfg)
    hd = int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads))
    nh = int(cfg.num_attention_heads)
    nkv = int(cfg.num_key_value_heads)
    # Qwen3.5 full attention q_proj emits q plus output gate.
    q = q.view(q.shape[0], nh, hd * 2)[..., :hd]
    k = k.view(k.shape[0], nkv, hd)
    groups = max(1, nh // nkv)
    q = q.view(q.shape[0], nkv, groups, hd).mean(dim=2)
    return q, k


def _linear_layer_qk(rec, cfg):
    cfg = _effective_cfg(cfg)
    x = rec.get("qkvz")
    if x is None:
        return None
    x = x[0]
    n = int(cfg.linear_num_key_heads)
    d = int(cfg.linear_key_head_dim)
    qdim = n * d
    kdim = n * d
    q = x[:, :qdim].view(x.shape[0], n, d)
    k = x[:, qdim:qdim+kdim].view(x.shape[0], n, d)
    return q, k


def _mean_k_scores(records, spans, segments, qpos, cfg, *, layer_filter: str):
    mem_ids = _memory_ids(segments)
    scores = {sid: 0.0 for sid in mem_ids}
    counts = defaultdict(int)
    for rec in records:
        if layer_filter != "all" and rec["type"] != layer_filter:
            continue
        pair = _full_layer_qk(rec, cfg) if rec["type"] == "full_attention" else _linear_layer_qk(rec, cfg)
        if pair is None or not qpos:
            continue
        q, k = pair
        q_mean = q[qpos].mean(dim=0)
        scale = math.sqrt(q.shape[-1])
        for sid in mem_ids:
            a,b = spans.get(sid, (0,0))
            if b <= a:
                continue
            k_mean = k[a:b].mean(dim=0)
            val = float((q_mean * k_mean).sum(dim=-1).mean().item() / scale)
            scores[sid] += val
            counts[sid] += 1
    for sid in scores:
        if counts[sid]:
            scores[sid] /= counts[sid]
    return scores


def _mean_k_scores_from_summaries(summaries, segments, cfg, *, layer_filter: str):
    mem_ids = _memory_ids(segments)
    scores = {sid: 0.0 for sid in mem_ids}
    counts = defaultdict(int)
    for rec in summaries:
        if layer_filter != "all" and rec["type"] != layer_filter:
            continue
        q_mean = rec.get("q_mean")
        if q_mean is None:
            continue
        scale = math.sqrt(q_mean.shape[-1])
        for sid in mem_ids:
            k_mean = rec["k_means"].get(sid)
            if k_mean is None:
                continue
            val = float((q_mean * k_mean).sum(dim=-1).mean().item() / scale)
            scores[sid] += val
            counts[sid] += 1
    for sid in scores:
        if counts[sid]:
            scores[sid] /= counts[sid]
    return scores


def _exact_mass_scores(records, spans, segments, qpos, cfg, *, candidate_ids: set[str] | None = None):
    mem_ids = _memory_ids(segments)
    if candidate_ids is not None:
        mem_ids = [sid for sid in mem_ids if sid in candidate_ids]
    scores = {sid: 0.0 for sid in mem_ids}
    layer_count = 0
    key_positions = []
    key_owner = []
    for sid in mem_ids:
        a,b = spans.get(sid, (0,0))
        for p in range(a,b):
            key_positions.append(p)
            key_owner.append(sid)
    if not key_positions or not qpos:
        return scores
    key_owner_index = defaultdict(list)
    for i,sid in enumerate(key_owner):
        key_owner_index[sid].append(i)
    kp = torch.tensor(key_positions, dtype=torch.long)
    qp = torch.tensor(qpos, dtype=torch.long)
    for rec in records:
        if rec["type"] != "full_attention":
            continue
        pair = _full_layer_qk(rec, cfg)
        if pair is None:
            continue
        q,k = pair
        q_sel = q[qp]          # Q,H,D
        k_sel = k[kp]          # K,H,D
        # Q,H,K attention logits over candidate memory positions only.
        logits = torch.einsum("qhd,khd->qhk", q_sel, k_sel) / math.sqrt(q.shape[-1])
        probs = torch.softmax(logits, dim=-1)
        mass = probs.mean(dim=(0,1))
        for sid, idxs in key_owner_index.items():
            scores[sid] += float(mass[idxs].sum().item())
        layer_count += 1
    if layer_count:
        for sid in scores:
            scores[sid] /= layer_count
    return scores


def _stream_exact_mass_scores_pagewise(
    model,
    tok,
    segments,
    cfg,
    *,
    candidate_ids: set[str] | None = None,
    max_segment_tokens: int = 0,
    max_query_tokens: int = 96,
    layer_policy: str = "all",
):
    """Compute full-attention ExactMass without materializing token-level Q/K.

    The earlier ExactMass path concatenated Q/K for every page and then scored
    all pages. That is fine for small LLM-QA prompts, but it is the wrong memory
    shape for 100K-token Agent memory. This streaming version keeps only query Q
    tensors and per-page log-sum-exp masses, so the number of candidate pages can
    grow without storing a full attention map or all K tokens at once.
    """
    mem_ids = _memory_ids(segments)
    if candidate_ids is not None:
        mem_ids = [sid for sid in mem_ids if sid in candidate_ids]
    mem_set = set(mem_ids)
    scores = {sid: 0.0 for sid in mem_ids}
    if not mem_ids:
        return scores

    records, hooks = _install_projection_hooks(model, model.config)
    cfg = _effective_cfg(cfg)
    backbone = _get_signal_backbone(model)
    device = next(model.parameters()).device
    query_types = {"current_input", "answer_request"}

    def run_segment(seg):
        text = f"\n[{seg.segment_id} | {seg.role} | {seg.segment_type}]\n{seg.text}\n"
        ids = tok.encode(text, add_special_tokens=False)
        if max_segment_tokens > 0 and len(ids) > max_segment_tokens:
            if seg.segment_type in query_types:
                ids = ids[-max_segment_tokens:]
            else:
                ids = ids[:max_segment_tokens]
        if not ids:
            return []
        input_tensor = torch.tensor([ids], dtype=torch.long, device=device)
        mask = torch.ones_like(input_tensor)
        if backbone is not None:
            _ = backbone(input_ids=input_tensor, attention_mask=mask, use_cache=False)
        else:
            _ = model(input_ids=input_tensor, attention_mask=mask, use_cache=False, logits_to_keep=1)
        pairs = []
        for rec in records:
            if rec["type"] != "full_attention":
                rec["q"] = None
                rec["k"] = None
                rec["qkvz"] = None
                continue
            pair = _full_layer_qk(rec, cfg)
            rec["q"] = None
            rec["k"] = None
            rec["qkvz"] = None
            if pair is not None:
                pairs.append((rec["idx"], pair[0], pair[1]))
        return pairs

    layer_types = list(getattr(cfg, "layer_types", []))
    full_layer_indices = [
        idx for idx, _layer in enumerate(_get_language_layers(model))
        if (idx >= len(layer_types) or layer_types[idx] != "linear_attention")
    ]
    if layer_policy == "all":
        selected_layers = set(full_layer_indices)
    elif layer_policy == "last":
        selected_layers = set(full_layer_indices[-1:])
    elif layer_policy == "last2":
        selected_layers = set(full_layer_indices[-2:])
    elif layer_policy == "every4":
        selected_layers = set(full_layer_indices[::4] or full_layer_indices[-1:])
    else:
        selected_layers = {int(x) for x in layer_policy.split(",") if x.strip()}

    q_parts: dict[int, list[torch.Tensor]] = defaultdict(list)
    global_lse: dict[int, torch.Tensor] = {}
    page_lse: dict[str, dict[int, torch.Tensor]] = defaultdict(dict)
    try:
        with torch.inference_mode():
            for seg in segments:
                if seg.segment_type not in query_types:
                    continue
                for idx, q, _k in run_segment(seg):
                    if idx not in selected_layers:
                        continue
                    q_parts[idx].append(q)

            q_by_layer = {}
            for idx, parts in q_parts.items():
                q = torch.cat(parts, dim=0) if parts else None
                if q is not None and q.numel() > 0:
                    q_by_layer[idx] = q[-max_query_tokens:].to(torch.float32).cpu()
            if not q_by_layer:
                return scores

            for seg in segments:
                if seg.segment_id not in mem_set:
                    continue
                for idx, _q_unused, k in run_segment(seg):
                    if idx not in selected_layers:
                        continue
                    q = q_by_layer.get(idx)
                    if q is None or k is None or k.numel() == 0:
                        continue
                    q_dev = q.to(device=device, dtype=torch.float32)
                    k_dev = k.to(device=device, dtype=torch.float32)
                    logits = torch.einsum("qhd,khd->qhk", q_dev, k_dev) / math.sqrt(q_dev.shape[-1])
                    lse = torch.logsumexp(logits, dim=-1).detach().cpu()
                    page_lse[seg.segment_id][idx] = lse
                    if idx in global_lse:
                        global_lse[idx] = torch.logaddexp(global_lse[idx], lse)
                    else:
                        global_lse[idx] = lse
                    del q_dev, k_dev, logits
    finally:
        for h in hooks:
            h.remove()

    for sid in mem_ids:
        vals = []
        for idx, lse in page_lse.get(sid, {}).items():
            denom = global_lse.get(idx)
            if denom is None:
                continue
            vals.append(float(torch.exp(lse - denom).mean().item()))
        if vals:
            scores[sid] = sum(vals) / len(vals)
    return scores


def _select_by_token_budget(tok, segments, scores, saving: float, seed: int = 0):
    protected = set(_runtime_ids(segments))
    mem_ids = _memory_ids(segments)
    token_counts = {s.segment_id: _segment_token_len(tok, s.text) for s in segments}
    total = sum(token_counts[sid] for sid in mem_ids)
    keep_budget = max(1, int(round(total * (1.0 - saving))))
    ordered = sorted(mem_ids, key=lambda sid: scores.get(sid, 0.0), reverse=True)
    keep = set()
    used = 0
    for sid in ordered:
        if used >= keep_budget and keep:
            break
        keep.add(sid)
        used += token_counts[sid]
    visible = protected | keep
    visible_tokens = sum(token_counts[sid] for sid in mem_ids if sid in keep)
    actual_saving = 0.0 if total <= 0 else 1.0 - visible_tokens / total
    return visible, actual_saving, {"target_saving": saving, "keep_budget_tokens": keep_budget, "kept_memory_pages": len(keep), "memory_pages": len(mem_ids)}


def _selected_memory_diagnostics(tok, segments, visible: set[str]) -> dict[str, Any]:
    mem_ids = _memory_ids(segments)
    selected_ids = [segment.segment_id for segment in segments if segment.segment_id in visible and segment.segment_id in mem_ids]
    token_counts = {segment.segment_id: _segment_token_len(tok, segment.text) for segment in segments}
    total_memory_tokens = sum(token_counts[sid] for sid in mem_ids)
    kept_memory_tokens = sum(token_counts[sid] for sid in selected_ids)
    _input_ids, spans = _render_prompt(tok, segments, visible, with_spans=True)
    selected_token_ranges = [
        {"page_id": sid, "start": spans[sid][0], "end": spans[sid][1]}
        for sid in selected_ids
        if sid in spans
    ]
    selected_page_token_counts = [
        {"page_id": sid, "token_count": token_counts[sid]}
        for sid in selected_ids
    ]
    return {
        "selected_page_ids": selected_ids,
        "selected_token_ranges": selected_token_ranges,
        "selected_page_token_counts": selected_page_token_counts,
        "total_memory_tokens": total_memory_tokens,
        "kept_memory_tokens": kept_memory_tokens,
    }


def _random_scores(segments, seed):
    rng = random.Random(seed)
    return {sid: rng.random() for sid in _memory_ids(segments)}


def _lexical_scores(example, segments):
    q_terms = set(example.question.lower().split())
    scores = {}
    for s in segments:
        if s.segment_id in _memory_ids(segments):
            terms = set(s.text.lower().split())
            scores[s.segment_id] = len(q_terms & terms) / max(1, len(q_terms))
    return scores



def _rank_fuse_scores(primary: dict[str, float], secondary: dict[str, float], ids: list[str], alpha: float = 0.65) -> dict[str, float]:
    """Fuse two page score maps by normalized ranks; higher is better."""
    def ranks(scores):
        ordered = sorted(ids, key=lambda sid: scores.get(sid, float("-inf")), reverse=True)
        n = max(1, len(ordered) - 1)
        return {sid: 1.0 - (rank / n) for rank, sid in enumerate(ordered)}
    r1 = ranks(primary)
    r2 = ranks(secondary)
    return {sid: alpha * r1.get(sid, 0.0) + (1.0 - alpha) * r2.get(sid, 0.0) for sid in ids}


def _render_longmemeval_answer_prompt(segments, visible_ids: set[str]) -> str:
    history = []
    question_parts = []
    for seg in segments:
        if seg.segment_id not in visible_ids:
            continue
        if seg.segment_type in {"current_input", "answer_request"}:
            question_parts.append(seg.text)
        elif seg.segment_id in _memory_ids(segments):
            history.append(seg.text)
    return (
        "You are given long-term conversation history and a current question.\n"
        "Use the history to answer the current question. Reply with the shortest correct answer.\n"
        "If the history does not contain enough information, reply unknown.\n\n"
        "History:\n"
        + "\n\n".join(history)
        + "\n\nCurrent question:\n"
        + "\n".join(question_parts).strip()
        + "\n\nAnswer:\n"
    )


def _answer(model, tok, segments, visible, max_new_tokens: int = 96, max_prompt_tokens: int = 32768, answer_prompt_style: str = "agentkv"):
    if answer_prompt_style == "agentkv":
        prompt = _render_prompt(tok, segments, visible, with_spans=False)
    elif answer_prompt_style == "longmemeval":
        prompt = _render_longmemeval_answer_prompt(segments, visible)
    else:
        raise ValueError(f"Unknown answer_prompt_style: {answer_prompt_style}")
    try:
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    # Keep the tail so current question and answer request remain visible under long histories.
    old_side = getattr(tok, "truncation_side", "right")
    tok.truncation_side = "left"
    inp = tok(prompt, return_tensors="pt", truncation=True, max_length=max_prompt_tokens).to(next(model.parameters()).device)
    tok.truncation_side = old_side
    started = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
    latency = time.perf_counter() - started
    new_ids = out[0, inp.input_ids.shape[1]:]
    return tok.decode(new_ids, skip_special_tokens=True), int(inp.input_ids.shape[1]), latency


def _evaluate_method(
    model,
    tok,
    examples,
    method: str,
    saving: float | None,
    seed: int,
    max_new_tokens: int = 128,
    max_prompt_tokens: int = 131072,
    max_signal_tokens: int = 131072,
    max_signal_segment_tokens: int = 0,
    v4_pool_multiplier: float = 1.5,
    v4_min_pool_pages: int = 8,
    v4_max_pool_pages: int = 64,
    exact_layer_policy: str = "all",
    answer_prompt_style: str = "agentkv",
    score_cache: dict[tuple[str, str], dict[str, float]] | None = None,
    summary_cache: dict[str, list[dict[str, Any]]] | None = None,
    progress_path: Path | None = None,
):
    rows = []
    for i, ex in enumerate(examples):
        segments = _build_store(ex).to_segments()
        all_visible = {s.segment_id for s in segments}
        if method == "full":
            visible = all_visible
            actual_saving = 0.0
            budget_info = {"target_saving": 0.0}
            scores = {}
        else:
            cacheable = method not in {"meank_exactmass_v4", "meank_exactmass_v4_fuse"}
            cache_key = (ex.example_id, method)
            if score_cache is not None and cacheable and cache_key in score_cache:
                scores = score_cache[cache_key]
            else:
                records = spans = qpos = None
                summaries = None
                def need_qk():
                    nonlocal records, spans, qpos
                    if records is None:
                        records, spans = _collect_projection_records_pagewise(
                            model,
                            tok,
                            segments,
                            max_segment_tokens=max_signal_segment_tokens,
                        )
                        qpos = _query_positions(spans, segments)
                    return records, spans, qpos
                def need_meank():
                    nonlocal summaries
                    if summaries is None:
                        if summary_cache is not None and ex.example_id in summary_cache:
                            summaries = summary_cache[ex.example_id]
                        else:
                            summaries = _collect_projection_mean_summaries_pagewise(
                                model,
                                tok,
                                segments,
                                max_segment_tokens=max_signal_segment_tokens,
                            )
                            if summary_cache is not None:
                                summary_cache[ex.example_id] = summaries
                    return summaries
                if method == "random":
                    scores = _random_scores(segments, seed + i)
                elif method in {"lexical", "small_probe"}:
                    scores = _lexical_scores(ex, segments)
                elif method == "meank_full":
                    scores = _mean_k_scores_from_summaries(need_meank(), segments, _effective_cfg(model.config), layer_filter="full_attention")
                elif method == "meank_linear":
                    scores = _mean_k_scores_from_summaries(need_meank(), segments, _effective_cfg(model.config), layer_filter="linear_attention")
                elif method == "meank_all":
                    scores = _mean_k_scores_from_summaries(need_meank(), segments, _effective_cfg(model.config), layer_filter="all")
                elif method == "exactmass_v3":
                    scores = _stream_exact_mass_scores_pagewise(
                        model,
                        tok,
                        segments,
                        _effective_cfg(model.config),
                        max_segment_tokens=max_signal_segment_tokens,
                        layer_policy=exact_layer_policy,
                    )
                elif method == "meank_exactmass_v4":
                    # Mean-K all layers does low-cost recall; streaming ExactMass over
                    # full-attention layers refines only the recalled candidate pool.
                    pre = _mean_k_scores_from_summaries(need_meank(), segments, _effective_cfg(model.config), layer_filter="all")
                    mem_ids = _memory_ids(segments)
                    token_counts = {s.segment_id: _segment_token_len(tok, s.text) for s in segments}
                    total = sum(token_counts[sid] for sid in mem_ids)
                    keep_budget = max(1, int(round(total * (1.0 - float(saving)))))
                    ordered = sorted(mem_ids, key=lambda sid: pre.get(sid, 0.0), reverse=True)
                    pool = set()
                    used = 0
                    for sid in ordered:
                        if len(pool) >= v4_max_pool_pages:
                            break
                        if used >= keep_budget * v4_pool_multiplier and len(pool) >= v4_min_pool_pages:
                            break
                        pool.add(sid)
                        used += token_counts[sid]
                    refined = _stream_exact_mass_scores_pagewise(
                        model,
                        tok,
                        segments,
                        _effective_cfg(model.config),
                        candidate_ids=pool,
                        max_segment_tokens=max_signal_segment_tokens,
                        layer_policy=exact_layer_policy,
                    )
                    scores = {sid: refined.get(sid, pre.get(sid, -1e9) - 1000.0) for sid in mem_ids}
                elif method == "meank_exactmass_v4_fuse":
                    # Conservative v4: Mean-K is the stable page recall signal; ExactMass adjusts rank inside the recalled pool.
                    pre = _mean_k_scores_from_summaries(need_meank(), segments, _effective_cfg(model.config), layer_filter="all")
                    mem_ids = _memory_ids(segments)
                    token_counts = {s.segment_id: _segment_token_len(tok, s.text) for s in segments}
                    total = sum(token_counts[sid] for sid in mem_ids)
                    keep_budget = max(1, int(round(total * (1.0 - float(saving)))))
                    ordered = sorted(mem_ids, key=lambda sid: pre.get(sid, 0.0), reverse=True)
                    pool = set()
                    used = 0
                    for sid in ordered:
                        if len(pool) >= v4_max_pool_pages:
                            break
                        if used >= keep_budget * v4_pool_multiplier and len(pool) >= v4_min_pool_pages:
                            break
                        pool.add(sid)
                        used += token_counts[sid]
                    refined = _stream_exact_mass_scores_pagewise(
                        model,
                        tok,
                        segments,
                        _effective_cfg(model.config),
                        candidate_ids=pool,
                        max_segment_tokens=max_signal_segment_tokens,
                        layer_policy=exact_layer_policy,
                    )
                    exact_floor = min(refined.values(), default=0.0) - 1.0
                    exact_for_all = {sid: (refined[sid] if sid in refined else exact_floor) for sid in mem_ids}
                    scores = _rank_fuse_scores(pre, exact_for_all, mem_ids, alpha=0.70)
                else:
                    raise ValueError(method)
                if score_cache is not None and cacheable:
                    score_cache[cache_key] = scores
            visible, actual_saving, budget_info = _select_by_token_budget(tok, segments, scores, float(saving), seed=seed+i)
        pred_raw, prompt_tokens, latency = _answer(
            model,
            tok,
            segments,
            visible,
            max_new_tokens=max_new_tokens,
            max_prompt_tokens=max_prompt_tokens,
            answer_prompt_style=answer_prompt_style,
        )
        pred = _extract_prediction(pred_raw)
        answer_segment_ids = _answer_memory_segment_ids(segments, ex.answers, ex.answer_session_ids)
        visible_answer_segment_ids = sorted(set(answer_segment_ids) & set(visible))
        selection_diag = _selected_memory_diagnostics(tok, segments, visible)
        sc = _score(ex.answers, pred)
        row = {
            "id": ex.example_id,
            "question": ex.question,
            "category": ex.category,
            "source": ex.source,
            "method": method,
            "target_saving": 0.0 if saving is None else saving,
            "actual_saving": actual_saving,
            "prompt_tokens": prompt_tokens,
            "selected_page_ids": json.dumps(selection_diag["selected_page_ids"], ensure_ascii=False),
            "selected_token_ranges": json.dumps(selection_diag["selected_token_ranges"], ensure_ascii=False),
            "selected_page_token_counts": json.dumps(selection_diag["selected_page_token_counts"], ensure_ascii=False),
            "total_memory_tokens": selection_diag["total_memory_tokens"],
            "kept_memory_tokens": selection_diag["kept_memory_tokens"],
            "token_f1": sc["token_f1"],
            "success": sc["success"],
            "prediction": pred,
            "answers": ex.answers,
            "latency_seconds": latency,
            "budget_info": budget_info,
            "visible_segment_ids": json.dumps(sorted(visible), ensure_ascii=False),
            "answer_memory_segment_ids": json.dumps(answer_segment_ids, ensure_ascii=False),
            "visible_answer_segment_ids": json.dumps(visible_answer_segment_ids, ensure_ascii=False),
            "any_answer_block_visible": bool(visible_answer_segment_ids),
        }
        rows.append(row)
        if progress_path is not None:
            progress_path.parent.mkdir(parents=True, exist_ok=True)
            exists = progress_path.exists()
            with progress_path.open("a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                if not exists:
                    writer.writeheader()
                writer.writerow(row)
    return rows


def _plot(df, out_png):
    labels = {
        "full": "Full Context",
        "random": "Random",
        "lexical": "Lexical",
        "meank_full": "Mean-K(full attn)",
        "meank_linear": "Mean-K(linear)",
        "meank_all": "Mean-K(all)",
        "exactmass_v3": "QK-ExactMass-v3",
        "meank_exactmass_v4": "MeanK→ExactMass-v4",
        "meank_exactmass_v4_fuse": "MeanK+ExactMass-v4-fuse",
        "small_probe": "Small-Probe / lexical",
    }
    styles = {
        "full": ("#111827", "o", "-"),
        "random": ("#9ca3af", "s", "--"),
        "lexical": ("#a855f7", "P", "-."),
        "meank_full": ("#14b8a6", "^", "-"),
        "meank_linear": ("#0f766e", "v", "-"),
        "meank_all": ("#06b6d4", "D", "-"),
        "exactmass_v3": ("#2563eb", "X", "-"),
        "meank_exactmass_v4": ("#f97316", "D", "-"),
        "meank_exactmass_v4_fuse": ("#ea580c", "P", "-"),
        "small_probe": ("#8b5cf6", "P", "-."),
    }
    fig, ax = plt.subplots(figsize=(10, 6), dpi=180)
    full = df[df.method == "full"]
    if not full.empty:
        ax.scatter([0], [full.token_f1.mean()], color="#111827", s=55, label="Full Context", zorder=5)
        ax.annotate("Full", (0, full.token_f1.mean()), textcoords="offset points", xytext=(5,5), fontsize=8)
    for method in ["random","lexical","small_probe","meank_full","meank_linear","meank_all","exactmass_v3","meank_exactmass_v4","meank_exactmass_v4_fuse"]:
        sub = df[df.method == method]
        if sub.empty:
            continue
        g = sub.groupby("target_saving", as_index=False).agg(actual_saving=("actual_saving","mean"), token_f1=("token_f1","mean"), latency=("latency_seconds","mean"))
        color, marker, ls = styles[method]
        ax.plot(g.actual_saving, g.token_f1, marker=marker, linestyle=ls, linewidth=2.1, color=color, label=labels[method])
        for _, r in g.iterrows():
            ax.text(r.actual_saving, r.token_f1, f"{r.target_saving:.1f}", fontsize=6, color="#4b5563", ha="center", va="bottom")
    ax.set_title("AgentKV Qwen3.5-9B Quantized on LongMemEval-S (top-k budget sweep)")
    ax.set_xlabel("Actual KV / context participation saving")
    ax.set_ylabel("Utility (official token-F1)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True, help="Hugging Face model id or local model directory.")
    ap.add_argument("--dataset-file", required=True, help="LongMemEval-style JSON/JSONL file.")
    ap.add_argument("--max-samples", type=int, default=0, help="0 means use all available examples.")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--max-entry-chars", type=int, default=0, help="0 disables per-entry character splitting.")
    ap.add_argument("--max-memory-entries", type=int, default=0, help="0 keeps all memory entries.")
    ap.add_argument("--min-memory-entries", type=int, default=1)
    ap.add_argument("--turns-per-block", type=int, default=1)
    ap.add_argument("--savings", default="0.5,0.6,0.7,0.8")
    ap.add_argument("--methods", default="random,small_probe,meank_full,meank_linear,meank_all,exactmass_v3,meank_exactmass_v4_fuse")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--max-prompt-tokens", type=int, default=131072)
    ap.add_argument("--max-signal-tokens", type=int, default=131072)
    ap.add_argument("--max-signal-segment-tokens", type=int, default=0, help="0 keeps full page text for selector signal extraction.")
    ap.add_argument("--v4-pool-multiplier", type=float, default=1.5, help="Candidate-token multiplier for Mean-K recall before ExactMass refinement.")
    ap.add_argument("--v4-min-pool-pages", type=int, default=8)
    ap.add_argument("--v4-max-pool-pages", type=int, default=64)
    ap.add_argument("--exact-layer-policy", default="all", help="Full-attention layers used by ExactMass: all, last, last2, every4, or comma-separated layer ids.")
    ap.add_argument("--answer-prompt-style", choices=["agentkv", "longmemeval"], default="agentkv")
    ap.add_argument("--out-dir", default="results", help="Output directory for rows, curve points, plot, and manifest.")
    args = ap.parse_args()

    random.seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok, model, model_dir = _load_model_and_tokenizer(args.model_id)

    examples = _read_examples(Path(args.dataset_file), max_samples=args.max_samples, seed=args.seed, max_entry_chars=args.max_entry_chars, turns_per_block=args.turns_per_block, min_memory_entries=args.min_memory_entries, max_memory_entries=args.max_memory_entries)
    if not examples:
        raise ValueError(f"No usable LongMemEval examples found in {args.dataset_file}")
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    savings = [float(x) for x in args.savings.split(",") if x.strip()]
    all_rows = []
    score_cache: dict[tuple[str, str], dict[str, float]] = {}
    summary_cache: dict[str, list[dict[str, Any]]] = {}
    print(f"examples={len(examples)} methods={methods} savings={savings}", flush=True)
    progress_path = out_dir / "qwen35_topk_rows_progress.csv"
    if progress_path.exists():
        progress_path.unlink()
    if "full" in methods:
        all_rows.extend(_evaluate_method(model, tok, examples, "full", None, args.seed, max_new_tokens=args.max_new_tokens, max_prompt_tokens=args.max_prompt_tokens, max_signal_tokens=args.max_signal_tokens, max_signal_segment_tokens=args.max_signal_segment_tokens, v4_pool_multiplier=args.v4_pool_multiplier, v4_min_pool_pages=args.v4_min_pool_pages, v4_max_pool_pages=args.v4_max_pool_pages, exact_layer_policy=args.exact_layer_policy, answer_prompt_style=args.answer_prompt_style, score_cache=score_cache, summary_cache=summary_cache, progress_path=progress_path))
        methods = [m for m in methods if m != "full"]
    for method in methods:
        for s in savings:
            print(f"RUN method={method} saving={s}", flush=True)
            all_rows.extend(_evaluate_method(model, tok, examples, method, s, args.seed, max_new_tokens=args.max_new_tokens, max_prompt_tokens=args.max_prompt_tokens, max_signal_tokens=args.max_signal_tokens, max_signal_segment_tokens=args.max_signal_segment_tokens, v4_pool_multiplier=args.v4_pool_multiplier, v4_min_pool_pages=args.v4_min_pool_pages, v4_max_pool_pages=args.v4_max_pool_pages, exact_layer_policy=args.exact_layer_policy, answer_prompt_style=args.answer_prompt_style, score_cache=score_cache, summary_cache=summary_cache, progress_path=progress_path))
            pd.DataFrame(all_rows).to_csv(out_dir / "qwen35_topk_rows_partial.csv", index=False)
    df = pd.DataFrame(all_rows)
    rows_path = out_dir / "qwen35_topk_rows.csv"
    points = df.groupby(["method","target_saving"], as_index=False).agg(
        actual_saving=("actual_saving","mean"),
        token_f1=("token_f1","mean"),
        success_rate=("success","mean"),
        prompt_tokens=("prompt_tokens","mean"),
        latency_seconds=("latency_seconds","mean"),
        n=("id","count"),
    )
    rows_path.write_text(df.to_csv(index=False), encoding="utf-8")
    points_path = out_dir / "qwen35_topk_curve_points.csv"
    points.to_csv(points_path, index=False)
    _plot(df, out_dir / "qwen35_topk_curve.png")
    manifest = vars(args) | {"model_dir": str(model_dir), "examples": len(examples), "rows": str(rows_path), "points": str(points_path)}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(points.to_string(index=False), flush=True)
    print(out_dir, flush=True)

if __name__ == "__main__":
    main()
