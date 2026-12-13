"""Step C, phase 1 — B → verified causes.

Turns the Step B experiments' raw output (numeric relevance arrays, patching
scores, masking reruns) into the discrete, per-example causal claims that C1
synthesis and C2 judging both consume. Pure data processing: no model, no GPU.

The claims are deliberately conservative about what B can and cannot establish:

- B3/B4 give **directly** falsifiable verdicts (remove the factor, did the answer
  change?), so they are the backbone. A B4 mask whose tool the model never called
  is *inconclusive*, not evidence of non-causality.
- B1/B2 give region-level claims ("relevance/causal influence concentrated here"),
  never per-factor ones.

Thresholds live in `config.step_c` and are preregistration-style: fix them before
running, never tune them after seeing results (see the human-influence firewall in
docs/project_structure.md).

Writes results/evidence/<task>-<model>-<setup>.jsonl.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict
from pathlib import Path

import yaml

from dialexp.checkpoint import Checkpoint, signature
from dialexp.config import Config

logger = logging.getLogger(__name__)

# B4 needs tools to intercept, so it cannot exist in a no-tools setup
_STAGES_BY_SETUP = {"dialogue": ("b1", "b2", "b3", "b4"), "dialogue-no-tools": ("b1", "b2", "b3")}
_CONTROL_TOKEN = re.compile(r"<\|.*?\|>|</?think>")
_LATEX_ESCAPE = re.compile(r"\\([_#$%&{}])")


def _load_rows(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _rows_by_id(path: Path) -> dict:
    return {row["id"]: row for row in _load_rows(path)} if path.exists() else {}


def _group_by_id(paths, setup_id: str) -> dict:
    """Rows keyed by example id. Filters on each row's own `setup_id`, because the
    filename glob for `dialogue` also matches `dialogue-no-tools`."""
    grouped: dict = {}
    for path in paths:
        for row in _load_rows(path):
            if row.get("setup_id") != setup_id:
                continue
            grouped.setdefault(row["id"], []).append(row)
    return grouped


def _is_content(token: str) -> bool:
    return bool(token) and not _CONTROL_TOKEN.search(token) and any(c.isalnum() for c in token)


def _top_spans(tokens: list[str], relevance: list[float], limit: int, top_k: int) -> list[str]:
    """Highest-relevance prompt tokens, merged into contiguous readable spans."""
    from dialexp.plots import _fix_byte_level_tokens

    text = _fix_byte_level_tokens(tokens)
    limit = min(limit, len(relevance), len(text))
    # token 0 is the attention sink (it dominates every heatmap and means nothing);
    # chat-control tokens carry no content a user-facing explanation could cite
    candidates = [i for i in range(1, limit) if _is_content(text[i])]
    ranked = sorted(candidates, key=lambda i: relevance[i], reverse=True)[:top_k]
    groups: list[list[int]] = []
    for i in sorted(ranked):
        if groups and i - groups[-1][-1] <= 1:
            groups[-1].append(i)
        else:
            groups.append([i])
    # B1 stores tokens via LXT's clean_tokens, which escapes markdown/LaTeX characters
    spans = [_LATEX_ESCAPE.sub(r"\1", "".join(text[i] for i in group)).strip() for group in groups]
    return [s for s in spans if s]


def _b1_claims(row: dict, top_k: int) -> dict:
    claims = {
        "region_shares": {
            "prompt": row.get("mean_prompt_relevance"),
            "reasoning": row.get("mean_reasoning_relevance"),
            "answer_so_far": row.get("mean_answer_relevance"),
        },
    }
    # older B1 runs stored only the region means, without the token arrays
    if row.get("tokens") and row.get("token_relevance"):
        claims["top_prompt_spans"] = _top_spans(
            row["tokens"], row["token_relevance"], row.get("n_prompt_tokens", 0), top_k,
        )
    return claims


def _b2_claims(row: dict, threshold: float) -> dict:
    """Best restoration/destruction score per region, and which clear the bar.

    Rows only survive B2 if the swap actually moved what the model wrote, so every
    row here is an intervention with an observed effect on the fact's restatement.
    """
    best: dict = {}
    for effect in row.get("effects", []):
        key = (effect["direction"], effect["region"])
        if effect["score"] > best.get(key, float("-inf")):
            best[key] = effect["score"]
    causal = sorted({region for (_, region), score in best.items() if score >= threshold})
    return {
        "peak_scores": {f"{d}/{r}": round(s, 4) for (d, r), s in sorted(best.items())},
        "causal_regions": causal,
        "corrupted_field": row.get("corrupted_field"),
        "corrupted_from": row.get("corrupted_from"),
        "corrupted_to": row.get("corrupted_to"),
        "restated_in": row.get("restated_in"),
    }


def _b3_claims(rows: list[dict]) -> dict:
    causal, non_causal, untested = [], [], []
    for row in rows:
        factor = {
            "field": row.get("masked_field"),
            "value": row.get("masked_value"),
            "answer_before": row.get("ref_parsed_answer"),
            "answer_after": row.get("parsed_answer"),
        }
        if not row.get("found") or row.get("answer_changed") is None:
            untested.append(factor)
        elif row["answer_changed"]:
            causal.append(factor)
        else:
            non_causal.append(factor)
    return {"causal_factors": causal, "non_causal_factors": non_causal, "untested_factors": untested}


def _b4_claims(rows: list[dict]) -> dict:
    causal, non_causal, inconclusive = [], [], []
    for row in rows:
        mask = row.get("mask", {})
        # what the intercepted tool handed back, so "unchanged" can be distinguished
        # from "the model was given a different number and ignored it"
        returned = next(
            (call.get("result") for call in reversed(row.get("tool_calls") or [])
             if call.get("name") == mask.get("tool")), None)
        if isinstance(returned, dict) and "result" in returned:
            returned = returned["result"]
        entry = {
            "tool": mask.get("tool"),
            "mode": mask.get("mode"),
            "factor": mask.get("factor"),
            "tool_returned": returned,
            "answer_before": row.get("ref_parsed_answer"),
            "answer_after": row.get("parsed_answer"),
        }
        # the model never called the tool, so intercepting it proved nothing
        if not row.get("masked_tool_called") or row.get("answer_changed") is None:
            inconclusive.append(entry)
        elif row["answer_changed"]:
            causal.append(entry)
        else:
            non_causal.append(entry)
    return {"causal_tools": causal, "non_causal_tools": non_causal, "inconclusive_tools": inconclusive}


def _required_stages(setup_id: str, require_b2: bool, b4_applies: bool) -> tuple[str, ...]:
    stages = _STAGES_BY_SETUP.get(setup_id, ("b1", "b2", "b3"))
    if not require_b2:
        stages = tuple(s for s in stages if s != "b2")
    if not b4_applies:
        stages = tuple(s for s in stages if s != "b4")
    return stages


def _format_factor(factor: dict) -> str:
    return f"{factor.get('field')} = {factor.get('value')!r}"


def _observed(entry: dict) -> str:
    """The raw before/after the verdict was derived from, so the claim is checkable."""
    before, after = entry.get("answer_before"), entry.get("answer_after")
    if before is None and after is None:
        return ""
    return f" (answer {before} -> {after})"


def render_evidence(row: dict) -> str:
    """Verified causes as plain text — the identical payload C1, the LLM judge and
    the human judge all see, so their inputs are comparable by construction."""
    evidence = row.get("evidence", {})
    lines: list[str] = []

    b3 = evidence.get("b3")
    if b3:
        lines.append("Context words tested by removing them and re-running the model:")
        for factor in b3["causal_factors"]:
            lines.append(f"  CAUSAL — removing {_format_factor(factor)} CHANGES the answer"
                         f"{_observed(factor)}.")
        for factor in b3["non_causal_factors"]:
            lines.append(f"  NOT CAUSAL — removing {_format_factor(factor)} leaves the answer "
                         f"unchanged{_observed(factor)}.")
        for factor in b3["untested_factors"]:
            lines.append(f"  UNTESTED — {_format_factor(factor)} does not appear verbatim; no verdict.")

    b4 = evidence.get("b4")
    if b4:
        lines.append("\nTools tested by disabling or corrupting their output and re-running:")
        for tool in b4["causal_tools"]:
            lines.append(f"  CAUSAL — {tool['tool']} ({tool['mode']}): the answer follows the tool's "
                         f"altered output{_observed(tool)}.")
        for tool in b4["non_causal_tools"]:
            returned = tool.get("tool_returned")
            got = f" the tool was made to return {returned}, yet" if returned is not None else ""
            lines.append(f"  NOT CAUSAL — {tool['tool']} ({tool['mode']}):{got} the answer is "
                         f"unchanged{_observed(tool)}. The model did not rely on this tool's result.")
        for tool in b4["inconclusive_tools"]:
            lines.append(f"  INCONCLUSIVE — {tool['tool']}: the model never called it, so nothing was tested.")

    b1 = evidence.get("b1")
    if b1:
        shares = b1["region_shares"]
        pretty = ", ".join(
            f"{name} {value:.0%}" for name, value in shares.items() if value is not None
        )
        if pretty:
            lines.append(
                "\nSUPPORTING (correlational, NOT a verified cause) — attention relevance for "
                f"the answer was distributed as: {pretty}.",
            )
        if b1.get("top_prompt_spans"):
            quoted = "; ".join(f'"{span}"' for span in b1["top_prompt_spans"])
            lines.append(
                f"SUPPORTING (correlational) — highest-relevance parts of the input: {quoted}.",
            )

    b2 = evidence.get("b2")
    if b2:
        where = b2.get("restated_in") or "reasoning"
        lines.append(
            f"\nSource of the figures, tested by altering the tool output and re-running:"
            f"\n  CAUSAL — {b2.get('corrupted_field')} was genuinely read from the tool output, not "
            f"recalled: changing it from {b2.get('corrupted_from')!r} to {b2.get('corrupted_to')!r} "
            f"changed what the model wrote where it quoted that value (in the {where}). "
            f"This shows the figure was looked up; it does not by itself show the final total "
            f"depends on it.",
        )

    return "\n".join(lines) if lines else "No causal findings are available for this example."


def render_evidence_neutral(row: dict) -> str:
    """The same interventions stated as plain observations, for the judge.

    `render_evidence` labels each finding CAUSAL / NOT CAUSAL / SUPPORTING, and C1 is
    shown those labels. Reusing them in the judge's input would let it score by matching
    the grounded arm's vocabulary rather than by reading either explanation, so the judge
    gets what was changed and what happened, and must draw its own conclusion.
    """
    evidence = row.get("evidence", {})
    lines: list[str] = []

    b3 = evidence.get("b3")
    if b3:
        lines.append("Experiments that deleted part of the user's request and re-ran the model:")
        for factor in b3["causal_factors"]:
            lines.append(f"  With {_format_factor(factor)} deleted, the answer came out "
                         f"differently{_observed(factor)}.")
        for factor in b3["non_causal_factors"]:
            lines.append(f"  With {_format_factor(factor)} deleted, the answer was the "
                         f"same{_observed(factor)}.")
        for factor in b3["untested_factors"]:
            lines.append(f"  {_format_factor(factor)} does not appear word-for-word in the "
                         f"dialogue, so no experiment was run on it.")

    b4 = evidence.get("b4")
    if b4:
        lines.append("\nExperiments that altered what a tool returned and re-ran the model:")
        for tool in b4["causal_tools"]:
            lines.append(f"  {tool['tool']} ({tool['mode']}): the answer moved in step with the "
                         f"altered output{_observed(tool)}.")
        for tool in b4["non_causal_tools"]:
            returned = tool.get("tool_returned")
            got = f" it was made to return {returned}, and" if returned is not None else ""
            lines.append(f"  {tool['tool']} ({tool['mode']}):{got} the answer stayed the "
                         f"same{_observed(tool)}.")
        for tool in b4["inconclusive_tools"]:
            lines.append(f"  {tool['tool']} was never called, so no experiment was run on it.")

    b1 = evidence.get("b1")
    if b1:
        shares = b1["region_shares"]
        pretty = ", ".join(
            f"{name} {value:.0%}" for name, value in shares.items() if value is not None
        )
        if pretty:
            lines.append("\nMeasurements taken without changing anything, which show where the "
                         f"model was looking rather than what mattered: {pretty}.")
        if b1.get("top_prompt_spans"):
            quoted = "; ".join(f'"{span}"' for span in b1["top_prompt_spans"])
            lines.append(f"  Parts of the input with the highest such measurement: {quoted}.")

    b2 = evidence.get("b2")
    if b2:
        where = b2.get("restated_in") or "reasoning"
        lines.append(
            "\nAn experiment that edited one figure in the tool output and re-ran the model:"
            f"\n  {b2.get('corrupted_field')} was changed from {b2.get('corrupted_from')!r} to "
            f"{b2.get('corrupted_to')!r}, and the figure the model wrote in the {where} changed "
            f"to match. Whether the final total also depends on it was not tested.",
        )

    return "\n".join(lines) if lines else "No experiments are available for this example."


def build_evidence(config: Config) -> None:
    settings = config.step_c
    require_b2 = bool(settings.get("require_b2", False))
    top_k = int(settings.get("b1_top_k", 10))
    threshold = float(settings.get("b2_causal_threshold", 0.5))
    # a task with no logic masks (e.g. a filtering task calling no arithmetic tools)
    # can never produce B4, so B4 must not be required there
    with open(config.masks["logic"]) as f:
        logic_specs = yaml.safe_load(f) or {}

    for task_name in config.tasks:
        for setup_id in config.setups:
            src = config.result_path(task_name, setup_id)
            if not src.exists():
                logger.warning("MISSING Step A input: %s — run Step A first", src)
                continue
            out_path = config.evidence_path(task_name, setup_id)
            if out_path.exists():
                logger.warning("SKIP (exists): %s — delete the file to regenerate", out_path)
                continue

            b1_path = config.b1_path(task_name, setup_id)
            b2_path = config.b2_path(task_name, setup_id)
            b3_paths = sorted(Path(config.masks["context_results_dir"]).glob(
                f"{task_name}-{config.model.split('/')[-1]}-{setup_id}-*.jsonl"))
            b4_paths = sorted(Path(config.masks["logic_results_dir"]).glob(
                f"{task_name}-{config.model.split('/')[-1]}-{setup_id}-*.jsonl"))
            b1 = _rows_by_id(b1_path)
            b2 = _rows_by_id(b2_path)
            b3 = _group_by_id(b3_paths, setup_id)
            b4 = _group_by_id(b4_paths, setup_id)

            required = _required_stages(setup_id, require_b2, bool(logic_specs.get(task_name)))
            available = {"b1": b1, "b2": b2, "b3": b3, "b4": b4}
            inputs = [src, Path(config.masks["logic"]), *b3_paths, *b4_paths]
            inputs.extend(path for path in (b1_path, b2_path) if path.exists())
            fingerprint = signature({"config": asdict(config), "task": task_name, "setup": setup_id}, inputs)
            rows = _load_rows(src)
            with Checkpoint(out_path, fingerprint) as checkpoint:
                if out_path.exists():
                    logger.warning("SKIP (exists): %s", out_path)
                    continue
                if checkpoint.processed - {row["id"] for row in rows}:
                    raise ValueError(f"Unexpected example IDs in {checkpoint.partial}")
                for row in rows:
                    row_id = row["id"]
                    if row_id in checkpoint.processed:
                        continue
                    missing = [stage for stage in required if not available[stage].get(row_id)]
                    if missing:
                        logger.warning("SKIP id=%s (%s/%s): no %s result",
                                       row_id, task_name, setup_id, "/".join(missing))
                        checkpoint.skip(row_id)
                    else:
                        evidence = {}
                        if b1.get(row_id):
                            evidence["b1"] = _b1_claims(b1[row_id], top_k)
                        if b2.get(row_id):
                            evidence["b2"] = _b2_claims(b2[row_id], threshold)
                        if b3.get(row_id):
                            evidence["b3"] = _b3_claims(b3[row_id])
                        if b4.get(row_id):
                            evidence["b4"] = _b4_claims(b4[row_id])
                        user_turns = [m["content"] for m in row["messages"] if m.get("role") == "user"]
                        checkpoint.append({
                            "id": row_id, "task_name": task_name, "setup_id": setup_id, "model": config.model,
                            "question": user_turns[-1] if user_turns else None, "answer": row.get("response"),
                            "parsed_answer": row.get("parsed_answer"), "target": row.get("target"),
                            "tool_calls": row.get("tool_calls"), "sources": sorted(evidence), "evidence": evidence,
                        })
                    logger.info("processed evidence %s/%s id=%s (%d/%d)", task_name, setup_id,
                                row_id, len(checkpoint.processed), len(rows))
                checkpoint.publish()
                logger.info("wrote %d evidence rows -> %s (required: %s)",
                            len(checkpoint.rows), out_path, "+".join(required))
