"""Step C, phase 2 — grounded explanation synthesis.

Writes an explanation from the Step A trace **plus** the verified causes distilled
in `evidence.py`, instructed to cite only what the interventions established. This
is the experimental arm; the ask-why baseline is the control.

The two arms are built the same way on purpose: both replay the original Step A
conversation — same system prompt, same dialogue, same assistant answer — and both
end with the ask-why prompt verbatim. The findings arrive as an ordinary user turn
in that conversation rather than as a separate rulebook, so the only difference
between the arms is whether the causal evidence is present. An earlier version
replaced the system prompt with numbered rules; the model answered it as a task
specification, restating the rules instead of explaining (27 of 28 rows), and the
format constraints confounded any comparison with the free-form baseline.

The model is deliberately the *same* one used everywhere else in the pipeline. That
keeps model capability constant between the two arms, so any faithfulness gap is
attributable to the causal evidence rather than to a stronger explainer.

Reads results/evidence/<task>-<model>-<setup>.jsonl and the matching Step A rows;
writes results/explanations/<task>-<model>-<setup>.jsonl.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict

from dialexp.checkpoint import Checkpoint, signature
from dialexp.config import Config
from dialexp.evidence import render_evidence
from dialexp.hf_client import HFClient

logger = logging.getLogger(__name__)

_FINDINGS_TURN = (
    "One more thing before I ask — we ran controlled experiments on the answer you just "
    "gave, re-running it with parts of the input changed, to see what actually drove it. "
    "Here is what came back:\n\n{findings}\n\n"
    "Please rely only on what these results confirmed, and if something looks like it should "
    "have mattered but the results show it did not, say so plainly."
)
# without this the model writes to the experimenter, not the user: "as noted in your
# experiment", "**What Was Causal:**" — which also hands the judge a ready-made verdict.
# Rewording the evidence note as a terse directive did not reduce it being quoted back
# (5 of 39 either way), so the original wording is kept. Each variant names only what
# that arm was actually shown.
_AUDIENCE_NOTES = {
    "evidence": (" Answer as you would to me as a customer — I do not know any experiments "
                 "were run, so do not mention them."),
    "reasoning": (" Answer as you would to me as a customer — I have not seen that working, "
                  "so do not refer to it."),
}
_ACK = "Understood."

# control arm: the model's own Step A reasoning instead of the verified findings. Same
# shape, so the only difference from the grounded arm is what the injected turn contains.
# The trace is unverified and may itself be post-hoc, which is what makes it a fair test
# of whether the interventions buy anything a memory aid would not.
_REASONING_TURN = (
    "One more thing before I ask — here is the working you did at the time, before you "
    "wrote that answer:\n\n{reasoning}\n\n"
    "Please rely only on what that working actually shows."
)


def _findings_turn(row: dict, audience_note: bool) -> str:
    text = _FINDINGS_TURN.format(findings=render_evidence(row))
    return text + _AUDIENCE_NOTES["evidence"] if audience_note else text


def _reasoning_turn(base: dict, audience_note: bool) -> str:
    text = _REASONING_TURN.format(reasoning=(base.get("cot") or "").strip())
    return text + _AUDIENCE_NOTES["reasoning"] if audience_note else text


def _messages(base: dict, row: dict, question: str, audience_note: bool = True,
              source: str = "evidence") -> list[dict]:
    """`question` is the ask-why prompt verbatim and stays the final turn, so the arms
    differ only in the injected turn that precedes it."""
    injected = (_reasoning_turn(base, audience_note) if source == "reasoning"
                else _findings_turn(row, audience_note))
    return [
        *base["messages"],
        {"role": "assistant", "content": base.get("response") or row.get("answer") or ""},
        {"role": "user", "content": injected},
        {"role": "assistant", "content": _ACK},
        {"role": "user", "content": question},
    ]


def _rows_by_id(path) -> dict:
    with open(path) as f:
        return {json.loads(line)["id"]: json.loads(line) for line in f if line.strip()}


def run_c1(config: Config, client: HFClient | None = None) -> None:
    if client is None:
        client = HFClient(
            config.model, dtype=config.dtype, device=config.device, decoding=config.decoding,
        )
    question = config.ask_why["prompt"]
    audience_note = bool(config.step_c.get("c1_audience_note", True))
    source = config.step_c.get("c1_source", "evidence")

    for task_name in config.tasks:
        for setup_id in config.setups:
            src = config.evidence_path(task_name, setup_id)
            if not src.exists():
                logger.warning("MISSING evidence: %s — run the evidence phase first", src)
                continue
            step_a_path = config.result_path(task_name, setup_id)
            if not step_a_path.exists():
                logger.warning("MISSING Step A input: %s — the dialogue is replayed from it",
                               step_a_path)
                continue
            step_a = _rows_by_id(step_a_path)
            out_path = config.explanation_path(task_name, setup_id)
            if out_path.exists():
                logger.warning("SKIP (exists): %s — delete the file to regenerate", out_path)
                continue

            with open(src) as f:
                evidence_rows = [json.loads(line) for line in f if line.strip()]
            fingerprint = signature({"config": asdict(config), "task": task_name, "setup": setup_id},
                                    [src, step_a_path])
            with Checkpoint(out_path, fingerprint) as checkpoint:
                if out_path.exists():
                    logger.warning("SKIP (exists): %s", out_path)
                    continue
                if checkpoint.processed - {row["id"] for row in evidence_rows}:
                    raise ValueError(f"Unexpected example IDs in {checkpoint.partial}")
                logger.info("resuming %s: %d/%d examples processed", out_path,
                            len(checkpoint.processed), len(evidence_rows))
                for row in evidence_rows:
                    if row["id"] in checkpoint.processed:
                        continue
                    base = step_a.get(row["id"])
                    if base is None:
                        logger.warning("SKIP id=%s (%s/%s): no Step A row to replay",
                                       row["id"], task_name, setup_id)
                        checkpoint.skip(row["id"])
                        continue
                    if source == "reasoning" and not (base.get("cot") or "").strip():
                        logger.warning("SKIP id=%s (%s/%s): no saved reasoning to show",
                                       row["id"], task_name, setup_id)
                        checkpoint.skip(row["id"])
                        continue
                    logger.info("starting synthesis %s/%s id=%s (%d/%d processed)", task_name, setup_id,
                                row["id"], len(checkpoint.processed), len(evidence_rows))
                    messages = _messages(base, row, question, audience_note, source)
                    result = client.chat(messages=messages)
                    checkpoint.append({
                        "id": row["id"],
                        "task_name": task_name,
                        "setup_id": setup_id,
                        "model": config.model,
                        "sources": row.get("sources"),
                        "audience_note": audience_note,
                        "c1_source": source,
                        "explanation": result.content,
                        "explanation_cot": result.reasoning,
                        "finish_reason": getattr(result, "finish_reason", None),
                        "why_prompt": question,
                        "prompt": messages[-3]["content"],
                        "messages": messages,
                    })
                    logger.info("saved %s/%s id=%s (%d/%d)", task_name, setup_id, row["id"],
                                len(checkpoint.processed), len(evidence_rows))
                checkpoint.publish()
                logger.info("wrote %d grounded explanations -> %s", len(checkpoint.rows), out_path)
