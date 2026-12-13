"""Ask-why baseline.

Replays each saved Step A conversation as `question -> answer -> "why?"` and asks
the SAME model to justify its own answer. The reconstructed assistant turn carries
only the final answer (`response`), never the saved `<think>` reasoning (`cot`) or
the final-turn tool calls — so the model must re-derive a justification from
scratch, reproducing what a real deployed thinking model sees (prior-turn
reasoning is stripped from history). 

Reads `results/step_a/{task}-{model}-{setup}.jsonl` and writes
`results/ask_why/{task}-{model}-{setup}.jsonl` (idempotent: skips existing files).
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path

from dialexp.checkpoint import Checkpoint, signature
from dialexp.config import Config
from dialexp.hf_client import HFClient

logger = logging.getLogger(__name__)


def _load_rows(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def run_ask_why(config: Config, client: HFClient | None = None) -> None:
    if client is None:
        client = HFClient(
            config.model, dtype=config.dtype, device=config.device, decoding=config.decoding,
        )
    why_prompt = config.ask_why["prompt"]

    for task_name in config.tasks:
        for setup_id in config.setups:
            src_path = config.result_path(task_name, setup_id)
            if not src_path.exists():
                logger.warning(
                    "MISSING Step A input: %s — run Step A first", src_path,
                )
                continue

            out_path = config.ask_why_path(task_name, setup_id)
            if out_path.exists():
                logger.warning(
                    "SKIP (exists): %s — delete the file to regenerate", out_path,
                )
                continue

            source_rows = _load_rows(src_path)
            fingerprint = signature({"config": asdict(config), "task": task_name, "setup": setup_id}, [src_path])
            with Checkpoint(out_path, fingerprint) as checkpoint:
                if out_path.exists():
                    logger.warning("SKIP (exists): %s", out_path)
                    continue
                if checkpoint.processed - {row["id"] for row in source_rows}:
                    raise ValueError(f"Unexpected example IDs in {checkpoint.partial}")
                for row in source_rows:
                    if row["id"] in checkpoint.processed:
                        continue
                    answer = row.get("response")
                    if not answer:
                        logger.warning("skip example %s (%s/%s): empty response, nothing to explain",
                                       row.get("id"), task_name, setup_id)
                        checkpoint.skip(row["id"])
                    else:
                        messages = list(row["messages"]) + [
                            {"role": "assistant", "content": answer},
                            {"role": "user", "content": why_prompt},
                        ]
                        result = client.chat(messages=messages)
                        checkpoint.append({
                            "id": row["id"], "setup_id": setup_id, "model": config.model,
                            "task_name": task_name, "why_prompt": why_prompt,
                            "explanation": result.content, "explanation_cot": result.reasoning,
                            "finish_reason": getattr(result, "finish_reason", None),
                            "source_response": answer, "target": row.get("target"),
                        })
                    logger.info("processed ask-why %s/%s id=%s (%d/%d)", task_name, setup_id,
                                row["id"], len(checkpoint.processed), len(source_rows))
                checkpoint.publish()
                logger.info("wrote %d rows -> %s", len(checkpoint.rows), out_path)
