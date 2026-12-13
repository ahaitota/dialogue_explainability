"""Core inference stage (Step A) and the project's single bridge to BOULDER's
inference primitives.

`run_step_a` generates the canonical `results/step_a/*.jsonl` that every later
stage consumes. This module is also the **one place** that imports from
`boulder.inference` and re-exports those helpers (`build_chat_messages`,
`get_prompt_templates`, `load_datasets`, `extract_targets`, `parse_results`), so
other stages (ask-why, parsing, the B3/B4 reruns) import them from
`dialexp.inference` rather than reaching into BOULDER directly — one swap point if
BOULDER's API changes.

Reuses BOULDER's prompt construction, tool handler and response-parser logic; the
model backend is the project's unified `HFClient` (the same engine every step
uses). The custom arithmetic tools are injected via `dialexp.tool_runtime`. The
frozen benchmark under `paths.benchmark_dir` is read-only and never regenerated.
"""
from __future__ import annotations

import logging
from dataclasses import asdict
from pathlib import Path

from boulder.inference import (
    build_chat_messages,
    extract_targets,
    get_prompt_templates,
    load_datasets,
    parse_results as parse_results,
)

from dialexp.checkpoint import Checkpoint, signature
from dialexp.config import Config
from dialexp.hf_client import HFClient, HFResponseParser
from dialexp.tool_runtime import build_tools_for_setup, load_dbs, make_runtime

logger = logging.getLogger(__name__)


def _select_examples(config: Config, examples: list[dict]) -> list[dict]:
    if config.subset == "dev":
        return examples[: config.dev_size]
    return examples


def run_step_a(config: Config, client: HFClient | None = None) -> None:
    if client is None:
        client = HFClient(
            config.model, dtype=config.dtype, device=config.device, decoding=config.decoding,
        )

    parser = None
    if config.parser.get("enabled"):
        parser_model = config.parser.get("model")
        parser_client = (
            client if not parser_model or parser_model == config.model
            else HFClient(parser_model, dtype=config.dtype, device=config.device, decoding=config.decoding)
        )
        parser = HFResponseParser(parser_client)

    results_dir = config.result_path(config.tasks[0], config.setups[0]).parent
    results_dir.mkdir(parents=True, exist_ok=True)

    selected_setups = get_prompt_templates(config.setups)

    for task_name in config.tasks:
        dataset = load_datasets([str(config.benchmark_path(task_name))])[0]
        answer_type = dataset["answer_type"]
        examples = _select_examples(config, dataset["examples"])
        dbs = load_dbs(task_name, config.paths["db_dir"])

        for setup_id, dialogue_template, _is_dialogue in selected_setups:
            out_path = config.result_path(task_name, setup_id)
            if out_path.exists():
                logger.warning(
                    "SKIP (exists): %s — delete the file to regenerate", out_path,
                )
                continue

            tools = build_tools_for_setup(
                setup_id, dbs, include_arithmetic=config.include_arithmetic_tools,
            )
            tool_schemas, tool_handler = make_runtime(tools)

            inputs = [config.benchmark_path(task_name)]
            inputs.extend(sorted(Path(config.paths["db_dir"]).glob("*.json")))
            inputs.extend(sorted(Path("boulder/boulder/prompt_templates").glob("*.jinja")))
            fingerprint = signature({"config": asdict(config), "task": task_name, "setup": setup_id}, inputs)
            with Checkpoint(out_path, fingerprint) as checkpoint:
                if out_path.exists():
                    logger.warning("SKIP (exists): %s", out_path)
                    continue
                example_ids = {example["id"] for example in examples}
                if set(checkpoint.rows) - example_ids:
                    raise ValueError(f"Unexpected example IDs in {checkpoint.partial}")
                logger.info("resuming %s: %d/%d examples saved", out_path, len(checkpoint.rows), len(examples))
                for example in examples:
                    if example["id"] in checkpoint.rows:
                        continue
                    _prompt, chat_messages, _is_dlg = build_chat_messages(
                        example, setup_id, dialogue_template, answer_type,
                    )
                    chat_kwargs = dict(messages=chat_messages)
                    if tool_schemas:
                        chat_kwargs.update(
                            tool_schemas=tool_schemas,
                            tool_handler=tool_handler,
                            max_tool_iterations=config.max_tool_iterations,
                        )
                    result = client.chat(**chat_kwargs)
                    targets, parser_enum = extract_targets(example, answer_type)
                    row = {
                        "id": example["id"],
                        "setup_id": setup_id,
                        "model": config.model,
                        "task_name": task_name,
                        "answer_type": answer_type,
                        "messages": chat_messages,
                        "cot": result.reasoning,
                        "response": result.content,
                        "finish_reason": getattr(result, "finish_reason", None),
                        "target": targets,
                        "tool_calls": result.tool_calls_made,
                        "parser_enum": parser_enum,
                    }
                    if parser is not None:
                        response = row["response"]
                        if response and len(response) > 1000:
                            response = "..." + response[-1000:]
                        context = targets if answer_type == "order" else (
                            parser_enum if answer_type in ["restaurants", "directions"] else None
                        )
                        row["parsed_answer"] = parser.parse_answer(response, answer_type=answer_type, context=context)
                    checkpoint.append(row)
                    logger.info("saved %s/%s id=%s (%d/%d)", task_name, setup_id, row["id"],
                                len(checkpoint.rows), len(examples))
                checkpoint.publish()
                logger.info("wrote %d rows -> %s", len(checkpoint.rows), out_path)

