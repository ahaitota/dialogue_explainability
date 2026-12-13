import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from dialexp.ask_why import run_ask_why
from dialexp.b1_attnlrp import run_b1
from dialexp.b2_patching import run_b2
from dialexp.b3_context_masking import run_b3
from dialexp.b4_logic_masking import run_b4
from dialexp.c2_judge import run_c2
from dialexp.config import Config
from dialexp.evidence import build_evidence
from dialexp.parsing import run_parser


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


class OtherStageResumeTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        benchmark = root / "benchmark"
        database = root / "db"
        benchmark.mkdir()
        database.mkdir()
        (benchmark / "task.json").write_text("{}")
        context = root / "context.yaml"
        logic = root / "logic.yaml"
        context.write_text("task: [field]\n")
        logic.write_text("task:\n  - {tool: add, mode: scale, tag: add}\n")
        self.config = Config(
            model="model", tasks=["task"], setups=["dialogue"],
            paths={"benchmark_dir": str(benchmark), "results_dir": str(root / "step_a"), "db_dir": str(database)},
            masks={"context": str(context), "logic": str(logic),
                   "context_results_dir": str(root / "b3"), "logic_results_dir": str(root / "b4")},
            ask_why={"prompt": "why?", "results_dir": str(root / "ask")},
            b1={"results_dir": str(root / "b1"), "max_examples": None, "max_answer_tokens": None},
            b2={"results_dir": str(root / "b2"), "max_examples": None,
                "fields": {"task": {"mode": "scale", "path": "price"}}},
            step_c={"evidence_dir": str(root / "evidence"), "explanations_dir": str(root / "explanations"),
                    "judgements_dir": str(root / "judgements")},
        )
        self.rows = [{"id": row_id, "response": f"answer {row_id}", "answer_type": "amount",
                      "messages": [{"role": "user", "content": f"cheap {row_id}"}],
                      "parsed_answer": row_id} for row_id in (1, 2, 3)]
        self.source = self.config.result_path("task", "dialogue")
        write_rows(self.source, self.rows)

    def test_b1_b2_resume_with_skipped_example(self):
        for stage, runner, output, worker in (
            ("b1", run_b1, self.config.b1_path("task", "dialogue"), "_attribute_example"),
            ("b2", run_b2, self.config.b2_path("task", "dialogue"), "_patch_example"),
        ):
            with self.subTest(stage=stage):
                calls = []

                def process(model, tokenizer, row, *args, **kwargs):
                    row_id = row["id"]
                    calls.append(row_id)
                    if row_id == 3 and calls.count(3) == 1:
                        raise RuntimeError("interrupted")
                    return None if row_id == 2 else {"id": row_id}

                module = "dialexp.b1_attnlrp" if stage == "b1" else "dialexp.b2_patching"
                with patch(f"{module}._build_model", return_value=(object(), object())), \
                     patch(f"{module}.{worker}", side_effect=process):
                    with self.assertRaises(RuntimeError):
                        runner(self.config)
                    self.assertFalse(output.exists())
                    runner(self.config)
                self.assertEqual(calls, [1, 2, 3, 3])
                self.assertEqual([row["id"] for row in read_rows(output)], [1, 3])

    def test_ask_why_resume_with_skipped_example(self):
        self.rows[0]["response"] = ""
        write_rows(self.source, self.rows)
        calls = []

        def chat(messages):
            answer = messages[-2]["content"]
            calls.append(answer)
            if answer == "answer 3" and calls.count(answer) == 1:
                raise RuntimeError("interrupted")
            return SimpleNamespace(content="why", reasoning=None, finish_reason="stop")

        with self.assertRaises(RuntimeError):
            run_ask_why(self.config, SimpleNamespace(chat=chat))
        run_ask_why(self.config, SimpleNamespace(chat=chat))
        self.assertEqual(calls, ["answer 2", "answer 3", "answer 3"])
        self.assertEqual([row["id"] for row in read_rows(self.config.ask_why_path("task", "dialogue"))], [2, 3])

    def test_reparse_resume_preserves_original_until_completion(self):
        before = self.source.read_text()
        calls = []

        def parse_answer(response, answer_type, context):
            calls.append(response)
            if response == "answer 3" and calls.count(response) == 1:
                raise RuntimeError("interrupted")
            return 42

        with patch("dialexp.parsing.HFResponseParser", return_value=SimpleNamespace(parse_answer=parse_answer)):
            with self.assertRaises(RuntimeError):
                run_parser(self.config, force=True, client=object())
            self.assertEqual(self.source.read_text(), before)
            run_parser(self.config, force=True, client=object())
        self.assertEqual(calls, ["answer 1", "answer 2", "answer 3", "answer 3"])
        self.assertEqual([row["parsed_answer"] for row in read_rows(self.source)], [42, 42, 42])

    def test_b3_b4_resume_preserves_mask_verdicts(self):
        for stage in ("b3", "b4"):
            with self.subTest(stage=stage):
                calls = []

                def chat(messages, **kwargs):
                    row_id = int(messages[0]["content"].split()[-1])
                    calls.append(row_id)
                    if row_id == 3 and calls.count(3) == 1:
                        raise RuntimeError("interrupted")
                    return SimpleNamespace(content=str(row_id + 1), reasoning=None,
                                           tool_calls_made=[{"name": "add"}], finish_reason="stop")

                parser = SimpleNamespace(parse_answer=lambda response, answer_type, context: int(response))
                module = "dialexp.b3_context_masking" if stage == "b3" else "dialexp.b4_logic_masking"
                runner = run_b3 if stage == "b3" else run_b4
                output = (self.config.context_masking_path("task", "dialogue", "field") if stage == "b3"
                          else self.config.logic_masking_path("task", "add"))
                extras = (patch(f"{module}.load_datasets", return_value=[{"examples": [
                    {"id": row_id, "field": "cheap"} for row_id in (1, 2, 3)]}]) if stage == "b3"
                          else patch(f"{module}.make_masked_runtime", return_value=([], None)))
                with patch(f"{module}.HFResponseParser", return_value=parser), \
                     patch(f"{module}.load_dbs", return_value={}), \
                     patch(f"{module}.build_tools_for_setup", return_value=[]), extras:
                    with patch("dialexp.b3_context_masking.make_runtime", return_value=(None, None)):
                        with self.assertRaises(RuntimeError):
                            runner(self.config, SimpleNamespace(chat=chat))
                        self.assertFalse(output.exists())
                        runner(self.config, SimpleNamespace(chat=chat))
                self.assertEqual(calls, [1, 2, 3, 3])
                self.assertEqual([row["answer_changed"] for row in read_rows(output)], [True, True, True])

    def test_judge_resume_includes_previous_scores_in_summary(self):
        evidence = self.config.evidence_path("task", "dialogue")
        explanation = self.config.explanation_path("task", "dialogue")
        baseline = self.config.ask_why_path("task", "dialogue")
        write_rows(evidence, [{"id": row_id} for row_id in (1, 2, 3)])
        write_rows(explanation, [{"id": row_id, "explanation": "grounded"} for row_id in (1, 2, 3)])
        write_rows(baseline, [{"id": row_id, "explanation": "baseline"} for row_id in (1, 3)])
        calls = []

        def chat(messages, options):
            row_id = int(messages[-1]["content"])
            calls.append(row_id)
            if row_id == 3 and calls.count(3) == 1:
                raise RuntimeError("interrupted")
            return SimpleNamespace(content='{"faithfulness": 3, "completeness": 3, "trace_consistency": 3}',
                                   finish_reason="stop")

        with patch("dialexp.c2_judge._judge_prompt", side_effect=lambda row, text, labelled: str(row["id"])):
            with self.assertRaises(RuntimeError):
                run_c2(self.config, SimpleNamespace(chat=chat))
            run_c2(self.config, SimpleNamespace(chat=chat))
        self.assertEqual(calls, [1, 1, 3, 3, 3])
        rows = read_rows(self.config.judgement_path("task", "dialogue"))
        self.assertEqual([row["id"] for row in rows], [1, 3])
        summary = json.loads((Path(self.config.step_c["judgements_dir"]) / "summary.json").read_text())
        self.assertEqual(summary["all"]["n"], 2)

    def test_evidence_resume_preserves_skips(self):
        write_rows(self.config.b1_path("task", "dialogue"), [{"id": row_id} for row_id in (1, 3)])
        write_rows(self.config.context_masking_path("task", "dialogue", "field"),
                   [{"id": row_id, "setup_id": "dialogue"} for row_id in (1, 2, 3)])
        write_rows(self.config.logic_masking_path("task", "add"),
                   [{"id": row_id, "setup_id": "dialogue"} for row_id in (1, 3)])
        calls = []

        def claim(row, top_k):
            calls.append(row["id"])
            if row["id"] == 3 and calls.count(3) == 1:
                raise RuntimeError("interrupted")
            return {}

        with patch("dialexp.evidence._b1_claims", side_effect=claim), \
             patch("dialexp.evidence._b3_claims", return_value={}), \
             patch("dialexp.evidence._b4_claims", return_value={}):
            with self.assertRaises(RuntimeError):
                build_evidence(self.config)
            output = self.config.evidence_path("task", "dialogue")
            self.assertFalse(output.exists())
            build_evidence(self.config)
        self.assertEqual(calls, [1, 3, 3])
        self.assertEqual([row["id"] for row in read_rows(output)], [1, 3])


if __name__ == "__main__":
    unittest.main()