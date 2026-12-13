import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from dialexp.checkpoint import Checkpoint, signature
from dialexp.config import Config
from dialexp.inference import run_step_a
from dialexp.c1_synthesis import run_c1


class CheckpointTests(unittest.TestCase):
    def test_concurrent_writer_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results.jsonl"
            with Checkpoint(output, "same"):
                with self.assertRaises(BlockingIOError):
                    with Checkpoint(output, "same"):
                        pass

    def test_skipped_rows_resume_without_appearing_in_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results.jsonl"
            with Checkpoint(output, "same") as checkpoint:
                checkpoint.append({"id": 1})
                checkpoint.skip(2)
            with Checkpoint(output, "same") as checkpoint:
                self.assertEqual(checkpoint.processed, {1, 2})
                with self.assertRaises(ValueError):
                    checkpoint.append({"id": 2})
                checkpoint.publish()
            self.assertEqual([json.loads(line)["id"] for line in output.read_text().splitlines()], [1])

    def test_interruption_resume_and_publish(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results.jsonl"
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                with Checkpoint(output, "same") as checkpoint:
                    checkpoint.append({"id": 1, "value": "first"})
                    raise RuntimeError("interrupted")
            self.assertFalse(output.exists())
            with Checkpoint(output, "same") as checkpoint:
                self.assertEqual(list(checkpoint.rows), [1])
                checkpoint.append({"id": 2, "value": "second"})
                checkpoint.publish()
            self.assertEqual([json.loads(line)["id"] for line in output.read_text().splitlines()], [1, 2])
            self.assertFalse(Path(str(output) + ".partial").exists())

    def test_changed_signature_and_duplicate_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results.jsonl"
            with Checkpoint(output, "first") as checkpoint:
                checkpoint.append({"id": 1})
                with self.assertRaises(ValueError):
                    checkpoint.append({"id": 1})
            with self.assertRaises(ValueError):
                with Checkpoint(output, "different"):
                    pass

    def test_incomplete_last_line_is_discarded(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results.jsonl"
            with Checkpoint(output, "same") as checkpoint:
                checkpoint.append({"id": 1})
            with Path(str(output) + ".partial").open("ab") as partial:
                partial.write(b'{"id":')
            with Checkpoint(output, "same") as checkpoint:
                self.assertEqual(list(checkpoint.rows), [1])
                checkpoint.append({"id": 2})
                checkpoint.publish()
            self.assertEqual(len(output.read_text().splitlines()), 2)

    def test_signature_changes_when_input_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input"
            source.write_text("first")
            first = signature({"model": "model"}, [source])
            source.write_text("second")
            self.assertNotEqual(first, signature({"model": "model"}, [source]))


class StageResumeTests(unittest.TestCase):
    def test_step_a_restarts_after_interruption(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            benchmark = root / "benchmark"
            benchmark.mkdir()
            (benchmark / "task.json").write_text("{}")
            database = root / "db"
            database.mkdir()
            config = Config(model="model", tasks=["task"], setups=["dialogue"],
                            paths={"benchmark_dir": str(benchmark), "results_dir": str(root / "step_a"),
                                   "db_dir": str(database)}, parser={"enabled": True})
            examples = [{"id": 1}, {"id": 2}]
            calls = []

            def chat(messages, **kwargs):
                row_id = messages[0]["content"]
                calls.append(row_id)
                if row_id == 2 and calls.count(2) == 1:
                    raise RuntimeError("interrupted")
                return SimpleNamespace(reasoning=None, content="Total: $42", tool_calls_made=[], finish_reason="stop")

            parser = SimpleNamespace(parse_answer=lambda response, answer_type, context: 42)
            with patch("dialexp.inference.get_prompt_templates", return_value=[("dialogue", None, True)]), \
                 patch("dialexp.inference.load_datasets", return_value=[{"answer_type": "amount", "examples": examples}]), \
                 patch("dialexp.inference.load_dbs", return_value={}), \
                 patch("dialexp.inference.build_tools_for_setup", return_value=[]), \
                 patch("dialexp.inference.make_runtime", return_value=(None, None)), \
                 patch("dialexp.inference.build_chat_messages", side_effect=lambda ex, *args: (None, [{"content": ex["id"]}], True)), \
                 patch("dialexp.inference.extract_targets", return_value=(42, None)), \
                 patch("dialexp.inference.HFResponseParser", return_value=parser):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    run_step_a(config, SimpleNamespace(chat=chat))
                output = config.result_path("task", "dialogue")
                self.assertFalse(output.exists())
                run_step_a(config, SimpleNamespace(chat=chat))
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(calls, [1, 2, 2])
            self.assertEqual([(row["id"], row["parsed_answer"]) for row in rows], [(1, 42), (2, 42)])

    def test_synthesis_restarts_after_interruption(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = Config(model="model", tasks=["task"], setups=["dialogue"],
                            paths={"results_dir": str(root / "step_a")},
                            step_c={"evidence_dir": str(root / "evidence"),
                                    "explanations_dir": str(root / "explanations")})
            for path, rows in (
                (config.result_path("task", "dialogue"), [{"id": 1}, {"id": 2}]),
                (config.evidence_path("task", "dialogue"), [{"id": 1}, {"id": 2}]),
            ):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            calls = []

            def chat(messages):
                row_id = messages[-1]["content"]
                calls.append(row_id)
                if row_id == 2 and calls.count(2) == 1:
                    raise RuntimeError("interrupted")
                return SimpleNamespace(content="explanation", reasoning=None, finish_reason="stop")

            with patch("dialexp.c1_synthesis._messages", side_effect=lambda base, row, *args:
                       [{"content": "evidence"}, {"content": "ack"}, {"content": row["id"]}]):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    run_c1(config, SimpleNamespace(chat=chat))
                output = config.explanation_path("task", "dialogue")
                self.assertFalse(output.exists())
                run_c1(config, SimpleNamespace(chat=chat))
            self.assertEqual(calls, [1, 2, 2])
            self.assertEqual([json.loads(line)["id"] for line in output.read_text().splitlines()], [1, 2])


if __name__ == "__main__":
    unittest.main()