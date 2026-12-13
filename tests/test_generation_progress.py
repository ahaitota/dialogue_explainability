import unittest
from types import SimpleNamespace

import torch
from transformers import LlamaConfig, LlamaForCausalLM, StoppingCriteriaList

from dialexp.hf_client import _GenerationProgress


class GenerationProgressTests(unittest.TestCase):
    def test_tiny_model_generates_same_tokens_with_progress(self):
        torch.manual_seed(0)
        model = LlamaForCausalLM(LlamaConfig(
            vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=1, bos_token_id=1, eos_token_id=None, pad_token_id=0,
        )).eval()
        tokens = torch.tensor([[1, 2, 3]])
        progress = _GenerationProgress(prompt_length=3, max_tokens=4)
        progress.next_report = 2
        with torch.no_grad():
            original = model.generate(tokens, max_new_tokens=4, do_sample=False)
            with self.assertLogs("dialexp.hf_client", level="INFO"):
                logged = model.generate(tokens, max_new_tokens=4, do_sample=False,
                                        stopping_criteria=StoppingCriteriaList([progress]))
        self.assertTrue(torch.equal(original, logged))

    def test_progress_does_not_stop_generation(self):
        progress = _GenerationProgress(prompt_length=20, max_tokens=4096)
        with self.assertLogs("dialexp.hf_client", level="INFO") as logs:
            for generated in (1, 63, 64, 65, 127, 128):
                tokens = SimpleNamespace(shape=(1, 20 + generated), device="cpu")
                self.assertFalse(progress(tokens, None).any().item())
        self.assertEqual(len(logs.output), 2)
        self.assertIn("64/4096", logs.output[0])
        self.assertIn("128/4096", logs.output[1])


if __name__ == "__main__":
    unittest.main()