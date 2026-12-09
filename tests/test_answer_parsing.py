import unittest
from types import SimpleNamespace

from dialexp.hf_client import HFResponseParser, amount_fallback


class AmountFallbackTests(unittest.TestCase):
    def test_extracts_explicit_totals(self):
        cases = (
            ("The total price for your stay at Alexander Bed And Breakfast would be \u00a32,560,000.00.", 2560000.0),
            ("The total price for your stay at Leverton House would be \u00a3216,000.", 216000.0),
            ("The total bill comes out to be \n$360", 360.0),
            ("Total:\r\n  \u00a3540.00", 540.0),
            ("Total: $101.24", 101.24),
            ("Your price is **\u00a3540.00**.", 540.0),
            ("Total: $10. Revised total: $20.", 20.0),
        )
        for response, expected in cases:
            with self.subTest(response=response):
                self.assertEqual(amount_fallback(response), expected)

    def test_does_not_infer_missing_totals(self):
        cases = (
            None,
            "",
            "How many nights would you like to stay?",
            "The total is unknown. A single room costs $50.",
            "To calculate the total price, we need:\n* Double room: $90 per night.",
            "The subtotal is $90.",
            'from sympy import symbols\nprices = {"single": 75}\nprint(total_cost)',
            'print(f"The total cost is: \u00a3{total_cost}")',
            '{"name": "calculate_total_price", "parameters": {"price_per_room": 50}}',
        )
        for response in cases:
            with self.subTest(response=response):
                self.assertIsNone(amount_fallback(response))

    def test_used_when_model_parser_returns_null(self):
        response = "The total price for your stay at Alexander Bed And Breakfast would be \u00a32,560,000.00."
        client = SimpleNamespace(chat=lambda **kwargs: SimpleNamespace(content="null", finish_reason="stop"))
        self.assertEqual(HFResponseParser(client).parse_answer(response, "amount"), 2560000.0)


if __name__ == "__main__":
    unittest.main()