import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from avito_price.evaluate import VERTICALS, check, save, score


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.csv = Path(tmp.name) / "answer.csv"
        self.rows = [
            {"chat_id": "01", "payload": json.dumps([
                {"side": True, "text": "500"}, {"side": False, "text": "4,5 тыс"}
            ])},
            {"chat_id": "02", "payload": "[]"},
        ]

    def test_exact_price_and_id_order(self):
        save(self.rows, ["4,5 тыс", "NONE"], self.csv)
        self.assertEqual(check(self.rows[::-1], self.csv), ["NONE", "4,5 тыс"])

    def test_reject_seller_price(self):
        with self.assertRaises(ValueError):
            save(self.rows, ["500", "NONE"], self.csv)

    def test_reject_duplicate_and_unknown_ids(self):
        for other in ("01", "03"):
            with self.subTest(other=other), self.assertRaises(ValueError):
                self.csv.write_text(f"chat_id,target_price\n01,NONE\n{other},NONE\n")
                check(self.rows, self.csv)

    def test_macro_f1_weights_categories_equally(self):
        rows = [{"vertical": v, "target": "100"} for v in VERTICALS]
        rows.append({"vertical": VERTICALS[0], "target": "NONE"})
        predictions = ["100", "100", "1 00", "NONE", "200"]
        self.assertAlmostEqual(score(rows, predictions, False), (2 / 3 + 1) / 4)
