import datetime as dt
import importlib
import os
import tempfile
import unittest


def _pred(date, direction="up", prob=0.6, low=5990, high=6060):
    return {
        "target_date": date, "direction": direction, "prob_up": prob,
        "prev_close": 6000.0, "pred_low": low, "pred_high": high,
        "confidence": "中", "reasons": ["a", "b", "c"],
    }


class JournalTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["SP500_DATA_DIR"] = self.tmp.name
        import daily.journal as j
        self.j = importlib.reload(j)

    def tearDown(self):
        self.tmp.cleanup()
        os.environ.pop("SP500_DATA_DIR", None)

    def test_save_validates_and_rejects_duplicate(self):
        self.j.save(_pred("2026-12-15"))
        with self.assertRaises(ValueError):
            self.j.save(_pred("2026-12-15"))
        with self.assertRaises(ValueError):
            self.j.save(_pred("2026-12-16", direction="down", prob=0.7))
        with self.assertRaises(ValueError):
            self.j.save({"target_date": "2026-12-17"})

    def test_score_and_stats(self):
        self.j.save(_pred("2026-12-15"))                          # up 当たり・幅内
        self.j.save(_pred("2026-12-16", direction="down", prob=0.3))  # down 外れ
        self.j.save(_pred("2026-12-17"))                          # 終値なし→保留
        closes = {"2026-12-12": 6000.0, "2026-12-15": 6030.0, "2026-12-16": 6100.0}
        new = self.j.score(closes, today=dt.date(2026, 12, 20))
        self.assertEqual([r["target_date"] for r in new], ["2026-12-15", "2026-12-16"])
        self.assertTrue(new[0]["hit"] and new[0]["in_range"])
        self.assertFalse(new[1]["hit"])
        self.assertAlmostEqual(new[1]["brier"], 0.49)
        # 2回目は二重に採点しない
        self.assertEqual(self.j.score(closes, today=dt.date(2026, 12, 20)), [])
        s = self.j.stats()
        self.assertEqual(s["n"], 2)
        self.assertEqual(s["hit_rate"], 0.5)
        self.assertEqual(s["always_up_rate"], 1.0)
        self.assertIn("直近の答え合わせ", self.j.context())

    def test_today_not_scored(self):
        self.j.save(_pred("2026-12-15"))
        closes = {"2026-12-12": 6000.0, "2026-12-15": 6030.0}
        self.assertEqual(self.j.score(closes, today=dt.date(2026, 12, 15)), [])


if __name__ == "__main__":
    unittest.main()
