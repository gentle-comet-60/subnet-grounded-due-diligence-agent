import io
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from agent import (memo, mock_summary, risk_flags, subnet_summary,  # noqa: E402
                   summarise, summary_is_grounded)

DATA = {
    "symbol": "EXAMPLE", "asset_reference": "example-asset",
    "price_usd": 1.0, "market_cap_usd": 1000000, "liquidity_usd": 5000,
    "holder_count": 42, "top10_holder_pct": 71.5,
    "mint_authority_active": True, "source": "fixture",
}


class TestMemo(unittest.TestCase):
    def test_grounds_numbers_and_flags(self):
        out = memo(DATA)
        self.assertIn("thin liquidity", out)
        self.assertIn("holder concentration", out)
        self.assertIn("not provided", out)  # missing change_24h_pct
        self.assertIn("Not financial advice", out)

    def test_requires_symbol(self):
        with self.assertRaises(ValueError):
            memo({})

    def test_no_flags_when_healthy(self):
        self.assertEqual(risk_flags({
            "liquidity_usd": 500000, "market_cap_usd": 1000000,
            "holder_count": 5000, "top10_holder_pct": 20}), [])


class TestGroundingGuard(unittest.TestCase):
    def test_accepts_summary_using_memo_figures(self):
        text = memo(DATA)
        self.assertTrue(summary_is_grounded(
            "EXAMPLE trades at 1 USD with 42 holders.", text))

    def test_rejects_invented_figure(self):
        text = memo(DATA)
        self.assertFalse(summary_is_grounded(
            "EXAMPLE will reach 250 USD next month.", text))

    def test_mock_summary_is_grounded_and_labelled(self):
        text = memo(DATA)
        summary, disclosure = summarise(DATA, text, use_subnet=False)
        self.assertTrue(summary_is_grounded(summary, text))
        self.assertIn("mock", disclosure)
        self.assertIn("no subnet inference call", disclosure)


class TestSubnetPath(unittest.TestCase):
    def _fake_opener(self, content, seen):
        def fake_open(req, timeout=None):
            seen["url"] = req.full_url
            seen["body"] = json.loads(req.data.decode())
            payload = {"choices": [{"message": {"content": content}}]}
            return io.BytesIO(json.dumps(payload).encode())
        return fake_open

    def test_subnet_summary_maps_response(self):
        seen = {}
        opener = self._fake_opener("EXAMPLE has 42 holders.", seen)
        text = subnet_summary(memo(DATA), api_key="test-key",
                              model="org/model", opener=opener)
        self.assertEqual(text, "EXAMPLE has 42 holders.")
        self.assertTrue(seen["url"].endswith("/chat/completions"))
        self.assertEqual(seen["body"]["temperature"], 0)

    def test_subnet_requires_key_and_model(self):
        saved = {k: os.environ.pop(k, None)
                 for k in ("CHUTES_API_KEY", "CHUTES_MODEL")}
        try:
            with self.assertRaises(ValueError):
                subnet_summary("x", api_key="", model="org/model")
            with self.assertRaises(ValueError):
                subnet_summary("x", api_key="k", model="")
        finally:
            for key, value in saved.items():
                if value is not None:
                    os.environ[key] = value

    def test_ungrounded_subnet_summary_falls_back_disclosed(self):
        seen = {}
        opener = self._fake_opener("Price will hit 999 USD.", seen)
        os.environ["CHUTES_API_KEY"] = "test-key"
        os.environ["CHUTES_MODEL"] = "org/model"
        try:
            summary, disclosure = summarise(
                DATA, memo(DATA), use_subnet=True, opener=opener)
        finally:
            del os.environ["CHUTES_API_KEY"], os.environ["CHUTES_MODEL"]
        self.assertIn("grounding guard", disclosure)
        self.assertEqual(summary, mock_summary(DATA, memo(DATA)))

    def test_subnet_failure_falls_back_disclosed(self):
        def boom(req, timeout=None):
            raise OSError("network down")
        os.environ["CHUTES_API_KEY"] = "test-key"
        os.environ["CHUTES_MODEL"] = "org/model"
        try:
            summary, disclosure = summarise(
                DATA, memo(DATA), use_subnet=True, opener=boom)
        finally:
            del os.environ["CHUTES_API_KEY"], os.environ["CHUTES_MODEL"]
        self.assertIn("unavailable", disclosure)
        self.assertIn("mock summary used", disclosure)


if __name__ == "__main__":
    unittest.main()
