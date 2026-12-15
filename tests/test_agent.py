import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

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


class TestMemoDetail(unittest.TestCase):
    def test_risk_flag_boundaries(self):
        self.assertEqual(risk_flags({"liquidity_usd": 20000,
                                     "market_cap_usd": 1000000}), [])
        self.assertEqual(len(risk_flags({"liquidity_usd": 19999,
                                         "market_cap_usd": 1000000})), 1)
        self.assertEqual(risk_flags({"top10_holder_pct": 50,
                                     "holder_count": 100}), [])
        self.assertEqual(len(risk_flags({"top10_holder_pct": 50.01,
                                         "holder_count": 99})), 2)
        self.assertEqual(risk_flags({}), [])
        self.assertEqual(risk_flags({"liquidity_usd": 1,
                                     "market_cap_usd": 0}), [])

    def test_memo_number_formatting(self):
        out = memo({**DATA, "price_usd": 0, "change_24h_pct": -12.50,
                    "market_cap_usd": 1234567.891})
        self.assertIn("Price (USD): 0", out)
        self.assertIn("24h change: -12.5%", out)
        self.assertIn("Market cap (USD): 1,234,567.89", out)

    def test_whitespace_only_symbol_rejected(self):
        for symbol in ("", "   ", None):
            with self.subTest(symbol=symbol):
                with self.assertRaises(ValueError):
                    memo({**DATA, "symbol": symbol})


class TestGroundingDetail(unittest.TestCase):
    def test_equivalent_number_formats_are_grounded(self):
        text = memo(DATA)  # market cap 1,000,000; price 1; top-10 71.5%
        self.assertTrue(summary_is_grounded(
            "Market cap is 1000000 USD and price is 1.0 USD.", text))
        self.assertTrue(summary_is_grounded(
            "Top holders own 71.50% of supply.", text))

    def test_summary_without_numbers_is_grounded(self):
        text = memo(DATA)
        self.assertTrue(summary_is_grounded(
            "Liquidity looks thin and holders are concentrated.", text))
        self.assertTrue(summary_is_grounded("", text))

    def test_invented_percent_and_negative_figure_rejected(self):
        text = memo(DATA)
        self.assertFalse(summary_is_grounded(
            "Holders own 99% of supply.", text))
        self.assertFalse(summary_is_grounded(
            "The price fell -40 USD today.", text))

    def test_mock_summary_healthy_payload(self):
        healthy = {"symbol": "EXAMPLE", "price_usd": 2,
                   "market_cap_usd": 1000, "liquidity_usd": 500,
                   "holder_count": 5000, "top10_holder_pct": 20}
        summary = mock_summary(healthy, memo(healthy))
        self.assertIn("no risk flags triggered", summary)
        self.assertTrue(summary_is_grounded(summary, memo(healthy)))

    def test_mock_summary_missing_fields_not_invented(self):
        sparse = {"symbol": "EXAMPLE"}
        summary = mock_summary(sparse, memo(sparse))
        self.assertEqual(summary.count("not provided"), 3)
        self.assertIn("no risk flags triggered", summary)


class TestSubnetDetail(unittest.TestCase):
    def _opener(self, payload, seen):
        def fake_open(req, timeout=None):
            seen["url"] = req.full_url
            seen["headers"] = {k.lower(): v
                               for k, v in req.header_items()}
            seen["body"] = json.loads(req.data.decode())
            seen["timeout"] = timeout
            body = payload if isinstance(payload, bytes) \
                else json.dumps(payload).encode()
            return io.BytesIO(body)
        return fake_open

    def test_subnet_request_shape_and_auth_header(self):
        seen = {}
        opener = self._opener(
            {"choices": [{"message": {"content": "  Grounded.  "}}]}, seen)
        text = subnet_summary("memo text", api_key="test-key",
                              model="org/model", opener=opener)
        self.assertEqual(text, "Grounded.")  # response is stripped
        self.assertEqual(seen["headers"]["authorization"], "Bearer test-key")
        self.assertEqual(seen["headers"]["content-type"], "application/json")
        self.assertEqual(seen["body"]["model"], "org/model")
        self.assertEqual(seen["body"]["messages"][1]["content"], "memo text")
        self.assertIn("Use only figures that appear in the memo",
                      seen["body"]["messages"][0]["content"])
        self.assertEqual(seen["timeout"], 60)

    def test_subnet_base_url_trailing_slash_and_env_fallback(self):
        seen = {}
        opener = self._opener(
            {"choices": [{"message": {"content": "Ok."}}]}, seen)
        subnet_summary("m", base_url="https://example.test/v1/",
                       api_key="test-key", model="org/model", opener=opener)
        self.assertEqual(seen["url"], "https://example.test/v1/chat/completions")
        seen = {}
        env = {"CHUTES_BASE_URL": "https://env.test/v1",
               "CHUTES_API_KEY": "env-key", "CHUTES_MODEL": "env/model"}
        with mock.patch.dict(os.environ, env):
            subnet_summary("m", opener=self._opener(
                {"choices": [{"message": {"content": "Ok."}}]}, seen))
        self.assertEqual(seen["url"], "https://env.test/v1/chat/completions")
        self.assertEqual(seen["body"]["model"], "env/model")
        self.assertEqual(seen["headers"]["authorization"], "Bearer env-key")

    def test_subnet_empty_or_whitespace_response_raises(self):
        for content in ("", "   \n"):
            with self.subTest(content=content):
                opener = self._opener(
                    {"choices": [{"message": {"content": content}}]}, {})
                with self.assertRaises(ValueError):
                    subnet_summary("m", api_key="test-key",
                                   model="org/model", opener=opener)

    def test_malformed_subnet_payload_falls_back_disclosed(self):
        opener = self._opener({"unexpected": True}, {})
        env = {"CHUTES_API_KEY": "test-key", "CHUTES_MODEL": "org/model"}
        with mock.patch.dict(os.environ, env):
            summary, disclosure = summarise(
                DATA, memo(DATA), use_subnet=True, opener=opener)
        self.assertEqual(summary, mock_summary(DATA, memo(DATA)))
        self.assertIn("unavailable", disclosure)
        self.assertIn("mock summary used", disclosure)

    def test_grounded_subnet_summary_accepted_and_disclosed(self):
        opener = self._opener(
            {"choices": [{"message": {"content": "EXAMPLE has 42 holders."}}]},
            {})
        env = {"CHUTES_API_KEY": "test-key", "CHUTES_MODEL": "org/model"}
        with mock.patch.dict(os.environ, env):
            summary, disclosure = summarise(
                DATA, memo(DATA), use_subnet=True, opener=opener)
        self.assertEqual(summary, "EXAMPLE has 42 holders.")
        self.assertIn("subnet inference", disclosure)
        self.assertIn("passed the grounding guard", disclosure)

    def test_subnet_without_key_falls_back_disclosed(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            summary, disclosure = summarise(
                DATA, memo(DATA), use_subnet=True,
                opener=lambda req, timeout=None: self.fail("must not call"))
        self.assertEqual(summary, mock_summary(DATA, memo(DATA)))
        self.assertIn("mock summary used", disclosure)


class TestMain(unittest.TestCase):
    def _payload_file(self, data):
        fh = tempfile.NamedTemporaryFile(
            "w", suffix=".json", encoding="utf-8", delete=False)
        json.dump(data, fh)
        fh.close()
        self.addCleanup(os.unlink, fh.name)
        return fh.name

    def test_main_offline_subnet_fallback_and_bad_payload(self):
        import agent
        path = self._payload_file(DATA)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(agent.main(["agent.py", path]), 0)
        self.assertIn("## Summary", out.getvalue())
        self.assertIn("deterministic mock summary", out.getvalue())
        self.assertIn("no subnet inference call was made", out.getvalue())
        # --subnet with no key configured still succeeds via the
        # disclosed mock, and never presents it as inference.
        out = io.StringIO()
        with mock.patch.dict(os.environ, {}, clear=True):
            with contextlib.redirect_stdout(out):
                self.assertEqual(
                    agent.main(["agent.py", path, "--subnet"]), 0)
        self.assertIn("mock summary used instead", out.getvalue())
        bad = self._payload_file({"price_usd": 1})
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(agent.main(["agent.py", bad]), 1)
        self.assertIn("payload needs a symbol", err.getvalue())


if __name__ == "__main__":
    unittest.main()
