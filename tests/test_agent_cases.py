"""Parametrized case tables (75 tests).

Each row is its own named test: grounding guard accepted formats
(11), invented figures rejected (11), mixed summaries (6), mock
summary flag pairs (10), mock summary with missing fields (6),
missing memo fields (7), symbol validation (5), subnet request
variants (8), malformed subnet responses (6), summarise paths (5).
All offline; subnet calls use a fake opener.
"""
import io
import itertools
import json
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from agent import (memo, mock_summary, subnet_summary,  # noqa: E402
                   summarise, summary_is_grounded)

DATA = {"symbol": "EXAMPLE", "asset_reference": "example-asset",
        "price_usd": 1.0, "market_cap_usd": 1000000,
        "liquidity_usd": 5000, "holder_count": 42,
        "top10_holder_pct": 71.5, "mint_authority_active": True,
        "source": "fixture"}
MEMO = memo(DATA)


def _add(cls, name, fn):
    fn.__name__ = name
    setattr(cls, name, fn)


class GroundingAcceptedCases(unittest.TestCase):
    pass


# Every figure below already appears in MEMO, in one spelling or
# another; equivalent spellings of the same value must pass.
_ACCEPTED = [
    ("price_plain", "Price is 1 USD."),
    ("price_decimal", "Price is 1.0 USD."),
    ("market_cap_plain", "Market cap is 1000000 USD."),
    ("market_cap_separated", "Market cap is 1,000,000 USD."),
    ("liquidity_separated", "Liquidity is 5,000 USD."),
    ("holder_count", "There are 42 holders."),
    ("top10_share_trailing_zero", "Top holders own 71.50% of supply."),
    ("top_ten_label", "The top 10 holders are concentrated."),
    ("concentration_threshold", "They own over 50% of supply."),
    ("small_base_threshold", "There are under 100 holders."),
    ("change_window_label", "The 24h change is not provided."),
]
assert len(_ACCEPTED) == 11
for _name, _summary in _ACCEPTED:
    def _case(self, summary=_summary):
        self.assertTrue(summary_is_grounded(summary, MEMO), summary)
    _add(GroundingAcceptedCases, f"test_grounded_{_name}", _case)


class GroundingRejectedCases(unittest.TestCase):
    pass


_REJECTED = [
    ("zero_price", "Price is 0 USD."),
    ("tripled_price", "Price is 3 USD."),
    ("invented_decimal", "Price is 1.5 USD."),
    ("holder_count_off_by_one", "There are 43 holders."),
    ("share_off_by_tenth", "Top holders own 71.6% of supply."),
    ("threshold_plus_one", "There are 101 holders."),
    ("liquidity_plus_one", "Liquidity is 5001 USD."),
    ("market_cap_plus_one", "Market cap is 1000001 USD."),
    ("negative_holder_count", "Holders changed by -42."),
    ("invented_year", "The 2026 outlook is bright."),
    ("invented_percent", "Holders own 99% of supply."),
]
assert len(_REJECTED) == 11
for _name, _summary in _REJECTED:
    def _case(self, summary=_summary):
        self.assertFalse(summary_is_grounded(summary, MEMO), summary)
    _add(GroundingRejectedCases, f"test_ungrounded_{_name}", _case)


class GroundingMixedCases(unittest.TestCase):
    pass


_MIXED = [
    ("one_good_one_invented_rejected",
     "EXAMPLE has 42 holders and will reach 250 USD.", False),
    ("several_memo_figures_accepted",
     "Price 1 USD, liquidity 5,000 USD, 42 holders.", True),
    ("figure_attached_to_word_accepted", "EXAMPLE42 is the holder count.",
     True),
    ("top_ten_hyphen_label_accepted", "Share of the top-10 is 71.5%.", True),
    ("trailing_decimal_point_accepted", "Holders: 42.", True),
    ("comma_grouping_normalised", "A threshold of 1,00 holders applies.",
     True),
]
assert len(_MIXED) == 6
for _name, _summary, _expected in _MIXED:
    def _case(self, summary=_summary, expected=_expected):
        self.assertEqual(summary_is_grounded(summary, MEMO), expected)
    _add(GroundingMixedCases, f"test_grounding_mixed_{_name}", _case)


class MockFlagPairCases(unittest.TestCase):
    pass


_TRIGGERS = {
    "thin liquidity": {"liquidity_usd": 1, "market_cap_usd": 1000000},
    "holder concentration": {"top10_holder_pct": 90},
    "small holder base": {"holder_count": 3},
    "mint authority": {"mint_authority_active": True},
    "freeze authority": {"freeze_authority_active": True},
}
_PAIRS = list(itertools.combinations(_TRIGGERS, 2))
assert len(_PAIRS) == 10
for _pair in _PAIRS:
    def _case(self, pair=_pair):
        data = {"symbol": "EXAMPLE", "price_usd": 1,
                "market_cap_usd": 1000000, "liquidity_usd": 500000}
        for flag in pair:
            data.update(_TRIGGERS[flag])
        summary = mock_summary(data, memo(data))
        for flag in pair:
            self.assertIn(flag, summary)
        # The disclosed fallback must itself pass the grounding guard.
        self.assertTrue(summary_is_grounded(summary, memo(data)))
    _label = "_and_".join(flag.split()[0] for flag in _pair)
    _add(MockFlagPairCases, f"test_mock_flag_pair_{_label}", _case)


class MockMissingCases(unittest.TestCase):
    pass


_MOCK_MISSING = [
    ("price_missing", {"symbol": "EXAMPLE", "market_cap_usd": 10,
                       "liquidity_usd": 5}, 1),
    ("market_cap_missing", {"symbol": "EXAMPLE", "price_usd": 1,
                            "liquidity_usd": 5}, 1),
    ("liquidity_missing", {"symbol": "EXAMPLE", "price_usd": 1,
                           "market_cap_usd": 10}, 1),
    ("all_figures_missing", {"symbol": "EXAMPLE"}, 3),
    ("symbol_missing", {"price_usd": 1, "market_cap_usd": 10,
                        "liquidity_usd": 5}, 1),
    ("flags_only_payload",
     {"symbol": "EXAMPLE", "mint_authority_active": True}, 3),
]
assert len(_MOCK_MISSING) == 6
for _name, _data, _gaps in _MOCK_MISSING:
    def _case(self, data=_data, gaps=_gaps):
        summary = mock_summary(data, "memo text")
        self.assertEqual(summary.count("not provided"), gaps)
    _add(MockMissingCases, f"test_mock_missing_{_name}", _case)


class MissingFieldCases(unittest.TestCase):
    pass


_MISSING = [
    ("asset_reference", "asset_reference",
     "- Asset reference: not provided"),
    ("price", "price_usd", "- Price (USD): not provided"),
    ("change_24h", "change_24h_pct", "- 24h change: not provided"),
    ("market_cap", "market_cap_usd", "- Market cap (USD): not provided"),
    ("liquidity", "liquidity_usd", "- Liquidity (USD): not provided"),
    ("holders", "holder_count", "- Holders: not provided"),
    ("top10_share", "top10_holder_pct",
     "- Top-10 holder share: not provided"),
]
assert len(_MISSING) == 7
for _name, _field, _line in _MISSING:
    def _case(self, field=_field, line=_line):
        data = {k: v for k, v in DATA.items() if k != field}
        self.assertIn(line, memo(data))
    _add(MissingFieldCases, f"test_missing_field_{_name}", _case)


class SymbolCases(unittest.TestCase):
    pass


_SYMBOLS = [
    ("zero_rejected", 0, None),
    ("false_rejected", False, None),
    ("empty_list_rejected", [], None),
    ("numeric_symbol_copied", 123, "# Token due-diligence memo: 123"),
    ("padded_symbol_kept_as_supplied", " EX ",
     "# Token due-diligence memo:  EX "),
]
assert len(_SYMBOLS) == 5
for _name, _symbol, _title in _SYMBOLS:
    def _case(self, symbol=_symbol, title=_title):
        if title is None:
            with self.assertRaises(ValueError):
                memo({**DATA, "symbol": symbol})
        else:
            self.assertIn(title, memo({**DATA, "symbol": symbol}))
    _add(SymbolCases, f"test_symbol_{_name}", _case)


class SubnetRequestCases(unittest.TestCase):
    def _capture(self, **kwargs):
        seen = {}

        def fake_open(req, timeout=None):
            seen["url"] = req.full_url
            seen["method"] = req.get_method()
            seen["headers"] = {k.lower(): v
                               for k, v in req.header_items()}
            seen["body"] = json.loads(req.data.decode())
            payload = {"choices": [{"message": {"content": "Ok."}}]}
            return io.BytesIO(json.dumps(payload).encode())

        subnet_summary("memo text", opener=fake_open, **kwargs)
        return seen


def _req_base_url_plain(self):
    seen = self._capture(base_url="https://example.test/v1",
                         api_key="k", model="org/model")
    self.assertEqual(seen["url"],
                     "https://example.test/v1/chat/completions")


def _req_base_url_double_slash(self):
    seen = self._capture(base_url="https://example.test/v1//",
                         api_key="k", model="org/model")
    self.assertEqual(seen["url"],
                     "https://example.test/v1/chat/completions")


def _req_explicit_base_beats_env(self):
    env = {"CHUTES_BASE_URL": "https://env.test/v1"}
    with mock.patch.dict(os.environ, env):
        seen = self._capture(base_url="https://example.test/v1",
                             api_key="k", model="org/model")
    self.assertTrue(seen["url"].startswith("https://example.test/"))


def _req_explicit_key_beats_env(self):
    with mock.patch.dict(os.environ, {"CHUTES_API_KEY": "env-key"}):
        seen = self._capture(api_key="explicit-key", model="org/model")
    self.assertEqual(seen["headers"]["authorization"],
                     "Bearer explicit-key")


def _req_explicit_model_beats_env(self):
    with mock.patch.dict(os.environ, {"CHUTES_MODEL": "env/model"}):
        seen = self._capture(api_key="k", model="explicit/model")
    self.assertEqual(seen["body"]["model"], "explicit/model")


def _req_method_is_post(self):
    seen = self._capture(api_key="k", model="org/model")
    self.assertEqual(seen["method"], "POST")


def _req_user_agent_header(self):
    seen = self._capture(api_key="k", model="org/model")
    self.assertEqual(seen["headers"]["user-agent"], "gentle-comet-60-agent")


def _req_message_roles_and_instruction(self):
    seen = self._capture(api_key="k", model="org/model")
    roles = [m["role"] for m in seen["body"]["messages"]]
    self.assertEqual(roles, ["system", "user"])
    self.assertIn("at most three sentences",
                  seen["body"]["messages"][0]["content"])
    self.assertEqual(seen["body"]["messages"][1]["content"], "memo text")


for _name, _fn in [
    ("base_url_plain", _req_base_url_plain),
    ("base_url_double_slash_normalised", _req_base_url_double_slash),
    ("explicit_base_beats_env", _req_explicit_base_beats_env),
    ("explicit_key_beats_env", _req_explicit_key_beats_env),
    ("explicit_model_beats_env", _req_explicit_model_beats_env),
    ("method_is_post", _req_method_is_post),
    ("user_agent_header", _req_user_agent_header),
    ("message_roles_and_instruction", _req_message_roles_and_instruction),
]:
    _add(SubnetRequestCases, f"test_subnet_request_{_name}", _fn)


class MalformedSubnetCases(unittest.TestCase):
    pass


_MALFORMED = [
    ("empty_choices", {"choices": []}, IndexError),
    ("missing_choices", {"result": "x"}, KeyError),
    ("missing_message", {"choices": [{}]}, KeyError),
    ("null_content", {"choices": [{"message": {"content": None}}]},
     AttributeError),
    ("numeric_content", {"choices": [{"message": {"content": 42}}]},
     AttributeError),
    ("invalid_json", b"not json", ValueError),
]
assert len(_MALFORMED) == 6
for _name, _payload, _error in _MALFORMED:
    def _case(self, payload=_payload, error=_error):
        body = payload if isinstance(payload, bytes) \
            else json.dumps(payload).encode()

        def fake_open(req, timeout=None):
            return io.BytesIO(body)

        with self.assertRaises(error):
            subnet_summary("m", api_key="k", model="org/model",
                           opener=fake_open)
    _add(MalformedSubnetCases, f"test_malformed_subnet_{_name}", _case)


class SummarisePathCases(unittest.TestCase):
    def _opener_returning(self, content):
        def fake_open(req, timeout=None):
            payload = {"choices": [{"message": {"content": content}}]}
            return io.BytesIO(json.dumps(payload).encode())
        return fake_open


_ENV = {"CHUTES_API_KEY": "test-key", "CHUTES_MODEL": "org/model"}


def _path_timeout_falls_back(self):
    def boom(req, timeout=None):
        raise TimeoutError("timed out")
    with mock.patch.dict(os.environ, _ENV):
        summary, disclosure = summarise(DATA, MEMO, use_subnet=True,
                                        opener=boom)
    self.assertEqual(summary, mock_summary(DATA, MEMO))
    self.assertIn("unavailable", disclosure)


def _path_empty_content_falls_back(self):
    with mock.patch.dict(os.environ, _ENV):
        summary, disclosure = summarise(
            DATA, MEMO, use_subnet=True,
            opener=self._opener_returning("   "))
    self.assertEqual(summary, mock_summary(DATA, MEMO))
    self.assertIn("mock summary used", disclosure)


def _path_missing_model_falls_back(self):
    with mock.patch.dict(os.environ, {"CHUTES_API_KEY": "test-key"},
                         clear=True):
        summary, disclosure = summarise(
            DATA, MEMO, use_subnet=True,
            opener=lambda req, timeout=None: self.fail("must not call"))
    self.assertEqual(summary, mock_summary(DATA, MEMO))
    self.assertIn("mock summary used", disclosure)


def _path_number_free_summary_accepted(self):
    text = "Liquidity is thin and holders are concentrated."
    with mock.patch.dict(os.environ, _ENV):
        summary, disclosure = summarise(
            DATA, MEMO, use_subnet=True,
            opener=self._opener_returning(text))
    self.assertEqual(summary, text)
    self.assertIn("passed the grounding guard", disclosure)


def _path_offline_never_calls_opener(self):
    summary, disclosure = summarise(
        DATA, MEMO, use_subnet=False,
        opener=lambda req, timeout=None: self.fail("must not call"))
    self.assertEqual(summary, mock_summary(DATA, MEMO))
    self.assertIn("no subnet inference call", disclosure)


for _name, _fn in [
    ("timeout_falls_back", _path_timeout_falls_back),
    ("empty_content_falls_back", _path_empty_content_falls_back),
    ("missing_model_falls_back", _path_missing_model_falls_back),
    ("number_free_summary_accepted", _path_number_free_summary_accepted),
    ("offline_never_calls_opener", _path_offline_never_calls_opener),
]:
    _add(SummarisePathCases, f"test_summarise_{_name}", _fn)


if __name__ == "__main__":
    unittest.main()
