"""Subnet-grounded token due-diligence agent (gentle-comet-60).

Track 3 (Build with Subnets) entry for the 2026 Bittensor Global Hackathon.

Pipeline:
  1. A deterministic core turns a supplied market payload into a memo.
     Every figure is copied from the payload; missing fields read
     "not provided" and are never estimated.
  2. A summary layer asks Bittensor subnet inference (Chutes, SN64,
     OpenAI-compatible chat completions) to summarise that memo.
  3. A grounding guard rejects any summary that introduces a number not
     present in the memo. On rejection, on network failure, or when no
     API key is configured, a deterministic extractive mock summary is
     used instead and the output says so explicitly.

No wallet, signing, or funds movement. Read-only research, not advice.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.request

DEFAULT_BASE_URL = "https://llm.chutes.ai/v1"  # Chutes (Bittensor SN64)
NUMBER_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def _fmt(value, suffix=""):
    if value is None:
        return "not provided"
    if isinstance(value, (int, float)):
        return f"{value:,.2f}".rstrip("0").rstrip(".") + suffix
    return f"{value}{suffix}"


def risk_flags(data: dict) -> list[str]:
    flags = []
    liq, mcap = data.get("liquidity_usd"), data.get("market_cap_usd")
    holders, top10 = data.get("holder_count"), data.get("top10_holder_pct")
    if liq is not None and mcap and liq / mcap < 0.02:
        flags.append("thin liquidity: liquidity is under 2% of market cap")
    if top10 is not None and top10 > 50:
        flags.append("holder concentration: top 10 holders own over 50%")
    if holders is not None and holders < 100:
        flags.append("small holder base: under 100 holders")
    if data.get("mint_authority_active"):
        flags.append("mint authority still active: supply can increase")
    if data.get("freeze_authority_active"):
        flags.append("freeze authority still active: accounts can be frozen")
    return flags


def memo(data: dict) -> str:
    symbol = data.get("symbol")
    if not symbol or (isinstance(symbol, str) and not symbol.strip()):
        raise ValueError("payload needs a symbol")
    lines = [
        f"# Token due-diligence memo: {_fmt(data.get('symbol'))}",
        "",
        f"- Asset reference: {_fmt(data.get('asset_reference'))}",
        f"- Price (USD): {_fmt(data.get('price_usd'))}",
        f"- 24h change: {_fmt(data.get('change_24h_pct'), '%')}",
        f"- Market cap (USD): {_fmt(data.get('market_cap_usd'))}",
        f"- Liquidity (USD): {_fmt(data.get('liquidity_usd'))}",
        f"- Holders: {_fmt(data.get('holder_count'))}",
        f"- Top-10 holder share: {_fmt(data.get('top10_holder_pct'), '%')}",
        "",
        "## Risk flags",
    ]
    flags = risk_flags(data)
    lines += [f"- {f}" for f in flags] or ["- none triggered by the supplied data"]
    lines += [
        "",
        "## Provenance",
        "Every figure above is copied from the supplied payload; absent "
        "fields are shown as 'not provided', never estimated. "
        f"Source: {_fmt(data.get('source'))}.",
        "Read-only research tool. Not financial advice. No funds are moved.",
    ]
    return "\n".join(lines) + "\n"


def _numbers(text: str) -> set[str]:
    out = set()
    for raw in NUMBER_RE.findall(text):
        cleaned = raw.replace(",", "").rstrip(".")
        try:
            out.add(str(float(cleaned)))
        except ValueError:
            continue
    return out


def summary_is_grounded(summary: str, memo_text: str) -> bool:
    """True only if every number in the summary already appears in the memo.

    Small integers used as counts in prose (e.g. 'top 10') are in the memo
    whenever the corresponding line is; a summary inventing a price or a
    percentage fails this check and is discarded.
    """
    return _numbers(summary) <= _numbers(memo_text)


def mock_summary(data: dict, memo_text: str) -> str:
    """Deterministic extractive summary. This is the disclosed fallback,
    not subnet inference, and the caller labels it as such."""
    flags = risk_flags(data)
    flag_text = "; ".join(flags) if flags else "no risk flags triggered"
    return (
        f"{_fmt(data.get('symbol'))}: price {_fmt(data.get('price_usd'))} USD, "
        f"market cap {_fmt(data.get('market_cap_usd'))} USD, "
        f"liquidity {_fmt(data.get('liquidity_usd'))} USD. "
        f"Risk flags: {flag_text}."
    )


def subnet_summary(memo_text: str, *, base_url=None, api_key=None,
                   model=None, opener=None) -> str:
    """One OpenAI-compatible chat-completions call to subnet inference.

    Defaults target Chutes (Bittensor subnet 64). Any OpenAI-compatible
    subnet gateway can be substituted via base_url. Raises on any problem;
    the caller decides whether to fall back.
    """
    base_url = (base_url or os.environ.get("CHUTES_BASE_URL")
                or DEFAULT_BASE_URL).rstrip("/")
    api_key = api_key or os.environ.get("CHUTES_API_KEY")
    model = model or os.environ.get("CHUTES_MODEL")
    if not api_key:
        raise ValueError("CHUTES_API_KEY is not set")
    if not model:
        raise ValueError("CHUTES_MODEL is not set (pick a model id from the "
                         "provider catalogue)")
    body = json.dumps({
        "model": model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content":
             "Summarise the memo in at most three sentences. Use only "
             "figures that appear in the memo. Do not add prices, "
             "percentages, predictions, or advice."},
            {"role": "user", "content": memo_text},
        ],
    }).encode()
    req = urllib.request.Request(
        f"{base_url}/chat/completions", data=body, method="POST",
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}",
                 "User-Agent": "gentle-comet-60-agent"})
    open_fn = opener or urllib.request.urlopen
    with open_fn(req, timeout=60) as resp:
        payload = json.load(resp)
    text = payload["choices"][0]["message"]["content"].strip()
    if not text:
        raise ValueError("subnet inference returned an empty summary")
    return text


def summarise(data: dict, memo_text: str, *, use_subnet: bool,
              opener=None) -> tuple[str, str]:
    """Return (summary, disclosure). Disclosure always states which path
    produced the summary; the mock path is never passed off as inference."""
    if use_subnet:
        try:
            text = subnet_summary(memo_text, opener=opener)
        except Exception as exc:
            return (mock_summary(data, memo_text),
                    f"subnet inference unavailable ({exc}); deterministic "
                    "mock summary used instead")
        if not summary_is_grounded(text, memo_text):
            return (mock_summary(data, memo_text),
                    "subnet summary rejected by the grounding guard (it "
                    "introduced a figure not in the memo); deterministic "
                    "mock summary used instead")
        return text, ("summary generated by Bittensor subnet inference "
                      "(Chutes SN64, OpenAI-compatible endpoint) and "
                      "passed the grounding guard")
    return (mock_summary(data, memo_text),
            "deterministic mock summary (offline fixture mode; no subnet "
            "inference call was made)")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("payload", help="market payload JSON")
    parser.add_argument("--subnet", action="store_true",
                        help="summarise via subnet inference (needs "
                             "CHUTES_API_KEY and CHUTES_MODEL); falls back "
                             "to the disclosed mock on any failure")
    args = parser.parse_args(argv[1:])
    with open(args.payload, encoding="utf-8") as fh:
        data = json.load(fh)
    data.setdefault("source", "supplied payload (fixture/offline)")
    try:
        memo_text = memo(data)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    summary, disclosure = summarise(data, memo_text, use_subnet=args.subnet)
    print(memo_text, end="")
    print("\n## Summary\n")
    print(summary)
    print(f"\nSummary provenance: {disclosure}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
