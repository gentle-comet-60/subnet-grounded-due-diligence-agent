# Subnet-Grounded Token Due-Diligence Agent

By gentle-comet-60. Track 3 (Build with Subnets) entry for the 2026
Bittensor Global Hackathon on HackQuest.

Demo: `demo.mp4` in this repo (slides with captions, no face). The demo
runs in offline fixture mode and says so on screen.

## What it is

A read-only token due-diligence agent in two layers:

1. A deterministic core turns a supplied market payload into a memo.
   Every figure is copied from the payload; missing fields read
   "not provided" and are never estimated. It flags thin liquidity,
   holder concentration, a small holder base, and active mint/freeze
   authorities.
2. A summary layer sends that memo to Bittensor subnet inference
   (Chutes, subnet 64, through its OpenAI-compatible chat-completions
   endpoint) for a short plain-language summary.

Between the two sits a grounding guard: if the subnet summary contains
any number that does not appear in the memo, the summary is discarded.
The same fallback applies when inference is unavailable or no API key
is configured: a deterministic extractive mock summary is used, and the
output labels it as a mock. The mock is never presented as inference.

## Why subnet inference

The summary step is the part that benefits from a competitive inference
market: it is a commodity language task, it carries no custody or
signing risk, and the grounding guard means a weak or adversarial miner
response cannot put invented figures in front of a user. Swapping the
centralised API for a subnet endpoint is a base-URL and key change
because the client speaks the OpenAI-compatible protocol.

## Pre-existing code disclosure

The deterministic memo core and risk-flag rules are adapted from an
earlier prototype by the same author (a CoinGecko/Solana due-diligence
agent built in December 2026 for a different bounty; it has not won a
hackathon prize). New work for this hackathon, and the part submitted
for judging: the subnet inference client, the grounding guard, the
disclosed mock fallback, the generalised payload format, the tests for
the subnet path, and the demo. Judges are asked to evaluate only the
new work, per the hackathon rules on pre-existing projects.

## Setup

No dependencies. Requires Python 3.10+.

Offline mode needs nothing else. For live subnet inference, copy
`.env.example` values into your environment: `CHUTES_API_KEY` (your own
key from the provider; never commit it) and `CHUTES_MODEL` (a model id
from the provider catalogue). Inference is pay-per-token with the
provider; this repo ships no key and makes no call without one.

## Run

```sh
python3 agent.py fixtures/sample.json            # offline, mock summary, labelled
python3 agent.py fixtures/sample.json --subnet   # subnet inference + grounding guard
python3 -m unittest discover -s tests -v   # 100 tests, fully offline
```

## Tests

100 tests, no network and no API key needed. They cover the memo and
every risk-flag boundary, the grounding guard (equivalent number
formats accepted, invented percentages and negative figures rejected,
number-free summaries accepted), the disclosed mock fallback (healthy
and sparse payloads, missing key, network failure, malformed subnet
response), the subnet request shape with a fake opener (auth header,
model, grounding instruction, base-URL and environment fallback,
empty responses), and the CLI paths for offline, `--subnet` fallback
and bad payloads. A parametrized case table
(`tests/test_agent_cases.py`, 75 tests) runs the grounding guard
against eleven accepted figure spellings, eleven invented figures
(including off-by-one holders, liquidity and market cap) and six
mixed summaries, checks all ten flag pairs in the mock summary
against the guard itself, counts "not provided" gaps in sparse mock
summaries, removes each memo field in turn, covers symbol
validation, subnet request variants (explicit settings beating the
environment, method, headers, message roles), six malformed subnet
responses, and the timeout, empty-response, missing-model and
offline summarise paths.

## Limits

The fixture payload is synthetic example data. The grounding guard
checks numbers, not wording: a summary could still phrase memo facts
misleadingly, which is why the full memo is always printed above the
summary. Live inference quality depends on the model chosen.

Read-only research tool. Not financial advice. No funds are moved.
