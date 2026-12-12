# Pitch: Subnet-Grounded Token Due-Diligence Agent

Track 3, Build with Subnets (financial and analytics products).

## Problem

Token research tools either show raw dashboards that non-experts cannot
read, or AI summaries that invent figures. A hallucinated liquidity or
holder number in a due-diligence memo is worse than no summary at all.

## Product

A deterministic memo core that only copies supplied figures, plus a
subnet-inference summary layer (Chutes SN64) behind a grounding guard
that discards any summary introducing a number not in the memo. When
inference is unavailable, a labelled deterministic mock is used instead
of silently degrading.

## Users and go-to-market

First users: token listing and research teams, community moderators
screening new tokens, and analysts who need a consistent first-pass
memo. Distribution is open source first (this repo), then a hosted API
charging per memo, with subnet inference as the variable cost. The
grounding guard is the differentiator: summaries a compliance-minded
user can actually forward.

## Roadmap

1. More payload sources (DEX liquidity, holder distribution) behind the
   same grounded-memo contract.
2. Multi-subnet routing: try a second inference subnet when the first
   fails the grounding guard, instead of falling back to the mock.
3. Signed memo hashes so a shared memo can be verified against the
   exact payload it was derived from.

## Disclosure

The memo core is adapted from the author's earlier December 2026
prototype for a different bounty (not prize-winning). The subnet
client, grounding guard, disclosed fallback, tests, and demo are new
for this hackathon. See README.md.
