"""Notional pricing, using the same constants and formula as the Class 1 / Class 2 ledger.

A local model costs nothing to run, so the numbers below are *notional* prices
(USD per 1M tokens). They let us compare runs on one scale.

Reporting policy: if token usage is unknown, cost is None (null in JSON).
Unknown is never replaced by 0, because 0 would look like "free".
"""

PRICE_IN = 0.15   # USD per 1M input tokens
PRICE_OUT = 0.60  # USD per 1M output tokens


def cost_usd(input_tokens, output_tokens):
    """Return the notional cost in USD, or None if either token count is unknown."""
    if input_tokens is None or output_tokens is None:
        return None
    return round(input_tokens * PRICE_IN / 1e6 + output_tokens * PRICE_OUT / 1e6, 8)
