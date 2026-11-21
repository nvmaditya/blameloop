"""Dollar costs of paid calls, and a meter that charges them to the ledger.

Prices live in ``configs/pricing.yaml`` (USD per million tokens). A paid model
with no price entry is refused before its first call: an unknown price means
an unknown spend, and the dollar caps could not be enforced.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ragrt.config import ProviderConfig, yaml_load
from ragrt.errors import ConfigError
from ragrt.llm.errors import PaidProviderBlockedError
from ragrt.llm.ledger import SpendLedger
from ragrt.llm.types import Usage

# A conservative characters-per-token ratio for pre-call estimates. English
# averages ~4 chars/token, but newer tokenizers count up to ~30% more tokens
# and code or numbers are denser; 2 over-estimates on purpose, so a prompt
# near a long-context price tier is estimated at the higher rate.
CHARS_PER_TOKEN_ESTIMATE = 2.0


@dataclass(frozen=True)
class Price:
    input_per_mtok: float
    output_per_mtok: float
    # Optional long-prompt tier, e.g. Claude Haiku 5.5 above 100K input tokens.
    long_threshold: int | None = None
    long_input_per_mtok: float | None = None
    long_output_per_mtok: float | None = None

    def cost(self, usage: Usage, *, long: bool | None = None) -> float:
        """USD for ``usage``; ``long`` forces (or forbids) the long-prompt tier.

        Token counts below zero (a broken usage report) count as zero, so a
        charge can never lower the recorded spend.
        """
        prompt, completion = max(0, usage.prompt_tokens), max(0, usage.completion_tokens)
        inp, out = self.input_per_mtok, self.output_per_mtok
        if long is None:
            long = self.long_threshold is not None and prompt > self.long_threshold
        if long:
            inp = self.long_input_per_mtok if self.long_input_per_mtok is not None else inp
            out = self.long_output_per_mtok if self.long_output_per_mtok is not None else out
        return (prompt * inp + completion * out) / 1_000_000


class PriceTable:
    def __init__(self, prices: Mapping[str, Price]) -> None:
        self.prices = dict(prices)

    @classmethod
    def load(cls, path: Path) -> PriceTable:
        if not path.is_file():
            return cls({})
        data = yaml_load(path.read_bytes()) or {}
        models = data.get("models") if isinstance(data, dict) else None
        if not isinstance(models, dict):
            raise ConfigError(f"{path}: expected a top-level 'models' mapping")
        prices: dict[str, Price] = {}
        for model, entry in models.items():
            if not isinstance(entry, dict):
                raise ConfigError(f"{path}: price for {model!r} must be a mapping")
            try:
                prices[str(model)] = Price(
                    input_per_mtok=float(entry["input"]),
                    output_per_mtok=float(entry["output"]),
                    long_threshold=_opt_int(entry.get("long_threshold")),
                    long_input_per_mtok=_opt_float(entry.get("long_input")),
                    long_output_per_mtok=_opt_float(entry.get("long_output")),
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ConfigError(f"{path}: bad price for {model!r}: {exc}") from exc
            if prices[str(model)].input_per_mtok < 0 or prices[str(model)].output_per_mtok < 0:
                raise ConfigError(f"{path}: negative price for {model!r}")
        return cls(prices)

    def price(self, name: str, config: ProviderConfig, model: str) -> Price | None:
        """None for free tiers; the price for paid ones (or refuse if unknown)."""
        if config.cost_tier != "paid":
            return None
        price = self.prices.get(model)
        if price is None:
            raise PaidProviderBlockedError(
                f"provider {name!r}: no price for paid model {model!r} in the pricing file; "
                "add it to configs/pricing.yaml before using it"
            )
        return price


def _opt_int(value: object) -> int | None:
    return None if value is None else int(value)  # type: ignore[call-overload]


def _opt_float(value: object) -> float | None:
    return None if value is None else float(value)  # type: ignore[arg-type]


class CostMeter:
    """Estimates a call before it is sent and charges it after (paid models only)."""

    def __init__(self, price: Price, ledger: SpendLedger | None, *, provider: str, run_id: str):
        self.price = price
        self.ledger = ledger
        self.provider = provider
        self.run_id = run_id

    def estimate(self, prompt_chars: int, max_tokens: int) -> float:
        """Upper-bound-ish cost of a call: prompt from its length, output at max_tokens."""
        tokens = int(prompt_chars / CHARS_PER_TOKEN_ESTIMATE) + 1
        # A text can tokenize to about one token per character, so a prompt with
        # more characters than the long-prompt threshold may be billed at the
        # long rate: estimate it there.
        threshold = self.price.long_threshold
        long = threshold is not None and (tokens > threshold or prompt_chars > threshold)
        return self.price.cost(Usage(tokens, max_tokens), long=long)

    def charge_unknown(self, role: str, model: str, usd: float) -> float:
        """Record a call that may have been billed but reported no usage (e.g. a timeout)."""
        if self.ledger is not None:
            self.ledger.record(
                provider=self.provider,
                model=model,
                role=f"{role}:estimated",
                usage=Usage(0, 0),
                usd=usd,
                run_id=self.run_id,
            )
        return usd

    def charge(self, role: str, model: str, usage: Usage) -> float:
        usd = self.price.cost(usage)
        if self.ledger is not None:
            self.ledger.record(
                provider=self.provider,
                model=model,
                role=role,
                usage=usage,
                usd=usd,
                run_id=self.run_id,
            )
        return usd
