"""Expose the public CLI names from each bot's package."""

from bot_definitions.adaptive_finance_bots import (
    ConservativeAdaptiveBot,
    FinanceAwareAdaptiveBot,
    LoanAwareAdaptiveBot,
)
from bot_definitions.market_reader import MarketReader
from bot_definitions.small_bid_bot import SmallBidBot
from bot_definitions.ultimate_bot import UltimateBot

__all__ = [
    "ConservativeAdaptiveBot",
    "FinanceAwareAdaptiveBot",
    "LoanAwareAdaptiveBot",
    "MarketReader",
    "SmallBidBot",
    "UltimateBot",
]
