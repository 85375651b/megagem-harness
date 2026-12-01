"""Expose the public CLI names from each bot's package."""

from bot_definitions.adaptive_finance_bots import (
    ConservativeAdaptiveBot,
    FinanceAwareAdaptiveBot,
    LoanAwareAdaptiveBot,
)
from bot_definitions.grace_guo_bots.sampling_bot import SamplingBot
from bot_definitions.grace_guo_bots.valuation_bot import ValuationBot
from bot_definitions.market_reader import MarketReader
from bot_definitions.small_bid_bot import SmallBidBot
from bot_definitions.ultimate_bot import UltimateBot
from bot_definitions.yale_bot import YaleBot
from bot_definitions.ziluq1.adaptive_bot import AdaptiveBot
from bot_definitions.ziluq1.aggressive_bot import AggressiveBot
from bot_definitions.ziluq1.value_liquidity_bot import ValueLiquidityBot

__all__ = [
    "AdaptiveBot",
    "AggressiveBot",
    "ConservativeAdaptiveBot",
    "FinanceAwareAdaptiveBot",
    "LoanAwareAdaptiveBot",
    "MarketReader",
    "SamplingBot",
    "SmallBidBot",
    "UltimateBot",
    "ValuationBot",
    "ValueLiquidityBot",
    "YaleBot",
]
