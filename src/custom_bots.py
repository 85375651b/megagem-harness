"""Expose the public CLI names from each bot's package."""

from bot_definitions.market_reader import MarketReader
from bot_definitions.small_bid_bot import SmallBidBot
from bot_definitions.ultimate_bot import UltimateBot

__all__ = [
    "MarketReader",
    "SmallBidBot",
    "UltimateBot",
]
