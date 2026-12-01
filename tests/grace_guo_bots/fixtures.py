"""Shared auction snapshot for the two Grace Guo bots."""

from collections import Counter

from bots import BotInfo, PlayerInfo, SelfInfo
from constants import STANDARD_GEMS, AuctionType
from decks import AUCTION_CARDS, VALUE_CHARTS
from immutable import FrozenMap
from lib import AuctionCard

BLUE, GREEN, PURPLE, YELLOW, PINK = STANDARD_GEMS


def view():
    empty = FrozenMap(dict.fromkeys(STANDARD_GEMS, 0))
    public = dict(
        coins=25,
        hidden_gem_count=4,
        revealed_gems=(),
        won_gems=empty,
        auction_cards=(),
        mission_cards=(),
        invested_coins=0,
    )
    auction = AuctionCard(AuctionType.AUCTION, 1)
    auctions = Counter(AUCTION_CARDS)
    auctions.subtract([auction])
    return BotInfo(
        self_player=SelfInfo(id=0, hidden_gems=(BLUE, GREEN, GREEN, PINK), **public),
        other_players=tuple(PlayerInfo(id=i, **public) for i in range(1, 4)),
        num_players=4,
        round_number=1,
        current_auction=auction,
        gem_deck_count=12,
        gems_remaining=14,
        unknown_gems=FrozenMap(dict(zip(STANDARD_GEMS, (5, 4, 5, 5, 5)))),
        auction_gems=(PURPLE, YELLOW),
        value_display=empty,
        previous_winner_id=None,
        value_chart=VALUE_CHARTS[0],
        available_missions=(),
        auction_deck_count=24,
        auction_cards_remaining=FrozenMap(+auctions),
    )
