"""Shared snapshots for the three Zilu bot test suites."""

from bots import BotInfo, PlayerInfo, SelfInfo
from constants import STANDARD_GEMS, AuctionType, GemType
from decks import VALUE_CHARTS
from immutable import FrozenMap
from lib import AuctionCard, MissionCard

BLUE = GemType.BLUE_CIRCLE


def _counts(overrides: dict[GemType, int] | None = None) -> FrozenMap[GemType, int]:
    values = {gem: 0 for gem in STANDARD_GEMS}
    if overrides:
        values.update(overrides)
    return FrozenMap(values)


def _player(
    player_id: int,
    coins: int,
    *,
    hidden_count: int = 0,
    won: FrozenMap[GemType, int] | None = None,
) -> PlayerInfo:
    return PlayerInfo(
        id=player_id,
        coins=coins,
        hidden_gem_count=hidden_count,
        revealed_gems=(),
        won_gems=won if won is not None else _counts(),
        auction_cards=(),
        mission_cards=(),
        invested_coins=0,
    )


def make_info(
    *,
    coins: int = 35,
    hidden: tuple[GemType, ...] = (),
    others: tuple[PlayerInfo, ...] | None = None,
    auction: AuctionCard | None = None,
    auction_gems: tuple[GemType, ...] = (BLUE,),
    display: dict[GemType, int] | None = None,
    unknown: dict[GemType, int] | None = None,
    chart_index: int = 0,
    previous: int | None = 2,
    missions: tuple[MissionCard, ...] = (),
    gems_remaining: int = 15,
    self_id: int = 0,
    won: FrozenMap[GemType, int] | None = None,
) -> BotInfo:
    opponents = others if others is not None else (
        _player(1, 35),
        _player(2, 35),
    )
    return BotInfo(
        self_player=SelfInfo(
            id=self_id,
            coins=coins,
            hidden_gem_count=len(hidden),
            revealed_gems=(),
            won_gems=won if won is not None else _counts(),
            auction_cards=(),
            mission_cards=(),
            invested_coins=0,
            hidden_gems=hidden,
        ),
        other_players=opponents,
        num_players=1 + len(opponents),
        round_number=3,
        current_auction=(
            auction
            if auction is not None
            else AuctionCard(AuctionType.AUCTION, 1)
        ),
        gem_deck_count=8,
        gems_remaining=gems_remaining,
        unknown_gems=_counts(unknown),
        auction_gems=auction_gems,
        value_display=_counts(display),
        previous_winner_id=previous,
        value_chart=VALUE_CHARTS[chart_index],
        available_missions=missions,
        auction_deck_count=10,
        auction_cards_remaining=FrozenMap(),
    )
