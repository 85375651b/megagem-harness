"""Shared snapshots for testing UltimateBot specialists."""

from bots import BotInfo, PlayerInfo, SelfInfo
from constants import STANDARD_GEMS, AuctionType, GemType
from decks import VALUE_CHARTS
from immutable import FrozenMap
from lib import AuctionCard, MissionCard

BLUE, GREEN, PURPLE, YELLOW, PINK = STANDARD_GEMS
CHART_BY_NAME = {chart.name: chart for chart in VALUE_CHARTS}


def make_info(
    *,
    self_id: int = 0,
    coins: int = 20,
    hidden_gems: tuple[GemType, ...] = (BLUE, GREEN, PURPLE),
    self_won: dict[GemType, int] | None = None,
    others: tuple[PlayerInfo, ...] | None = None,
    round_number: int = 3,
    current_auction: AuctionCard | None = AuctionCard(AuctionType.AUCTION, 1),
    gem_deck_count: int = 10,
    unknown_gems: dict[GemType, int] | None = None,
    auction_gems: tuple[GemType, ...] = (BLUE, YELLOW),
    value_display: dict[GemType, int] | None = None,
    previous_winner_id: int | None = 1,
    chart_name: str = "A",
    available_missions: tuple[MissionCard, ...] = (),
    auction_cards_remaining: dict[AuctionCard, int] | None = None,
) -> BotInfo:
    if others is None:
        others = (
            PlayerInfo(
                id=1,
                coins=18,
                hidden_gem_count=3,
                revealed_gems=(),
                won_gems=FrozenMap({g: 0 for g in STANDARD_GEMS}),
                auction_cards=(),
                mission_cards=(),
                invested_coins=0,
            ),
            PlayerInfo(
                id=2,
                coins=15,
                hidden_gem_count=3,
                revealed_gems=(),
                won_gems=FrozenMap({g: 0 for g in STANDARD_GEMS}),
                auction_cards=(),
                mission_cards=(),
                invested_coins=0,
            ),
        )
    won_full = {g: 0 for g in STANDARD_GEMS}
    if self_won:
        won_full.update(self_won)
    unknown_full = {g: 3 for g in STANDARD_GEMS}
    if unknown_gems is not None:
        unknown_full = {g: unknown_gems.get(g, 0) for g in STANDARD_GEMS}
    disp_full = {g: 0 for g in STANDARD_GEMS}
    if value_display is not None:
        disp_full = {g: value_display.get(g, 0) for g in STANDARD_GEMS}
    if auction_cards_remaining is None:
        auction_cards_remaining = {
            AuctionCard(AuctionType.AUCTION, 1): 6,
            AuctionCard(AuctionType.AUCTION, 2): 2,
            AuctionCard(AuctionType.INVEST, 10): 1,
            AuctionCard(AuctionType.LOAN, 20): 1,
        }
    return BotInfo(
        self_player=SelfInfo(
            id=self_id,
            coins=coins,
            hidden_gem_count=len(hidden_gems),
            revealed_gems=(),
            won_gems=FrozenMap(won_full),
            auction_cards=(),
            mission_cards=(),
            invested_coins=0,
            hidden_gems=hidden_gems,
        ),
        other_players=others,
        num_players=1 + len(others),
        round_number=round_number,
        current_auction=current_auction,
        gem_deck_count=gem_deck_count,
        gems_remaining=gem_deck_count + len(auction_gems),
        unknown_gems=FrozenMap(unknown_full),
        auction_gems=auction_gems,
        value_display=FrozenMap(disp_full),
        previous_winner_id=previous_winner_id,
        value_chart=CHART_BY_NAME[chart_name],
        available_missions=available_missions,
        auction_deck_count=sum(auction_cards_remaining.values()),
        auction_cards_remaining=FrozenMap(auction_cards_remaining),
    )
