"""Define the FinanceAwareAdaptiveBot entry."""

from ..conservative_adaptive_bot import ConservativeAdaptiveBot


class FinanceAwareAdaptiveBot(ConservativeAdaptiveBot):
    """Adds shadow-priced investment lock-in on top of liquidity loans."""

    invest_v2 = True
    loan_v2 = True
