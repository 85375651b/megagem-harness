"""Define the LoanAwareAdaptiveBot entry."""

from ..conservative_adaptive_bot import ConservativeAdaptiveBot


class LoanAwareAdaptiveBot(ConservativeAdaptiveBot):
    """Adds liquidity-priced loans: pay for coins exactly when scarce."""

    loan_v2 = True
