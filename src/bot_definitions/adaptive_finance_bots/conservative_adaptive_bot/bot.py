"""Define the ConservativeAdaptiveBot entry."""

from ..core import EVCore


class ConservativeAdaptiveBot(EVCore):
    """Full strategy with conservative pacing; flat-rate financing rules."""

    use_missions = True
    use_surplus = True
    smart_reveal = True
    use_pacing = True
    use_financing = True
    adaptive_opp = True
    lam0 = 0.7
    opp_prior_ratio = 0.7
