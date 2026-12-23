"""Shadow-only incremental learning for stem candidate observations."""
from .scorer import OnlineScorer
from .localizer import WeakLocalizer

__all__ = ['OnlineScorer', 'WeakLocalizer']
