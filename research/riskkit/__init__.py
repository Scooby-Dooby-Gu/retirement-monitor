"""riskkit (research only, nothing here changes alerts or emails): risk-management strategies from the research literature, one tested module per paper."""
from .base import PaperRef, Strategy
from .registry import all_strategies, get, register

__all__ = ["PaperRef", "Strategy", "register", "get", "all_strategies"]
