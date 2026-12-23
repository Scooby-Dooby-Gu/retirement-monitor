"""Every module in this folder is imported here so its @register runs. Add new strategies to the list."""
from . import absorption, drawdown_control, trend_ensemble, turbulence, vol_target  # noqa: F401
