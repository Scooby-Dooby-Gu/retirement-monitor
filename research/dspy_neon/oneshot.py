"""The one-shot SELL/HOLD prompt (retire/decide.py, v2) as a DSPy program on Gemini 4 Neon.

Not live since 2026-12-18 (the Neon agent reviews every alert), but it is one call per alert, so it is the cheap
place to try an optimiser and see how far the metric moves before spending on the agent. The signature's
instructions start as decide.system_prompt() and its input is decide.render_prompt(), the exact live text; DSPy
adds its own field formatting around them, so even the unoptimised program is not byte-identical to the live call.
Score it here (`eval --target oneshot`) before comparing it with anything.
"""
from __future__ import annotations

from typing import Literal

import dspy
import pandas as pd

from retire import decide, providers
from retire.config import Settings

from . import cases as cases_mod
from . import metric


class OneShot(dspy.Signature):
    """(replaced by decide.system_prompt() in program())"""

    alert: str = dspy.InputField(desc="the alert, the news and the position, as the live prompt states them")
    decision: Literal["SELL", "HOLD"] = dspy.OutputField()
    p_sell: float = dspy.OutputField(desc=decide.Decision.model_fields["p_sell"].description)
    reasoning: str = dspy.OutputField(desc=decide.Decision.model_fields["reasoning"].description)


def program() -> dspy.Module:
    return dspy.Predict(OneShot.with_instructions(decide.system_prompt()))


def neon_lm(settings: Settings) -> dspy.LM:
    """Gemini 4 Neon on Google's API through LiteLLM, as config decisions.models.gemini_neon sets it."""
    m = ((settings.raw.get("decisions") or {}).get("models") or {}).get("gemini_neon") or {}
    return dspy.LM(f"gemini/{m.get('model', 'gemini-4-neon')}", api_key=providers.require_key("gemini"),
                   reasoning_effort=m.get("effort", "low"), max_tokens=int(m.get("max_tokens", 4000)),
                   temperature=None, cache=False)


def reflection_lm() -> dspy.LM:
    """Opus 5.5 writes the prompt rewrites (it already writes the agent's lessons)."""
    return dspy.LM("anthropic/claude-opus-5-5", api_key=providers.require_key("anthropic"), max_tokens=16000,
                   temperature=None, cache=False)


def examples(settings: Settings, cases: list[cases_mod.Case], closes: pd.DataFrame) -> list[dspy.Example]:
    out = []
    for c in cases:
        ctx = decide.build_context(settings, c.alert, closes)
        out.append(dspy.Example(alert=decide.render_prompt(ctx), case=c).with_inputs("alert"))
    return out


def make_metric(settings: Settings):
    """DSPy/GEPA metric: dspy.Prediction(score, feedback) from the risk score of the call."""

    def risk_metric(gold, pred, trace=None, pred_name=None, pred_trace=None, program_trace=None):
        dec = getattr(pred, "decision", None)
        if dec not in ("SELL", "HOLD"):
            return dspy.Prediction(score=0.0, feedback=f"Score 0. No valid decision ({dec!r}).")
        s, fb = metric.score(cases_mod.row_for(gold.case, settings, "oneshot", dec, 1.0 if dec == "SELL" else 0.0,
                                               getattr(pred, "p_sell", None)))
        return dspy.Prediction(score=s, feedback=fb)

    return risk_metric
