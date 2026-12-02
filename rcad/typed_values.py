"""Typed values, without Qt: lengths with units, maths and variables, angles in degrees, whole
counts; and the typed text a dimension keeps so it follows the variables it names."""
from __future__ import annotations

import math
import re

from .expression_eval import _evaluate_expression
from .units import MM, Unit

UNIT_MM = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4, '"': 25.4, "ft": 304.8}

# A number directly followed by a unit, e.g. `2in`, `5 cm`, `1.5"`. The
# lookarounds keep `3min` or `x2m` from being read as a unit suffix.
_NUM = r'(?<![\w.])((?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)'
_NUM_UNIT = re.compile(_NUM + r'\s*(mm|cm|m|in|ft|")(?![A-Za-z_\d])')
_NUM_DEG = re.compile(_NUM + r'\s*(?:°|deg)(?![A-Za-z_\d])')



def _evaluate(text: str, expr: str, names: dict[str, float]) -> float:
    try:
        value = _evaluate_expression(expr, names)
    except (SyntaxError, ZeroDivisionError, OverflowError, TypeError) as error:
        raise ValueError(f"Invalid value: {text}") from error
    if not math.isfinite(value):
        raise ValueError(f"Invalid value: {text}")
    return value


def parse_length(text: str, unit: Unit, variables: dict[str, float] | None = None) -> float:
    """Evaluate typed length text and return millimetres. Raises ValueError."""
    text = text.strip()
    if not text:
        raise ValueError("Empty value")
    # Work in display units: unit-suffixed numbers and variables (mm) are converted.
    expr = _NUM_UNIT.sub(lambda m: f"({m.group(1)}*{UNIT_MM[m.group(2)] / unit.mm!r})", text)
    names = {k: float(v) / unit.mm for k, v in (variables or {}).items()}
    return _evaluate(text, expr, names) * unit.mm


def parse_angle(text: str, variables: dict[str, float] | None = None) -> float:
    """Evaluate typed angle text (degrees; `°` or `deg` allowed) and return degrees."""
    text = text.strip()
    if not text:
        raise ValueError("Empty value")
    expr = _NUM_DEG.sub(lambda m: m.group(1), text)
    return _evaluate(text, expr, {k: float(v) for k, v in (variables or {}).items()})


def parse_count(text: str, variables: dict[str, float] | None = None) -> float:
    """Evaluate typed text that must come to a whole number (how many of something)."""
    text = text.strip()
    if not text:
        raise ValueError("Empty value")
    v = _evaluate(text, text, {k: float(val) for k, val in (variables or {}).items()})
    if abs(v - round(v)) > 1e-9:
        raise ValueError("Needs a whole number")
    return float(round(v))


def parse_ratio(text: str, variables: dict[str, float] | None = None) -> float:
    """Evaluate typed text that is a plain number (a scale factor; `150%` allowed)."""
    text = text.strip()
    if not text:
        raise ValueError("Empty value")
    expr = re.sub(r"%", "/100", text)
    return _evaluate(text, expr, {k: float(v) for k, v in (variables or {}).items()})


def format_angle(deg: float) -> str:
    return f"{round(deg, 2):g}°"


_BARE_NUM = re.compile(_NUM + r'(?![\d.eE])(?!\s*(?:mm|cm|m|in|ft|"|°|deg)(?![A-Za-z_\d]))')


def names_variable(text: str, variables: dict) -> bool:
    """Whether typed text uses one of the variables (so a dimension should keep the text)."""
    return any(re.search(rf"(?<![\w.]){re.escape(n)}(?!\w)", text) for n in variables)


def keepable(text: str, unit: Unit, quantity: str = "length") -> str:
    """Typed text made to mean the same in any display unit: a bare number in a length gets the
    unit it was typed in (`wall + 2` in inches becomes `wall + 2in`)."""
    text = text.strip()
    if quantity != "length" or unit.mm == 1.0:
        return text
    return _BARE_NUM.sub(lambda m: m.group(1) + unit.name, text)


def evaluate_kept(text: str, variables: dict, quantity: str = "length") -> float:
    """The value of text kept by `keepable` (mm or degrees). Raises ValueError."""
    if quantity == "angle":
        return parse_angle(text, variables)
    return parse_length(text, MM, variables)
