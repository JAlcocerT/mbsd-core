"""Portable motion-law descriptors for planar coordinate drives.

A motion law is pure data: it evaluates ``value(t)``, ``velocity(t)`` and
``acceleration(t)`` and serializes to a JSON-ready dictionary, so a driven
mechanism survives a ``to_json`` / ``from_json`` round trip. Arbitrary Python
callables remain available through ``coordinate_drive`` but are reported as
non-portable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

INTERPOLATIONS = ("cubic", "pchip", "linear")


class MotionLaw:
    """Base class for portable scalar motion laws."""

    kind = "motion_law"

    def value(self, t: float) -> float:
        raise NotImplementedError

    def velocity(self, t: float) -> float:
        raise NotImplementedError

    def acceleration(self, t: float) -> float:
        raise NotImplementedError

    def to_dict(self) -> dict[str, Any]:
        raise NotImplementedError


@dataclass(frozen=True)
class ConstantSpeed(MotionLaw):
    """``value(t) = start + rate * t``."""

    rate: float
    start: float = 0.0
    kind = "constant_speed"

    def __post_init__(self):
        object.__setattr__(self, "rate", _finite(self.rate, "rate"))
        object.__setattr__(self, "start", _finite(self.start, "start"))

    def value(self, t: float) -> float:
        return self.start + self.rate * t

    def velocity(self, t: float) -> float:
        return self.rate

    def acceleration(self, t: float) -> float:
        return 0.0

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "start": self.start, "rate": self.rate}


@dataclass(frozen=True)
class Polynomial(MotionLaw):
    """``value(t) = c0 + c1*t + c2*t**2 + ...`` with ascending coefficients."""

    coefficients: tuple[float, ...]
    kind = "polynomial"

    def __post_init__(self):
        coefficients = tuple(_finite(c, "coefficient") for c in self.coefficients)
        if not coefficients:
            raise ValueError("polynomial needs at least one coefficient")
        object.__setattr__(self, "coefficients", coefficients)

    def _eval(self, coefficients: np.ndarray, t: float) -> float:
        return float(np.polynomial.polynomial.polyval(t, coefficients)) if coefficients.size else 0.0

    def value(self, t: float) -> float:
        return self._eval(np.asarray(self.coefficients), t)

    def velocity(self, t: float) -> float:
        return self._eval(np.polynomial.polynomial.polyder(self.coefficients, 1), t)

    def acceleration(self, t: float) -> float:
        return self._eval(np.polynomial.polynomial.polyder(self.coefficients, 2), t)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "coefficients": list(self.coefficients)}


@dataclass(frozen=True)
class Tabulated(MotionLaw):
    """Interpolated sampled values.

    ``interpolation`` chooses how values between samples are produced:

    - ``"cubic"`` (default, the behaviour before 0.9.9): a not-a-knot cubic
      spline, C2. Between sparse samples it can overshoot the tabulated
      values, so a "hold" between two equal samples is not held.
    - ``"pchip"``: a monotone piecewise-cubic Hermite interpolant, C1. It never
      leaves the range of the two samples around ``t``, so holds stay held
      and steps do not overshoot. Velocity and acceleration are its
      derivatives (acceleration is discontinuous at the samples).
    - ``"linear"``: straight segments. Velocity is the segment slope; at an
      interior sample it is the mean of the two adjacent slopes (the central
      convention), at the end samples the one-sided slope. Acceleration is
      zero. The velocity jumps at every interior sample, so use it for
      kinematic inputs; for forward dynamics prefer ``"pchip"``.

    Evaluating outside ``[times[0], times[-1]]`` raises instead of
    extrapolating.
    """

    times: tuple[float, ...]
    values: tuple[float, ...]
    interpolation: str = "cubic"
    kind = "tabulated"

    def __post_init__(self):
        times = tuple(_finite(t, "time") for t in self.times)
        values = tuple(_finite(v, "value") for v in self.values)
        if len(times) < 2 or len(times) != len(values):
            raise ValueError("tabulated law needs at least two (time, value) samples")
        if not np.all(np.diff(times) > 0.0):
            raise ValueError("tabulated times must be strictly increasing")
        if self.interpolation not in INTERPOLATIONS:
            raise ValueError(
                f"tabulated interpolation must be one of {', '.join(INTERPOLATIONS)}, "
                f"got {self.interpolation!r}"
            )
        object.__setattr__(self, "times", times)
        object.__setattr__(self, "values", values)
        if self.interpolation == "cubic":
            curve = CubicSpline(times, values)
        elif self.interpolation == "pchip":
            curve = PchipInterpolator(times, values)
        else:
            curve = None
        object.__setattr__(self, "_spline", curve)
        object.__setattr__(self, "_slopes", np.diff(values) / np.diff(times))

    def _checked(self, t: float) -> float:
        if t < self.times[0] - 1e-12 or t > self.times[-1] + 1e-12:
            raise ValueError(
                f"tabulated law evaluated at t={t} outside "
                f"[{self.times[0]}, {self.times[-1]}]"
            )
        return t

    def value(self, t: float) -> float:
        t = self._checked(t)
        if self._spline is None:
            return float(np.interp(t, self.times, self.values))
        return float(self._spline(t))

    def velocity(self, t: float) -> float:
        t = self._checked(t)
        if self._spline is not None:
            return float(self._spline(t, 1))
        times, slopes = np.asarray(self.times), self._slopes
        knot = int(np.argmin(np.abs(times - t)))
        if abs(times[knot] - t) <= 1e-12 * max(1.0, abs(t)):
            if knot == 0:
                return float(slopes[0])
            if knot == len(times) - 1:
                return float(slopes[-1])
            return float(0.5 * (slopes[knot - 1] + slopes[knot]))
        segment = int(np.clip(np.searchsorted(times, t) - 1, 0, len(slopes) - 1))
        return float(slopes[segment])

    def acceleration(self, t: float) -> float:
        t = self._checked(t)
        if self._spline is None:
            return 0.0
        return float(self._spline(t, 2))

    @property
    def domain(self) -> tuple[float, float]:
        return self.times[0], self.times[-1]

    def to_dict(self) -> dict[str, Any]:
        payload = {"kind": self.kind, "times": list(self.times), "values": list(self.values)}
        if self.interpolation != "cubic":
            # Omitted for cubic, so every payload written before 0.9.9 is unchanged.
            payload["interpolation"] = self.interpolation
        return payload


def law_from_dict(payload: Mapping[str, Any]) -> MotionLaw:
    """Rebuild a motion law from its ``to_dict`` payload."""
    kind = payload.get("kind")
    if kind == "constant_speed":
        return ConstantSpeed(rate=payload["rate"], start=payload.get("start", 0.0))
    if kind == "polynomial":
        return Polynomial(tuple(payload["coefficients"]))
    if kind == "tabulated":
        return Tabulated(
            tuple(payload["times"]), tuple(payload["values"]),
            interpolation=payload.get("interpolation", "cubic"),
        )
    raise ValueError(f"unknown motion law kind: {kind!r}")


def uses_non_cubic_tables(payload: Any) -> bool:
    """True when a JSON-ready payload holds a tabulated law that is not cubic.

    Schemas written before 0.9.9 cannot express the interpolation choice, so
    producers emit the newer schema version only when this is true.
    """
    if isinstance(payload, Mapping):
        if payload.get("kind") == "tabulated" and payload.get("interpolation", "cubic") != "cubic":
            return True
        return any(uses_non_cubic_tables(item) for item in payload.values())
    if isinstance(payload, (list, tuple)):
        return any(uses_non_cubic_tables(item) for item in payload)
    return False


def _finite(value: Any, name: str) -> float:
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value
