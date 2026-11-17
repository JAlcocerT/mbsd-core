"""v0.9.9 additions requested by the vehicle studies (shorts #12-#39).

Each test is an analytical or invariant check that does not depend on a
vehicle model: the studies are the evidence, not the test fixtures.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from mbsd import Mechanism, Tabulated
from mbsd.planar.export import mechanism_from_dict
from mbsd.spatial import SpatialMechanism

# --- 5. Non-overshooting tabulated motion laws --------------------------------

# Short #38: a steer meant to be held at 1 deg, authored at sparse points.
HOLD_TIMES = (0.0, 0.05, 0.2, 5.0)
HOLD_VALUES = (0.0, 1.0, 1.0, 1.0)


def _samples(law, count=20001):
    grid = np.linspace(law.times[0], law.times[-1], count)
    return grid, np.array([law.value(t) for t in grid])


def test_cubic_default_is_unchanged_and_still_overshoots():
    law = Tabulated(HOLD_TIMES, HOLD_VALUES)
    assert law.interpolation == "cubic"
    assert law.to_dict() == {"kind": "tabulated", "times": list(HOLD_TIMES), "values": list(HOLD_VALUES)}
    _, values = _samples(law)
    assert values.max() > 1.0 + 0.1  # the reason the other modes exist


@pytest.mark.parametrize("interpolation", ["pchip", "linear"])
def test_monotone_modes_stay_inside_the_tabulated_envelope(interpolation):
    law = Tabulated(HOLD_TIMES, HOLD_VALUES, interpolation=interpolation)
    _, values = _samples(law)
    assert values.min() >= min(HOLD_VALUES) - 1e-15
    assert values.max() <= max(HOLD_VALUES) + 1e-15
    assert law.value(0.1) == pytest.approx(1.0, abs=1e-15)
    assert law.value(3.0) == pytest.approx(1.0, abs=1e-15)


def test_pchip_never_leaves_each_interval_for_random_monotone_steps():
    rng = np.random.default_rng(7)
    times = np.cumsum(rng.uniform(0.01, 1.0, 40))
    values = np.cumsum(rng.choice([0.0, 1.0], 40) * rng.uniform(0.1, 2.0, 40))
    law = Tabulated(tuple(times), tuple(values), interpolation="pchip")
    for left in range(len(times) - 1):
        grid = np.linspace(times[left], times[left + 1], 50)
        inside = np.array([law.value(t) for t in grid])
        lo, hi = sorted((values[left], values[left + 1]))
        assert inside.min() >= lo - 1e-12 and inside.max() <= hi + 1e-12


def test_pchip_derivatives_are_the_derivatives_of_its_value():
    times = tuple(np.linspace(0.0, 2.0, 9))
    law = Tabulated(times, tuple(np.sin(np.asarray(times))), interpolation="pchip")
    h = 1e-6
    for t in (0.13, 0.6, 1.37, 1.9):
        assert law.velocity(t) == pytest.approx((law.value(t + h) - law.value(t - h)) / (2 * h), rel=1e-6, abs=1e-8)
        assert law.acceleration(t) == pytest.approx(
            (law.velocity(t + h) - law.velocity(t - h)) / (2 * h), rel=1e-5, abs=1e-6
        )


def test_linear_velocity_convention():
    law = Tabulated((0.0, 1.0, 3.0), (0.0, 2.0, 0.0), interpolation="linear")
    assert law.velocity(0.5) == pytest.approx(2.0)
    assert law.velocity(2.0) == pytest.approx(-1.0)
    assert law.velocity(1.0) == pytest.approx(0.5)  # mean of 2 and -1 at an interior sample
    assert law.velocity(0.0) == pytest.approx(2.0)  # one-sided at the ends
    assert law.velocity(3.0) == pytest.approx(-1.0)
    assert law.acceleration(0.5) == 0.0


def test_unknown_interpolation_is_rejected():
    with pytest.raises(ValueError, match="interpolation"):
        Tabulated((0.0, 1.0), (0.0, 1.0), interpolation="akima")


def _spatial_with(interpolation):
    m = Mechanism.spatial()
    m.ground()
    body = m.body("slider")
    m.coordinate_drive(body, "x", law=Tabulated(HOLD_TIMES, HOLD_VALUES, interpolation=interpolation), name="x")
    return m


def test_spatial_model_version_follows_the_features_used():
    cubic = _spatial_with("cubic").to_dict()
    pchip = _spatial_with("pchip").to_dict()
    assert cubic["schema_version"] == 4  # unchanged bytes for every pre-0.9.9 model
    assert pchip["schema_version"] == 5
    rebuilt = SpatialMechanism.from_dict(json.loads(json.dumps(pchip)))
    assert rebuilt._drives[0].law.interpolation == "pchip"
    assert rebuilt.model_id() == _spatial_with("pchip").model_id()
    downgraded = dict(pchip, schema_version=4)
    with pytest.raises(ValueError, match="schema_version 5"):
        SpatialMechanism.from_dict(downgraded)


def test_planar_mechanism_version_follows_the_features_used():
    def build(interpolation):
        m = Mechanism.planar()
        ground = m.ground()
        slider = m.body("slider", mass=1.0, inertia=0.1)
        m.slider(ground, slider, axis=(1.0, 0.0))
        m.coordinate_drive(slider, "x", law=Tabulated(HOLD_TIMES, HOLD_VALUES, interpolation=interpolation))
        return m

    assert build("cubic").to_dict()["schema_version"] == 3
    payload = build("linear").to_dict()
    assert payload["schema_version"] == 4
    assert mechanism_from_dict(json.loads(json.dumps(payload))).to_dict() == payload
    with pytest.raises(Exception, match="schema_version 4"):
        mechanism_from_dict(dict(payload, schema_version=3))


@pytest.mark.parametrize("interpolation", ["pchip", "linear"])
def test_drive_derivative_checks_accept_the_new_modes_at_every_sample(interpolation):
    drive = _spatial_with(interpolation)._drives[0]
    for t in (*HOLD_TIMES, 0.1, 1.0):
        assert drive.validate_derivative(t) in {"validated", "inconclusive"}


@pytest.mark.parametrize("interpolation", ["pchip", "linear"])
def test_planar_kinematics_follows_the_table_at_its_samples(interpolation):
    m = Mechanism.planar()
    ground = m.ground()
    slider = m.body("slider", mass=1.0, inertia=0.1)
    m.slider(ground, slider, axis=(1.0, 0.0))
    m.coordinate_drive(slider, "x", law=Tabulated(HOLD_TIMES, HOLD_VALUES, interpolation=interpolation))
    result = m.solve_kinematics(np.array(HOLD_TIMES))
    assert np.allclose(result.q[3], HOLD_VALUES, atol=1e-10)
