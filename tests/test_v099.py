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


# --- 3. Equal-and-opposite torque pairs ---------------------------------------

from mbsd.spatial import (  # noqa: E402
    Pose3D, Quaternion, RigidBodyPairTorque, validate_constrained_result_payload,
)


def _two_free_bodies():
    m = Mechanism.spatial()
    a = m.body("a", mass=2.0, inertia=(0.10, 0.20, 0.30), pose=Pose3D((0.3, 0.0, 0.0), Quaternion.identity()))
    b = m.body("b", mass=1.0, inertia=(0.05, 0.07, 0.04), pose=Pose3D((-0.4, 0.2, 0.1), Quaternion.identity()))
    return m, a, b


def _torque_law(t, poses, velocities, omegas):
    return (0.3 * np.sin(3.0 * t), 0.2 * np.cos(2.0 * t), -0.1)


def _angular_momentum(m, result):
    masses = np.array([body.mass for body in m._bodies])
    momentum = np.einsum("b,tbi->tbi", masses, result.linear_velocity)
    total = np.cross(result.center_of_mass_position, momentum).sum(axis=1)
    for step, poses in enumerate(result.poses):
        for index, pose in enumerate(poses):
            spin = result.inertia_tensor_body[index] @ result.angular_velocity_body[step, index]
            total[step] += pose.rotation.to_rotation_matrix() @ spin
    return total


def test_torque_pair_is_equal_and_opposite_and_conserves_angular_momentum():
    m, a, b = _two_free_bodies()
    pair = m.pair_torque(a, b, _torque_law, name="twist")
    assert isinstance(pair, RigidBodyPairTorque)
    times = np.linspace(0.0, 2.0, 81)
    result = m.simulate(
        times, interactions=[pair],
        linear_velocity0={"a": (0.1, 0.0, 0.0), "b": (-0.2, 0.0, 0.0)},
        angular_velocity0_body={"a": (0.0, 1.0, 0.5)},
        rtol=1e-11, atol=1e-13,
    )
    expected = np.array([_torque_law(t, None, None, None) for t in times])
    assert np.allclose(result.interaction_torque_world[:, 0], expected)
    for step, poses in enumerate(result.poses):
        on_a = poses[0].rotation.to_rotation_matrix() @ result.applied_torque_body[step, 0]
        on_b = poses[1].rotation.to_rotation_matrix() @ result.applied_torque_body[step, 1]
        assert np.allclose(on_a, expected[step]) and np.allclose(on_b, -expected[step])
    momentum = _angular_momentum(m, result)
    assert np.max(np.abs(momentum - momentum[0])) < 1e-9
    assert m.check(result).passed


def test_one_sided_torque_breaks_the_balance_that_the_pair_keeps():
    m, a, b = _two_free_bodies()
    load = m.rigid_body_load(a, torque=(0.0, 0.0, -0.1), torque_frame="world")
    result = m.simulate(np.linspace(0.0, 1.0, 11), loads=[load], rtol=1e-11, atol=1e-13)
    momentum = _angular_momentum(m, result)
    assert abs((momentum[-1] - momentum[0])[2] + 0.1) < 1e-8  # the missing reaction shows up


def test_revolute_spring_damper_matches_the_damped_oscillator():
    stiffness, damping, inertia, theta0 = 4.0, 0.12, 0.05, 0.3
    m = Mechanism.spatial()
    ground = m.ground()
    rotor = m.body(
        "rotor", mass=1.0, inertia=(0.2, 0.2, inertia),
        pose=Pose3D((0.0, 0.0, 0.0), Quaternion.from_axis_angle((0.0, 0.0, 1.0), theta0)),
    )
    m.revolute(ground, rotor, name="hinge")

    def spring_damper(t, poses, velocities, omegas):
        w, _, _, z = poses[1].rotation.as_array()
        angle = 2.0 * np.arctan2(z, w)
        rate = (poses[1].rotation.to_rotation_matrix() @ omegas[1])[2]
        return (0.0, 0.0, stiffness * angle + damping * rate)  # on the ground; the rotor gets the negative

    times = np.linspace(0.0, 3.0, 301)
    result = m.simulate(times, interactions=[m.pair_torque(ground, rotor, spring_damper, name="hinge-spring")], rtol=1e-11, atol=1e-13)
    angle = np.array([2.0 * np.arctan2(pose[1].rotation.z, pose[1].rotation.w) for pose in result.poses])
    natural = np.sqrt(stiffness / inertia)
    zeta = damping / (2.0 * np.sqrt(stiffness * inertia))
    damped = natural * np.sqrt(1.0 - zeta**2)
    exact = theta0 * np.exp(-zeta * natural * times) * (
        np.cos(damped * times) + zeta * natural / damped * np.sin(damped * times)
    )
    assert np.max(np.abs(angle - exact)) < 1e-7
    # The ground carries the reaction: hinge reaction moment plus the pair's torque on it cancel.
    on_ground = result.reaction_torque_body[:, 0, 2] + result.applied_torque_body[:, 0, 2]
    assert np.max(np.abs(on_ground)) < 1e-8


def test_torque_pair_payload_round_trips_and_rejects_tampering():
    m, a, b = _two_free_bodies()
    result = m.simulate(np.linspace(0.0, 0.5, 6), interactions=[m.pair_torque(a, b, (0.0, 0.1, 0.0), name="constant")])
    payload = json.loads(json.dumps(m.constrained_result_to_dict(result)))
    assert payload["schema_version"] == 4
    assert validate_constrained_result_payload(payload)["interaction_torque_world"] == payload["interaction_torque_world"]
    tampered = json.loads(json.dumps(payload))
    tampered["interaction_torque_world"][2][0][1] = 0.2
    with pytest.raises(ValueError, match="excitation_id"):
        validate_constrained_result_payload(tampered)


# --- 1. Cheaper constraint bias -----------------------------------------------

from mbsd import Polynomial  # noqa: E402
from mbsd.spatial.constrained import _constraint_bias  # noqa: E402


def _every_joint_kind():
    m = Mechanism.spatial()
    ground = m.ground()
    tilt = Quaternion.from_axis_angle((1.0, 1.0, 0.0), 0.4)
    a = m.body("a", mass=1.5, inertia=(0.1, 0.2, 0.25), center_of_mass=(0.05, 0.0, 0.02))
    b = m.body("b", mass=1.0, inertia=(0.05, 0.06, 0.07), center_of_mass=(0.0, 0.1, 0.0))
    c = m.body("c", mass=0.7, inertia=(0.03, 0.04, 0.05))
    d = m.body("d", mass=0.5, inertia=(0.02, 0.02, 0.03))
    m.revolute(ground, a, frame_i=Pose3D((0.0, 0.0, 0.1), tilt), name="hinge")
    m.spherical(a, b, point_i=(0.3, 0.0, 0.0), point_j=(0.0, -0.2, 0.0), name="ball")
    m.fixed(b, c, frame_i=Pose3D((0.1, 0.1, 0.0), tilt), name="weld")
    m.parallel_axes(ground, d, name="keep")
    m.revolute_drive("hinge", law=Polynomial((0.0, 0.5, 0.3)), name="spin")
    m.coordinate_drive(d, "x", law=Polynomial((0.0, 0.2, -0.4, 0.1)), name="push")
    return m


def test_central_bias_agrees_with_richardson_for_every_joint_kind():
    m = _every_joint_kind()
    rng = np.random.default_rng(3)
    for _ in range(20):
        poses = tuple(
            Pose3D(rng.normal(size=3) * 0.3, Quaternion.from_axis_angle(rng.normal(size=3), rng.uniform(-2.5, 2.5)))
            for _ in range(m.nbody)
        )
        velocity, omega = rng.normal(size=(m.nbody, 3)) * 2.0, rng.normal(size=(m.nbody, 3)) * 5.0
        t = float(rng.uniform(0.0, 2.0))
        central = _constraint_bias(m, poses, t, velocity, omega, "central")
        richardson = _constraint_bias(m, poses, t, velocity, omega, "richardson")
        scale = max(1.0, float(np.max(np.abs(richardson))))
        assert np.max(np.abs(central - richardson)) <= 1e-6 * scale


def test_both_bias_modes_give_the_same_motion_and_are_recorded():
    m = _every_joint_kind()
    times = np.linspace(0.0, 0.5, 6)
    central = m.simulate(times, gravity_world=(0.0, 0.0, -9.81), rtol=1e-10, atol=1e-12)
    reference = m.simulate(times, gravity_world=(0.0, 0.0, -9.81), rtol=1e-10, atol=1e-12, constraint_bias="richardson")
    assert np.max(np.abs(central.center_of_mass_position - reference.center_of_mass_position)) < 1e-7
    assert np.max(np.abs(central.multipliers - reference.multipliers)) < 1e-5 * max(1.0, np.max(np.abs(reference.multipliers)))
    assert central.provenance["constraint_bias"] == "central"
    assert reference.provenance["constraint_bias"] == "richardson"
    assert central.simulation_id != reference.simulation_id
    assert m.check(central).passed
    for result in (central, reference):
        validate_constrained_result_payload(json.loads(json.dumps(m.constrained_result_to_dict(result))))


def test_unknown_bias_mode_is_rejected():
    with pytest.raises(ValueError, match="constraint_bias"):
        _two_free_bodies()[0].simulate(np.linspace(0.0, 0.1, 3), constraint_bias="analytic")


def test_counted_rows_match_the_evaluated_residual_for_every_joint_kind():
    m = _every_joint_kind()
    poses = m._initial_poses()
    assert m._constraint_row_count() == len(m.constraint_residual(poses, 0.3))
    assert len(m.constraint_time_derivative(poses, 0.3)) == len(m.constraint_residual(poses, 0.3))
    assert len(m.constraint_second_time_derivative(poses, 0.3)) == len(m.constraint_residual(poses, 0.3))
