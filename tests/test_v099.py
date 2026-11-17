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


def _as_spatial_model_v4(payload):
    """Relabel a v5 payload as v4 with v4 headers, leaving its v5-only content."""
    v4 = json.loads(json.dumps(payload))
    headers = Mechanism.spatial().to_dict()
    v4.update(schema_version=4, conventions=headers["conventions"], capabilities=headers["capabilities"])
    return v4


def test_spatial_model_version_follows_the_features_used():
    cubic = _spatial_with("cubic").to_dict()
    pchip = _spatial_with("pchip").to_dict()
    assert cubic["schema_version"] == 4  # unchanged bytes for every pre-0.9.9 model
    assert pchip["schema_version"] == 5
    rebuilt = SpatialMechanism.from_dict(json.loads(json.dumps(pchip)))
    assert rebuilt._drives[0].law.interpolation == "pchip"
    assert rebuilt.model_id() == _spatial_with("pchip").model_id()
    with pytest.raises(ValueError, match="schema_version 5"):
        SpatialMechanism.from_dict(_as_spatial_model_v4(pchip))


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


# --- 4. Spatial prismatic joint -----------------------------------------------

from mbsd.spatial import PrismaticJoint3D, SpatialPrismaticDrive  # noqa: E402
from mbsd.spatial.kinematics import _perturb_pose, joint_residual_jacobian, prismatic_joint_displacement  # noqa: E402

GRAVITY = np.array((0.0, 0.0, -9.81))


def _random_rotation(rng):
    return Quaternion.from_axis_angle(rng.normal(size=3), rng.uniform(-1.2, 1.2))


def test_prismatic_jacobian_is_analytic_and_has_five_independent_rows():
    rng = np.random.default_rng(11)
    for body_i in (0, None):
        poses = (Pose3D(rng.normal(size=3), _random_rotation(rng)), Pose3D(rng.normal(size=3), _random_rotation(rng)))
        frame_i = Pose3D(rng.normal(size=3) * 0.2, _random_rotation(rng))
        target = frame_i.rotation if body_i is None else poses[0].rotation.compose(frame_i.rotation)
        frame_j = Pose3D(rng.normal(size=3) * 0.2, poses[1].rotation.inverse().compose(target).compose(
            Quaternion.from_axis_angle((1.0, 2.0, 3.0), 0.05)))
        joint = PrismaticJoint3D("slide", body_i, 1, frame_i, frame_j)
        analytic = joint_residual_jacobian(joint, poses)
        numeric = np.zeros_like(analytic)
        for body in range(2):
            for coordinate in range(6):
                plus, minus = list(poses), list(poses)
                plus[body] = _perturb_pose(poses[body], coordinate, 1e-6)
                minus[body] = _perturb_pose(poses[body], coordinate, -1e-6)
                numeric[:, 6 * body + coordinate] = (joint.residual(tuple(plus)) - joint.residual(tuple(minus))) / 2e-6
        assert np.max(np.abs(analytic - numeric)) < 1e-8
        assert np.linalg.matrix_rank(analytic) == 5


def _incline(angle=0.4, drive=None):
    m = Mechanism.spatial()
    ground = m.ground()
    # Slide axis: frame-i local Z turned to point down the incline in the x-z plane.
    tilt = Quaternion.from_axis_angle((0.0, 1.0, 0.0), np.pi / 2 + angle)
    block = m.body("block", mass=2.0, inertia=(0.1, 0.2, 0.3), pose=Pose3D((0.0, 0.0, 0.0), tilt))
    joint = m.prismatic(ground, block, frame_i=Pose3D((0.0, 0.0, 0.0), tilt), name="rail")
    if drive is not None:
        m.prismatic_drive(joint, law=drive, name="push")
    axis = tilt.rotate((0.0, 0.0, 1.0))
    return m, joint, axis


def test_block_slides_down_an_incline_at_g_sin_alpha():
    m, joint, axis = _incline()
    assert m.validate(np.linspace(0.0, 1.0, 11)).degrees_of_freedom == 1
    times = np.linspace(0.0, 1.0, 11)
    result = m.simulate(times, gravity_world=GRAVITY, rtol=1e-11, atol=1e-13)
    along = float(GRAVITY @ axis)
    displacement = np.array([prismatic_joint_displacement(joint, poses) for poses in result.poses])
    assert np.max(np.abs(displacement - 0.5 * along * times**2)) < 1e-9
    # The rail only pushes across the axis and holds the orientation.
    reaction = result.reaction_force_world[:, 1]
    assert np.max(np.abs(reaction @ axis)) < 1e-9
    assert np.allclose(reaction, 2.0 * (along * axis - GRAVITY), atol=1e-8)
    assert np.max(np.abs(result.angular_velocity_body[:, 1])) < 1e-10
    assert m.check(result).passed


def test_prismatic_drive_follows_its_law_and_reports_the_axial_force():
    law = Polynomial((0.0, 0.1, 0.6, -0.2))
    m, joint, axis = _incline(drive=law)
    assert isinstance(m._prismatic_drives[0], SpatialPrismaticDrive)
    times = np.linspace(0.0, 1.0, 11)
    result = m.simulate(times, gravity_world=GRAVITY, rtol=1e-11, atol=1e-13)
    displacement = np.array([prismatic_joint_displacement(joint, poses) for poses in result.poses])
    assert np.max(np.abs(displacement - np.array([law.value(t) for t in times]))) < 1e-9
    effort = m.drive_efforts(result)["push"]
    expected = 2.0 * (np.array([law.acceleration(t) for t in times]) - GRAVITY @ axis)
    assert effort["effort_units"] == "N"
    assert np.max(np.abs(effort["effort"] - expected)) < 1e-6
    payload = json.loads(json.dumps(m.constrained_result_to_dict(result)))
    assert [row["kind"] for row in payload["constraint_layout"]][-1] == "prismatic_drive"
    validate_constrained_result_payload(payload)
    kinematic = m.solve_kinematics(times)
    assert np.max(np.abs(kinematic.linear_velocity[:, 1] @ axis - [law.velocity(t) for t in times])) < 1e-9


def test_rack_emulation_of_short_37_matches_the_native_joint():
    law = Polynomial((0.0, 0.05, 0.3))
    times = np.linspace(0.0, 1.0, 11)
    rack_mass, marker_mass = 3.0, 0.2

    native = Mechanism.spatial()
    ground = native.ground()
    rack = native.body("rack", mass=rack_mass, inertia=(0.1, 0.01, 0.1))
    slide = native.prismatic(ground, rack, frame_i=Pose3D((0.0, 0.0, 0.0), Quaternion.from_axis_angle((1.0, 0.0, 0.0), -np.pi / 2)),
                             frame_j=Pose3D((0.0, 0.0, 0.0), Quaternion.from_axis_angle((1.0, 0.0, 0.0), -np.pi / 2)), name="rack")
    native.prismatic_drive(slide, law=law, name="steer")
    native_result = native.simulate(times, gravity_world=GRAVITY, rtol=1e-11, atol=1e-13)

    # #37: tilt held by parallel_axes, x and z held by drives, yaw held by a
    # marker body on a fixed joint whose y is driven with the rack.
    emulated = Mechanism.spatial()
    ground = emulated.ground()
    rack = emulated.body("rack", mass=rack_mass, inertia=(0.1, 0.01, 0.1))
    marker = emulated.body("marker", mass=marker_mass, inertia=(1e-3, 1e-3, 1e-3), pose=Pose3D((0.5, 0.0, 0.0), Quaternion.identity()))
    emulated.parallel_axes(ground, rack, name="tilt")
    emulated.fixed(rack, marker, frame_i=Pose3D((0.5, 0.0, 0.0), Quaternion.identity()), name="marker-weld")
    emulated.coordinate_drive(rack, "x", law=Polynomial((0.0,)), name="hold-x")
    emulated.coordinate_drive(rack, "z", law=Polynomial((0.0,)), name="hold-z")
    emulated.coordinate_drive(rack, "y", law=law, name="steer")
    emulated.coordinate_drive(marker, "y", law=law, name="yaw-lock")
    emulated_result = emulated.simulate(times, gravity_world=GRAVITY, rtol=1e-11, atol=1e-13)

    native_y = native_result.center_of_mass_position[:, 1, 1]
    assert np.max(np.abs(native_y - emulated_result.center_of_mass_position[:, 1, 1])) < 1e-9
    assert np.max(np.abs(native_y - [law.value(t) for t in times])) < 1e-9
    acceleration = np.array([law.acceleration(t) for t in times])
    native_force = native.drive_efforts(native_result)["steer"]["effort"]
    efforts = emulated.drive_efforts(emulated_result)
    emulated_force = efforts["steer"]["effort"] + efforts["yaw-lock"]["effort"]
    assert np.max(np.abs(native_force - rack_mass * acceleration)) < 1e-6
    assert np.max(np.abs(emulated_force - (rack_mass + marker_mass) * acceleration)) < 1e-6
    # The native model needs 2 bodies and 2 constraint groups instead of 3 bodies and 7.
    assert len(native.constraint_layout()) == 6 + 5 + 1


def test_prismatic_models_are_written_as_spatial_model_v5():
    m, joint, axis = _incline(drive=Polynomial((0.0, 0.2)))
    payload = json.loads(json.dumps(m.to_dict()))
    assert payload["schema_version"] == 5
    assert payload["joints"][0]["kind"] == "prismatic"
    rebuilt = SpatialMechanism.from_dict(payload)
    assert rebuilt.model_id() == m.model_id()
    assert rebuilt._prismatic_drives[0].law == m._prismatic_drives[0].law
    with pytest.raises(ValueError, match="schema_version 5"):
        SpatialMechanism.from_dict(_as_spatial_model_v4(payload))
    plain = _every_joint_kind().to_dict()
    assert plain["schema_version"] == 4 and "prismatic_drives" not in plain["metadata"]


# --- 2. Stateful force elements -----------------------------------------------

from scipy.linalg import expm  # noqa: E402

from mbsd.experimental import StatefulForceElement  # noqa: E402


def _free_body(mass=2.0):
    m = Mechanism.spatial()
    body = m.body("body", mass=mass, inertia=(0.1, 0.1, 0.1))
    return m, body


def test_first_order_lag_state_matches_its_exponential():
    m, body = _free_body()
    tau = 0.05
    lag = m.stateful_force(
        "lag", (0.0,),
        rate=lambda t, x, poses, v, w: [(1.0 - x[0]) / tau],
        load=lambda t, x, poses, v, w: {},
    )
    assert isinstance(lag, StatefulForceElement)
    times = np.linspace(0.0, 0.3, 31)
    result = m.simulate(times, elements=[lag], rtol=1e-11, atol=1e-13)
    state = result.element_states["lag"][:, 0]
    assert np.max(np.abs(state - (1.0 - np.exp(-times / tau)))) < 1e-9
    assert result.element_power["lag"].shape == times.shape


def _maxwell(m, body, stiffness, damping):
    """Spring in series with a damper, anchored to the world: state = damper position."""

    def stretch(x, poses):
        return poses[0].translation[0] - x[0]

    return m.stateful_force(
        "maxwell", (0.0,),
        rate=lambda t, x, poses, v, w: [stiffness * stretch(x, poses) / damping],
        load=lambda t, x, poses, v, w: {body: ((-stiffness * stretch(x, poses), 0.0, 0.0), (0.0, 0.0, 0.0))},
        stored_energy=lambda t, x, poses, v, w: 0.5 * stiffness * stretch(x, poses) ** 2,
        dissipated_power=lambda t, x, poses, v, w: (stiffness * stretch(x, poses)) ** 2 / damping,
    )


def test_dissipative_element_closes_the_power_balance_and_passes_check():
    stiffness, damping, mass = 50.0, 4.0, 2.0
    m, body = _free_body(mass)
    element = _maxwell(m, body, stiffness, damping)
    times = np.linspace(0.0, 2.0, 201)
    result = m.simulate(times, elements=[element], linear_velocity0={"body": (1.0, 0.0, 0.0)}, rtol=1e-11, atol=1e-13)
    kinetic = 0.5 * mass * np.sum(result.linear_velocity[:, 0] ** 2, axis=1)
    rotational = 0.5 * 0.1 * np.sum(result.angular_velocity_body[:, 0] ** 2, axis=1)
    stored = result.element_stored_energy["maxwell"]
    dissipated = result.element_dissipated_energy["maxwell"]
    total = kinetic + rotational + stored + dissipated
    assert np.max(np.abs(total - total[0])) < 1e-9
    assert dissipated[-1] > 0.4 * kinetic[0]  # it really dissipates
    # The element is the only load, so its power is the rate of kinetic energy (with solved accelerations).
    kinetic_rate = mass * np.sum(result.linear_velocity[:, 0] * result.linear_acceleration[:, 0], axis=1)
    assert np.max(np.abs(kinetic_rate - result.element_power["maxwell"])) < 1e-9
    report = m.check(result)
    energy = next(check for check in report.checks if check.name == "energy_drift")
    assert report.passed and energy.passed and energy.value < 1e-8
    # Analytic: the linear system [x, v, z] has a closed-form solution.
    system = np.array([[0.0, 1.0, 0.0], [-stiffness / mass, 0.0, stiffness / mass], [stiffness / damping, 0.0, -stiffness / damping]])
    exact = np.array([expm(system * t) @ [0.0, 1.0, 0.0] for t in times])
    assert np.max(np.abs(result.center_of_mass_position[:, 0, 0] - exact[:, 0])) < 1e-9
    assert np.max(np.abs(result.element_states["maxwell"][:, 0] - exact[:, 2])) < 1e-9


def test_energy_check_is_skipped_when_an_element_does_not_report_its_energy():
    m, body = _free_body()
    element = m.stateful_force(
        "silent", (0.0,), rate=lambda t, x, poses, v, w: [0.0],
        load=lambda t, x, poses, v, w: {body: ((-0.1, 0.0, 0.0), (0.0, 0.0, 0.0))},
    )
    result = m.simulate(np.linspace(0.0, 0.2, 5), elements=[element])
    energy = next(check for check in m.check(result).checks if check.name == "energy_drift")
    assert energy.passed is None and "stateful element" in energy.note


def test_stateful_element_payload_round_trips_and_is_validated():
    m, body = _free_body()
    result = m.simulate(np.linspace(0.0, 0.5, 6), elements=[_maxwell(m, body, 50.0, 4.0)], linear_velocity0={"body": (1.0, 0.0, 0.0)})
    payload = json.loads(json.dumps(m.constrained_result_to_dict(result)))
    item = payload["stateful_elements"][0]
    assert item["id"] == "element:maxwell" and len(item["state"]) == 6 and item["dissipated_energy"][0] == 0.0
    validate_constrained_result_payload(payload)
    tampered = json.loads(json.dumps(payload))
    tampered["provenance"]["stateful_element_descriptors"][0]["state0"] = [0.5]
    with pytest.raises(ValueError, match="state0|excitation_id"):
        validate_constrained_result_payload(tampered)
    renamed = json.loads(json.dumps(payload))
    renamed["stateful_elements"][0]["name"] = "other"
    with pytest.raises(ValueError, match="identity"):
        validate_constrained_result_payload(renamed)


def test_element_rate_with_the_wrong_size_is_reported():
    m, body = _free_body()
    element = m.stateful_force("bad", (0.0, 0.0), rate=lambda *args: [0.0], load=lambda *args: {})
    with pytest.raises(ValueError, match="'bad' rate must be 2"):
        m.simulate(np.linspace(0.0, 0.1, 3), elements=[element])


def test_tyre_relaxation_as_a_state_avoids_the_stiff_contact_patch_body():
    """#38: a relaxation length as one state instead of a 1 kg contact-patch body on a carcass spring."""
    mass, speed, cornering, relaxation, patch_mass = 300.0, 10.0, 4.0e4, 0.5, 1.0
    times = np.linspace(0.0, 0.5, 11)
    options = {"rtol": 1e-8, "atol": 1e-10, "method": "RK45"}

    def steady(lateral_velocity):
        return -cornering * lateral_velocity / speed

    # Option B: the side force F is the element's state, F' = (V / sigma) (F_steady - F).
    m = Mechanism.spatial()
    car = m.body("car", mass=mass, inertia=(10.0, 10.0, 10.0))
    tyre = m.stateful_force(
        "tyre", (steady(1.0),),
        rate=lambda t, x, poses, v, w: [speed / relaxation * (steady(v[0, 1]) - x[0])],
        load=lambda t, x, poses, v, w: {car: ((0.0, x[0], 0.0), (0.0, 0.0, 0.0))},
    )
    state = m.simulate(times, linear_velocity0={"car": (speed, 1.0, 0.0)}, elements=[tyre], **options)

    # Option A: a contact-patch body pulled sideways by the road, on a carcass spring C / sigma.
    m = Mechanism.spatial()
    car = m.body("car", mass=mass, inertia=(10.0, 10.0, 10.0))
    patch_y0 = steady(1.0) * relaxation / cornering  # the carcass spring starts at the steady force
    patch = m.body("patch", mass=patch_mass, inertia=(1e-3, 1e-3, 1e-3), pose=Pose3D((0.0, patch_y0, 0.0), Quaternion.identity()))
    carcass = m.pair_interaction(
        car, patch,
        lambda t, poses, v, w: (0.0, cornering / relaxation * (poses[1].translation[1] - poses[0].translation[1]), 0.0),
        name="carcass",
    )
    road = m.rigid_body_load(patch, force=lambda t, pose, v, w: (0.0, steady(v[1]), 0.0), name="road")
    body_model = m.simulate(
        times, linear_velocity0={"car": (speed, 1.0, 0.0), "patch": (speed, 1.0, 0.0)},
        interactions=[carcass], loads=[road], **options,
    )

    # Option B against its exact linear solution: [vy, F]' = [[0, 1/m], [-C/sigma, -V/sigma]] [vy, F].
    system = np.array([[0.0, 1.0 / mass], [-cornering / relaxation, -speed / relaxation]])
    exact = np.array([expm(system * t) @ [1.0, steady(1.0)] for t in times])
    assert np.max(np.abs(state.linear_velocity[:, 0, 1] - exact[:, 0])) < 1e-6
    assert np.max(np.abs(state.element_states["tyre"][:, 0] - exact[:, 1])) < 1e-3 * abs(steady(1.0))
    # The patch body reproduces the same car motion only by following a 0.25 ms time constant.
    assert np.max(np.abs(body_model.linear_velocity[:, 0, 1] - exact[:, 0])) < 2e-2
    ratio = body_model.provenance["rhs_evaluations"] / state.provenance["rhs_evaluations"]
    assert ratio > 5.0, ratio


# --- Published JSON Schemas ---------------------------------------------------

from pathlib import Path  # noqa: E402

SCHEMAS = Path(__file__).resolve().parents[1] / "schemas"


def test_published_schemas_describe_the_new_payloads():
    m, joint, axis = _incline(drive=Polynomial((0.0, 0.2)))
    model = json.loads(json.dumps(m.to_dict()))
    schema = json.loads((SCHEMAS / "mbsd.spatial.model-v5.schema.json").read_text())
    assert model["schema_version"] == schema["properties"]["schema_version"]["const"] == 5
    assert set(schema["required"]) <= model.keys()
    assert set(schema["$defs"]["prismatic"]["allOf"][1]["required"]) <= model["joints"][0].keys()

    free, body = _free_body()
    result = free.simulate(np.linspace(0.0, 0.2, 3), elements=[_maxwell(free, body, 50.0, 4.0)])
    payload = json.loads(json.dumps(free.constrained_result_to_dict(result)))
    schema = json.loads((SCHEMAS / "mbsd.spatial.constrained-result-v4.schema.json").read_text())
    assert payload["schema_version"] == schema["properties"]["schema_version"]["const"] == 4
    assert set(schema["required"]) <= payload.keys()
    assert set(schema["$defs"]["statefulElement"]["required"]) <= payload["stateful_elements"][0].keys()
    kinds = set(schema["$defs"]["layoutRow"]["properties"]["kind"]["enum"])
    assert {"prismatic", "prismatic_drive"} <= kinds
