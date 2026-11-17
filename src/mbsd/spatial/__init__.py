"""Experimental spatial modeling vocabulary for MBSD.

This namespace is intentionally experimental. It provides portable 3D data
structures and early kinematics helpers before the public 3D solver APIs are
stabilized.
"""

from .builder import (
    ConsistentVelocities,
    SpatialBodyHandle,
    SpatialCoordinateDrive,
    SpatialFrameHandle,
    SpatialKinematicResult,
    SpatialMechanism,
    SpatialModelDiagnostics,
    SpatialPrismaticDrive,
    SpatialRevoluteDrive,
    SpatialResultDiagnostics,
    load_spatial_kinematic_result_payload,
    validate_spatial_kinematic_result_payload,
)

from .kinematics import (
    compose_pose,
    fixed_joint_descriptor_residual,
    inverse_pose,
    joint_residual_jacobian,
    max_spatial_residual,
    point_position,
    point_velocity,
    quaternion_rate_world,
    resolve_frame_pose,
    spherical_joint_descriptor_residual,
    spherical_joint_residual,
    spatial_residual_summary,
    SpatialResidualSummary,
)
from .dynamics import (
    constraint_groups,
    DYNAMIC_RESULT_SCHEMA,
    DYNAMIC_RESULT_SCHEMA_VERSION,
    SpatialDynamicsDiagnostics,
    SpatialDynamicsResult,
    SpatialForce,
    load_spatial_dynamic_result_payload,
    validate_spatial_dynamic_result_payload,
)
from .rotation import (
    free_body_capabilities,
    load_rigid_body_result_payload,
    RIGID_BODY_RESULT_SCHEMA,
    RIGID_BODY_RESULT_SCHEMA_VERSION,
    RigidBodyDynamicsDiagnostics,
    RigidBodyLoad,
    SpatialRigidBodyDynamicsResult,
    validate_rigid_body_result_payload,
)
from .coupled import (
    coupled_capabilities,
    COUPLED_RESULT_SCHEMA,
    COUPLED_RESULT_SCHEMA_VERSION,
    CoupledDynamicsDiagnostics,
    CoupledRigidBodyDynamicsResult,
    load_coupled_result_payload,
    RigidBodyPairInteraction,
    RigidBodyPairTorque,
    validate_coupled_result_payload,
)
from .constrained import (
    CONSTRAINED_RESULT_SCHEMA,
    CONSTRAINED_RESULT_SCHEMA_VERSION,
    SUPPORTED_CONSTRAINED_RESULT_SCHEMA_VERSIONS,
    constrained_capabilities,
    ConstrainedDynamicsDiagnostics,
    ConstrainedRigidBodyDynamicsResult,
    load_constrained_result_payload,
    validate_constrained_result_payload,
)
from .interop import (
    HANDOFF_SCHEMA,
    HANDOFF_SCHEMA_VERSION,
    build_transform_handoff,
    transform_handoff_to_json,
    validate_transform_handoff,
)
from .vocabulary import (
    FixedJoint3D,
    Frame3D,
    ParallelAxesJoint3D,
    Pose3D,
    Quaternion,
    PrismaticJoint3D,
    RevoluteJoint3D,
    SpatialBody,
    SpatialModel,
    SphericalJoint3D,
    SPATIAL_MODEL_SCHEMA,
    SPATIAL_MODEL_SCHEMA_VERSION,
    SUPPORTED_SPATIAL_MODEL_SCHEMA_VERSIONS,
    load_spatial_model_payload,
    spatial_model_from_payload,
    validate_spatial_model_payload,
)

# Stability (see ``mbsd.stability``): fixed-orientation dynamics moved to
# ``mbsd.experimental``; the pre-0.9.7 free-body and coupled result types are
# deprecated. Both stay reachable here with a DeprecationWarning until 1.0.
from ..stability import DEPRECATED_SPATIAL as _DEPRECATED, EXPERIMENTAL_SPATIAL as _EXPERIMENTAL
from ..stability import SURFACE as _SURFACE

_MOVED = {name: globals().pop(name) for name in (*_EXPERIMENTAL, *_DEPRECATED)}

__all__ = sorted(
    name for name, entry in _SURFACE["mbsd.spatial"].items() if entry["status"] == "stable"
)


def __getattr__(name: str):
    if name in _MOVED:
        import warnings

        if name in _EXPERIMENTAL:
            message = (
                f"mbsd.spatial.{name} is experimental and moved to mbsd.experimental; "
                "this alias is deprecated and will be removed in 1.0."
            )
        else:
            message = (
                f"mbsd.spatial.{name} is deprecated and will be removed in 1.0; "
                "use SpatialMechanism.simulate() and its constrained result."
            )
        warnings.warn(message, DeprecationWarning, stacklevel=2)
        return _MOVED[name]
    raise AttributeError(f"module 'mbsd.spatial' has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_MOVED))
