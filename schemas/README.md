# MBSD Portable Schemas

These JSON Schemas describe the engine-neutral payloads emitted by MBSD
`0.9.9`. Runtime readers remain authoritative because they additionally check
cross-field physics invariants, identities, and force/reaction balances.

- `mbsd.spatial.model-v5.schema.json`: spatial bodies, frames, and stable joint
  descriptors, including revolute, parallel-axes and prismatic joints and
  stable entity IDs. Written only for a model that needs it; `model-v4` (the
  usual output) and `model-v3` stay published.
- `mbsd.spatial.constrained-result-v4.schema.json`: six-DOF state, reaction,
  multiplier, drive-effort, torque-pair, stateful-element, identity, and
  provenance records from `simulate()`. `constrained-result-v3` and `v2` stay
  published.
- `mbsd.interop.transform-tracks-v1.schema.json`: transform animation handoff
  consumed by the FreeCAD-, Blender-, browser-, and generic reference adapters.
- `mbsd.planar.joint-loads-v3.schema.json`: named planar joint reactions,
  drive efforts and power (including distance and relative drives), gear and
  rack mesh efforts, raw user-constraint reactions, and the frame load over
  time; the handoff for FEM and drive-sizing workflows. `joint-loads-v1` and
  `v2` stay published.
- `mbsd.operations-v1.json`: the operation manifest (not a JSON Schema). It is
  generated from `mbsd.operation_manifest()` and a test keeps them identical.

Schema changes are additive only within a version. New required fields, changed
meanings, removed fields, and new closed-enum values require a new schema
version. Consumers must reject unsupported versions before interpreting data.

## Migration notes

Planar-mechanism v4 adds an optional `interpolation` (`"pchip"` or
`"linear"`) on `tabulated` laws; absent means cubic. It is emitted only when a
model has a non-cubic table, so every other model is still written as v3 with
the same bytes. A v3 payload that carries `interpolation` is rejected, since a
v3 reader would silently use a cubic.

Spatial-model v5 adds the `prismatic` joint kind (`slide_axis: "local_z"`),
`metadata.prismatic_drives`, and the same optional table `interpolation`; its
capabilities add `prismatic_joint_residual` and a `prismatic` Jacobian entry,
and its conventions add `prismatic_joint_frames` and
`tabulated_interpolation`. It is written only when a model needs one of these;
otherwise v4 is written unchanged. v4 readers must reject v5; MBSD reads v1-v5.

Constrained-result v4 adds `prismatic` and `prismatic_drive` constraint rows
(drive effort in N on body j), `interaction_torque_world` with
`provenance.torque_pair_descriptors`, the `stateful_elements` block with
`provenance.stateful_element_descriptors`, and `provenance.constraint_bias`
(`"central"` or `"richardson"`, matching `jacobian_rate`). Capabilities add
`torque_pairs` and `stateful_force_elements` and list `prismatic` and
`prismatic_drive`. Identity payloads gain keys only for features a run uses
(and `constraint_bias` only when it is not Richardson), so a run v3 could
express keeps its v3 identities. MBSD reads v1-v4.

Planar-mechanism v3 adds `gear` and `rack` user-constraint kinds (with
`body_a`, `body`, `carrier` / `axis`, `ratio` / `radius`, `offset`) and an
optional `relative_to` body index on `motor` and `coordinate_drive` theta
drives; v2 readers must reject v3. Joint-loads v3 adds the required `meshes`
block, an optional `relative_to` body on drives, and three convention keys
(`relative_drive_reaction`, `mesh_effort`, `mesh_reaction`). Every v2
convention keeps its value.

Spatial-model v4 adds the `parallel_axes` joint kind (`parallel_axis:
"local_z"`) and portable drive laws in `metadata.drives` /
`metadata.revolute_drives`. v3 readers must reject v4 rather than drop the
joint; MBSD reads v1-v4.

Constrained-result v3 adds `parallel_axes` and `revolute_drive` constraint
rows, results with no constraints (free bodies, empty layout), and a
`drive_efforts` block whose efforts equal `-lambda` of each drive row and whose
power equals effort times the sampled drive velocity. MBSD reads v1-v3.

Planar-mechanism v2 adds `joints.point_on_line` and `distance_drive` user
constraints; joint-loads v2 adds a drive `kind`, the `distance` coordinate,
`body_a`, the `constraints` block, and three convention keys. Every v1
convention keeps its value.

Spatial-model v3 adds stable `body:*`, `frame:*`, and `joint:*` identifiers and
makes `revolute` an owned joint kind. The runtime reader continues to accept v1
and v2; a v2 producer must not emit revolute joints. Consumers should retain the
IDs instead of treating array positions as permanent identity.

Constrained-result v2 adds `simulation_id`, an explicit identity scope, stable
body and constraint-row IDs, sampled drive evidence, the constraint Jacobian,
per-interaction force histories, and rotational torque-balance diagnostics. The
runtime reader retains legacy v1 support, but v1 cannot provide the same
cross-field identity and physics guarantees. New adapters should require v2
when those guarantees matter.

Transform-track v1 is an adapter boundary, not an engine API. Consumers must
check `capabilities`, then honor the declared source-to-target axis matrix,
length scale, quaternion order, rotation direction, and shared time grid. Its
`artifact_id` covers the complete handoff content. Core never imports FreeCAD,
Blender, or browser-engine dependencies.
