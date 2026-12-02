"""Per-arm leader definitions shared by the reader, preview and simulation input.

Kept free of deployment imports so serial commissioning works without them.
"""

SIDES = ('left', 'right')
# Reno's leader build: left J1..J7 = IDs 1..7, right J1..J7 = IDs 11..17
# (IDs 8 and 18 are the grip triggers, not arm joints). A mapping file may
# override these with an "ids" list.
DEFAULT_IDS = {'left': tuple(range(1, 8)), 'right': tuple(range(11, 18))}
ROBOT_JOINTS = {
    'left': tuple(f'maver_x4_asm_7_urdf_SLDASM_joint_{i}' for i in range(1, 8)),
    'right': tuple(f'maver_x4_asm_7_urdf_SLDASM2_joint_{i}' for i in range(1, 8)),
}
WRIST_LINKS = {'left': 'maver_x4_asm_7_urdf_SLDASM_link_7', 'right': 'maver_x4_asm_7_urdf_SLDASM2_link_7'}
# Right joint angles that reproduce the exact sagittal mirror image of a left
# configuration in the Hexfellow URDF: q_right = RIGHT_MIRROR_SIGNS * q_left.
# Checked with forward kinematics of every arm link (zero position and
# orientation mismatch); matches the leader CAD's handed-arm convention.
RIGHT_MIRROR_SIGNS = (-1, 1, -1, 1, -1, 1, -1)


def parse_arms(value):
    """'left', 'right' or 'both' (or a sequence of sides) -> ordered tuple of sides."""
    if isinstance(value, str):
        value = SIDES if value == 'both' else (value,)
    arms = tuple(side for side in SIDES if side in set(value))
    if not arms or len(arms) != len(tuple(value)):
        raise ValueError(f'Leader arms must be left, right or both, not {value!r}')
    return arms


def joint_by_id(ids_by_side):
    return {motor: ROBOT_JOINTS[side][i] for side, ids in ids_by_side.items() for i, motor in enumerate(ids)}
