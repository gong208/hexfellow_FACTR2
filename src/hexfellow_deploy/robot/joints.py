"""Physical encoder channels, separate from simulator-only chassis coordinates."""

BASE = "maver_x4_asm_maver_x4_base_link"
LIFT = "maver_x4_asm_URDF_joint_1"
LEFT = tuple(f"maver_x4_asm_7_urdf_SLDASM_joint_{i}" for i in range(1, 8))
RIGHT = tuple(f"maver_x4_asm_7_urdf_SLDASM2_joint_{i}" for i in range(1, 8))
JOINTS = (LIFT, *LEFT, *RIGHT)
SIDES = ("left", "right")
ARM_JOINTS = {"left": LEFT, "right": RIGHT}


def leader_arm_joints(arms):
    """Joint names of the leader-driven arms, always in LEFT+RIGHT order."""
    arms = tuple(arms)
    if not arms or len(set(arms)) != len(arms) or not set(arms) <= set(SIDES):
        raise ValueError(f"Leader arms must be a non-empty subset of {SIDES}, not {arms!r}")
    return tuple(name for side in SIDES if side in arms for name in ARM_JOINTS[side])
