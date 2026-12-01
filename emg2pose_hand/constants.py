"""emg2pose acquisition rate and official 20-angle output ordering.

Names and ordering follow facebookresearch/emg2pose, emg2pose/constants.py.
These are finger joint angles, with no wrist-angle target.
"""

EMG_SAMPLE_RATE = 2000
NUM_CHANNELS = 16
NUM_JOINTS = 20
JOINT_NAMES = (
    "THUMB_CMC_FE", "THUMB_CMC_AA", "THUMB_MCP_FE", "THUMB_IP_FE",
    "INDEX_MCP_AA", "INDEX_MCP_FE", "INDEX_PIP_FE", "INDEX_DIP_FE",
    "MIDDLE_MCP_AA", "MIDDLE_MCP_FE", "MIDDLE_PIP_FE", "MIDDLE_DIP_FE",
    "RING_MCP_AA", "RING_MCP_FE", "RING_PIP_FE", "RING_DIP_FE",
    "PINKY_MCP_AA", "PINKY_MCP_FE", "PINKY_PIP_FE", "PINKY_DIP_FE",
)
MUSCLE_NAMES = tuple(f"{joint}_{direction}" for joint in JOINT_NAMES for direction in ("POS", "NEG"))
