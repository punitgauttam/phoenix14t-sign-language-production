"""Joint definitions.

Paper (A): 10 upper-body joints -- head, neck, shoulders, elbows, wrists, hips --
extracted with OpenPose, as 2D pixel coordinates.

OpenPose keypoint orders (B -- from the OpenPose documentation,
``doc/02_output.md``, "Pose Output Format"):

COCO-18 (model ``pose/coco/pose_iter_440000.caffemodel``; the weights we use):
  0 Nose, 1 Neck, 2 RShoulder, 3 RElbow, 4 RWrist, 5 LShoulder, 6 LElbow,
  7 LWrist, 8 RHip, 9 RKnee, 10 RAnkle, 11 LHip, 12 LKnee, 13 LAnkle,
  14 REye, 15 LEye, 16 REar, 17 LEar        (+ 18 = background heatmap)
BODY_25 (default model of OpenPose >= 1.3; possibly what SMILE ships):
  0 Nose, 1 Neck, 2 RShoulder, 3 RElbow, 4 RWrist, 5 LShoulder, 6 LElbow,
  7 LWrist, 8 MidHip, 9 RHip, 10 RKnee, 11 RAnkle, 12 LHip, ...

"head" is not an OpenPose joint; we use Nose (C: engineering decision).
Which OpenPose model the authors used is not stated (C).
"""
from __future__ import annotations

from typing import Dict, List, Tuple

# Our canonical 10-joint order
JOINT_NAMES: List[str] = ["head", "neck", "r_shoulder", "r_elbow", "r_wrist",
                          "l_shoulder", "l_elbow", "l_wrist", "r_hip", "l_hip"]
J = {n: i for i, n in enumerate(JOINT_NAMES)}
NUM_JOINTS = len(JOINT_NAMES)
NECK, R_SHO, L_SHO = J["neck"], J["r_shoulder"], J["l_shoulder"]

COCO18_TO_OURS: List[int] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 11]
BODY25_TO_OURS: List[int] = [0, 1, 2, 3, 4, 5, 6, 7, 9, 12]

# Bones for drawing (indices into our order)
BONES: List[Tuple[int, int]] = [(0, 1), (1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 7),
                                (1, 8), (1, 9)]

# COCO-18 limb pairs and PAF channel indices used by OpenPose COCO model
# (from the original CMU demo code: limbSeq / mapIdx, 1-based there)
COCO_LIMB_SEQ = [[2, 3], [2, 6], [3, 4], [4, 5], [6, 7], [7, 8], [2, 9], [9, 10],
                 [10, 11], [2, 12], [12, 13], [13, 14], [2, 1], [1, 15], [15, 17],
                 [1, 16], [16, 18], [3, 17], [6, 18]]


def mapping_for(model: str) -> List[int]:
    m: Dict[str, List[int]] = {"coco18": COCO18_TO_OURS, "body25": BODY25_TO_OURS}
    return m[model]
