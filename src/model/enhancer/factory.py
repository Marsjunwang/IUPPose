from .enhancer import Enhancer, PoseEnhancer, FeatEnhancer
from .pose_enhancer import (PoseSeparateEnhancer, PoseEnhancerCfg, 
    PoseXfeatEnhancer, PoseHierarchicalEnhancer, PoseHierarchicalCCLEnhancer, 
    PoseHierarchicalHomoEnhancer, PoseHierarchicalHomoEnhancerV2,
    PoseJointEnhancer, PoseJointEnhancerV2,
    PoseJointEnhancerIter, PoseJointEnhancerIterV2, PoseJointEnhancerIterV3)
from .feat_enhancer import PanormicFeatEnhancer, FeatEnhancerCfg
from .visualization.enhancer_visualizer import EnhancerVisualizer

POSE_ENHANCERS = {
    "pose_separate": PoseSeparateEnhancer,
    "pose_xfeat": PoseXfeatEnhancer,
    "pose_hier": PoseHierarchicalEnhancer,
    "pose_hier_cc": PoseHierarchicalCCLEnhancer,
    "pose_hier_homo": PoseHierarchicalHomoEnhancer,
    "pose_hier_homo_v2": PoseHierarchicalHomoEnhancerV2,
    "pose_joint": PoseJointEnhancer,
    "pose_joint_v2": PoseJointEnhancerV2,
    "pose_joint_enhancer_iter": PoseJointEnhancerIter,
    "pose_joint_enhancer_iter_v2": PoseJointEnhancerIterV2,
    "pose_joint_enhancer_iter_v3": PoseJointEnhancerIterV3,
}

FEAT_ENHANCERS = {
    "panormic_feat": PanormicFeatEnhancer,
}


def get_pose_enhancer(cfg: PoseEnhancerCfg) -> PoseEnhancer:
    return POSE_ENHANCERS[cfg.name](cfg)

def get_feat_enhancer(cfg: FeatEnhancerCfg) -> FeatEnhancer:
    return FEAT_ENHANCERS[cfg.name](cfg) 