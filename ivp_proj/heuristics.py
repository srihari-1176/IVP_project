import numpy as np

def evaluate_heuristics(features_sequence, phases):
    """
    Phase-Aware heuristic evaluation.
    features: [num_frames, 13]
    phases: [num_frames] where 0=descent, 1=bottom, 2=ascent
    """
    bottom_mask = (phases == 1)
    transition_mask = (phases == 0) | (phases == 2)
    
    # Fix masks if sequence is too short/uniform
    if not np.any(bottom_mask):
        bottom_mask = np.ones_like(phases, dtype=bool) 
    if not np.any(transition_mask):
        transition_mask = np.ones_like(phases, dtype=bool)
        
    # 1. Depth Score (Evaluate exclusively at 'bottom' phase)
    bottom_features = features_sequence[bottom_mask]
    min_hip_depth = np.min(bottom_features[:, 5:7]) 
    
    if min_hip_depth <= 0:
        depth_score = 1.0
    elif min_hip_depth >= 0.2:
        depth_score = 0.0
    else:
        depth_score = 1.0 - (min_hip_depth / 0.2)
        
    # 2. Back Posture (Consistent across all phases, looking for worst lean)
    max_back_angle = np.max(features_sequence[:, 4])
    if max_back_angle <= 30.0:
        back_score = 1.0
    elif max_back_angle >= 60.0:
        back_score = 0.0
    else:
        back_score = 1.0 - ((max_back_angle - 30.0) / 30.0)
        
    # 3. Knee Valgus (Prioritize during descent and ascent power phases)
    trans_features = features_sequence[transition_mask]
    max_r_valgus = np.percentile(trans_features[:, 7], 90)
    max_l_valgus = np.percentile(trans_features[:, 8], 90)
    max_valgus = max(max_r_valgus, max_l_valgus)
    
    if max_valgus <= 0.05:
        valgus_score = 1.0
    elif max_valgus >= 0.15:
        valgus_score = 0.0
    else:
        valgus_score = 1.0 - ((max_valgus - 0.05) / 0.10)
        
    # 4. Symmetry Score (Knee and Hip Angle Differences)
    max_knee_asym = np.percentile(features_sequence[:, 9], 90)
    max_hip_asym = np.percentile(features_sequence[:, 10], 90)
    max_asym = max(max_knee_asym, max_hip_asym)
    
    if max_asym <= 10.0:
        sym_score = 1.0
    elif max_asym >= 30.0:
        sym_score = 0.0
    else:
        sym_score = 1.0 - ((max_asym - 10.0) / 20.0)
        
    phase_breakdown = {
        "descent_frames": int(np.sum(phases == 0)),
        "bottom_frames": int(np.sum(phases == 1)),
        "ascent_frames": int(np.sum(phases == 2))
    }
        
    return {
        "depth": float(np.clip(depth_score, 0.0, 1.0)),
        "valgus": float(np.clip(valgus_score, 0.0, 1.0)),
        "back": float(np.clip(back_score, 0.0, 1.0)),
        "symmetry": float(np.clip(sym_score, 0.0, 1.0))
    }, phase_breakdown

