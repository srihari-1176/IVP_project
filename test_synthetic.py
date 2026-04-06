import numpy as np
import copy
from data_parser import prepare_dataset, JOINTS
from evaluate import evaluate_squat

def simulate_shallow_squat(sequence):
    """Simulates a shallow squat by reducing the depth (Z or Y axis movement) of the hip during the lowest parts."""
    # Assuming the squat dip is in the middle of the sequence
    seq = copy.deepcopy(sequence)
    # We will add an offset to the hip Z/Y values so they don't go as low
    # Specifically, move the MidHip, RHip, LHip 'up' 
    avg_neck = np.mean(sequence[:, JOINTS['Neck']], axis=0)
    vertical_axis = avg_neck / np.linalg.norm(avg_neck) 
    
    # We want to push the hips up along the vertical axis by say, 15% of torso length
    shift = vertical_axis * 0.15 
    
    for t in range(len(seq)):
        # Apply mostly in the middle of the squat
        factor = np.sin(np.pi * t / len(seq)) # 0 at ends, 1 in middle
        seq[t, JOINTS['MidHip']] += shift * factor
        seq[t, JOINTS['RHip']] += shift * factor
        seq[t, JOINTS['LHip']] += shift * factor
        
    return seq

def simulate_knee_valgus(sequence):
    """Simulates knee valgus by moving the knees inward towards each other."""
    seq = copy.deepcopy(sequence)
    for t in range(len(seq)):
        # Move RKnee left, LKnee right
        r_knee = seq[t, JOINTS['RKnee']]
        l_knee = seq[t, JOINTS['LKnee']]
        
        direction = l_knee - r_knee
        direction /= np.linalg.norm(direction)
        
        # Move them towards each other by 10%
        shift = direction * 0.1
        factor = np.sin(np.pi * t / len(seq))
        
        seq[t, JOINTS['RKnee']] += shift * factor
        seq[t, JOINTS['LKnee']] -= shift * factor
        
    return seq

def simulate_forward_lean(sequence):
    """Simulates excessive forward lean by pushing the neck forward (assuming forward is Z or X)."""
    seq = copy.deepcopy(sequence)
    # Estimate 'forward' as perpendicular to (LShoulder-RShoulder) and vertical
    avg_neck = np.mean(sequence[:, JOINTS['Neck']], axis=0)
    vert = avg_neck / np.linalg.norm(avg_neck) 
    
    l_sh = np.mean(sequence[:, JOINTS['LShoulder']], axis=0)
    r_sh = np.mean(sequence[:, JOINTS['RShoulder']], axis=0)
    shoulder_vec = l_sh - r_sh
    shoulder_vec /= np.linalg.norm(shoulder_vec)
    
    forward = np.cross(vert, shoulder_vec)
    
    # Move neck, nose, ears, eyes, shoulders forward
    upper_body = [JOINTS['Neck'], JOINTS['Nose'], JOINTS['LEar'], JOINTS['REar'], 
                  JOINTS['LEye'], JOINTS['REye'], JOINTS['LShoulder'], JOINTS['RShoulder']]
                  
    shift = forward * 0.3 # large lean
    
    for t in range(len(seq)):
        factor = np.sin(np.pi * t / len(seq))
        for joint in upper_body:
            seq[t, joint] += shift * factor
            
    return seq

if __name__ == "__main__":
    train_dir = r"c:\Users\sriha\Desktop\ivp_proj\train"
    dataset = prepare_dataset(train_dir)
    if dataset:
        original = dataset[0]
        
        print("--- NORMAL SQUAT ---")
        fb_orig = evaluate_squat(original)
        print(fb_orig)
        
        print("\n--- SYNTHETIC SHALLOW SQUAT ---")
        shallow = simulate_shallow_squat(original)
        fb_shallow = evaluate_squat(shallow)
        print(fb_shallow)
        
        print("\n--- SYNTHETIC KNEE VALGUS ---")
        valgus = simulate_knee_valgus(original)
        fb_valgus = evaluate_squat(valgus)
        print(fb_valgus)
        
        print("\n--- SYNTHETIC FORWARD LEAN ---")
        lean = simulate_forward_lean(original)
        fb_lean = evaluate_squat(lean)
        print(fb_lean)
