import os
import json
import numpy as np

# OpenPose 25 joints mapping
JOINTS = {
    'Nose': 0, 'Neck': 1, 'RShoulder': 2, 'RElbow': 3, 'RWrist': 4,
    'LShoulder': 5, 'LElbow': 6, 'LWrist': 7, 'MidHip': 8, 'RHip': 9,
    'RKnee': 10, 'RAnkle': 11, 'LHip': 12, 'LKnee': 13, 'LAnkle': 14,
    'REye': 15, 'LEye': 16, 'REar': 17, 'LEar': 18, 'LBigToe': 19,
    'LSmallToe': 20, 'LHeel': 21, 'RBigToe': 22, 'RSmallToe': 23, 'RHeel': 24
}

def load_squat_data(train_dir):
    """
    Input:
        joints3d_25/ -> 3D joint coordinates
        rep_ann.json -> repetition boundaries
        squat.json -> identifies squat sequences
    
    Output:
        List of NumPy arrays, each shape [num_frames, 25, 3] corresponding to one repetition
    """
    subjects = [s for s in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, s))]
    all_reps = []
    
    for subject in subjects:
        subj_dir = os.path.join(train_dir, subject)
        rep_ann_path = os.path.join(subj_dir, 'rep_ann.json')
        squat_json_path = os.path.join(subj_dir, 'joints3d_25', 'squat.json')
        
        if not os.path.exists(rep_ann_path) or not os.path.exists(squat_json_path):
            continue
            
        with open(rep_ann_path, 'r') as f:
            rep_ann = json.load(f)
            
        if 'squat' not in rep_ann:
            continue
            
        boundaries = rep_ann['squat']
        if len(boundaries) < 2:
            continue
            
        with open(squat_json_path, 'r') as f:
            joints_data = json.load(f)
            
        if 'joints3d_25' not in joints_data:
            continue
            
        joints3d = np.array(joints_data['joints3d_25']) # shape: (T, 25, 3)
        
        # Segment into individual squat repetitions
        for i in range(len(boundaries) - 1):
            start_frame = boundaries[i]
            end_frame = boundaries[i+1]
            # Add some padding or just take exact? Pipeline says: Use rep_ann.json to segment individual squat repetitions
            rep_seq = joints3d[start_frame:end_frame]
            all_reps.append(rep_seq)
            
    print(f"Loaded {len(all_reps)} squat repetitions.")
    return all_reps

def normalize_pose(sequence):
    """
    Goal: Remove variation due to height, position, and camera distance
    Steps:
    1. Translate skeleton -> center at pelvis (MidHip = origin)
    2. Scale -> divide by torso length
    Output:
        normalized_sequence = [num_frames, 25, 3]
    """
    # sequence is [num_frames, 25, 3]
    normalized = np.zeros_like(sequence)
    
    for t in range(sequence.shape[0]):
        frame_joints = sequence[t]
        
        # 1. Translate: MidHip (index 8) to origin (0, 0, 0)
        mid_hip = frame_joints[JOINTS['MidHip']]
        translated = frame_joints - mid_hip
        
        # 2. Scale: divide by torso length (distance between Neck and MidHip)
        neck = translated[JOINTS['Neck']]
        # mid_hip is now (0,0,0), so torso length is norm of neck vector
        torso_length = np.linalg.norm(neck)
        
        if torso_length > 1e-6:
            scaled = translated / torso_length
        else:
            scaled = translated
            
        normalized[t] = scaled
        
    return normalized

def prepare_dataset(train_dir):
    reps = load_squat_data(train_dir)
    normalized_reps = [normalize_pose(seq) for seq in reps]
    return normalized_reps

if __name__ == "__main__":
    train_dir = r"c:\Users\sriha\Desktop\ivp_proj\train"
    dataset = prepare_dataset(train_dir)
    if len(dataset) > 0:
        print(f"First rep shape: {dataset[0].shape}")
