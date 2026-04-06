import numpy as np

JOINTS = {
    'Nose': 0, 'Neck': 1, 'RShoulder': 2, 'RElbow': 3, 'RWrist': 4,
    'LShoulder': 5, 'LElbow': 6, 'LWrist': 7, 'MidHip': 8, 'RHip': 9,
    'RKnee': 10, 'RAnkle': 11, 'LHip': 12, 'LKnee': 13, 'LAnkle': 14,
    'REye': 15, 'LEye': 16, 'REar': 17, 'LEar': 18, 'LBigToe': 19,
    'LSmallToe': 20, 'LHeel': 21, 'RBigToe': 22, 'RSmallToe': 23, 'RHeel': 24
}

def calculate_angle_2d(v1, v2):
    cos_theta = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    return np.degrees(np.arccos(cos_theta))

def smooth_sequence(sequence, alpha=0.3):
    """ Exponential Moving Average smoothing for temporal stability """
    smoothed = np.copy(sequence)
    for t in range(1, len(sequence)):
        smoothed[t] = alpha * sequence[t] + (1 - alpha) * smoothed[t-1]
    return smoothed

def extract_features(sequence):
    """
    Computes temporally-aware, 2D normalized features per frame.
    Also computes and returns the movement phases (0: descent, 1: bottom, 2: ascent).
    """
    num_frames = len(sequence)
    
    # FORCE 2D COMPUTATION
    seq_2d = sequence.copy()
    seq_2d[:, :, 2] = 0.0
    
    # Smoothen coordinates to remove camera jitter
    seq_2d = smooth_sequence(seq_2d, alpha=0.4)
    
    features = np.zeros((num_frames, 13))
    
    avg_neck = np.mean(seq_2d[:, JOINTS['Neck']], axis=0)
    vertical_axis = avg_neck / (np.linalg.norm(avg_neck) + 1e-6)
    
    base_hip_heights = []
    
    for t in range(num_frames):
        frame = seq_2d[t]
        
        # Vectors
        r_hip_knee = frame[JOINTS['RKnee']] - frame[JOINTS['RHip']]
        r_knee_ankle = frame[JOINTS['RAnkle']] - frame[JOINTS['RKnee']]
        
        l_hip_knee = frame[JOINTS['LKnee']] - frame[JOINTS['LHip']]
        l_knee_ankle = frame[JOINTS['LAnkle']] - frame[JOINTS['LKnee']]
        
        r_shoulder_hip = frame[JOINTS['RHip']] - frame[JOINTS['RShoulder']]
        l_shoulder_hip = frame[JOINTS['LHip']] - frame[JOINTS['LShoulder']]
        
        # Angles
        r_knee_angle = calculate_angle_2d(r_hip_knee, r_knee_ankle)
        l_knee_angle = calculate_angle_2d(l_hip_knee, l_knee_ankle)
        
        r_hip_angle = calculate_angle_2d(-r_shoulder_hip, r_hip_knee)
        l_hip_angle = calculate_angle_2d(-l_shoulder_hip, l_hip_knee)
        
        spine_vec = frame[JOINTS['Neck']] - frame[JOINTS['MidHip']]
        back_angle = calculate_angle_2d(spine_vec, vertical_axis)
        
        # Spatial Metrics
        r_hip_height = np.dot(frame[JOINTS['RHip']], vertical_axis)
        r_knee_height = np.dot(frame[JOINTS['RKnee']], vertical_axis)
        l_hip_height = np.dot(frame[JOINTS['LHip']], vertical_axis)
        l_knee_height = np.dot(frame[JOINTS['LKnee']], vertical_axis)
        
        r_hip_depth = r_hip_height - r_knee_height
        l_hip_depth = l_hip_height - l_knee_height
        
        base_hip_heights.append((r_hip_height + l_hip_height) / 2.0)
        
        def dist_point_to_line(p, a, b):
            line_vec = b - a
            point_vec = p - a
            cross_prod = np.cross(line_vec, point_vec)
            return np.linalg.norm(cross_prod) / (np.linalg.norm(line_vec) + 1e-6)
            
        r_valgus = dist_point_to_line(frame[JOINTS['RKnee']], frame[JOINTS['RHip']], frame[JOINTS['RAnkle']])
        l_valgus = dist_point_to_line(frame[JOINTS['LKnee']], frame[JOINTS['LHip']], frame[JOINTS['LAnkle']])
        
        # Symmetry Metrics
        knee_diff = abs(r_knee_angle - l_knee_angle)
        hip_diff = abs(r_hip_angle - l_hip_angle)
        
        features[t, :11] = [
            r_knee_angle, l_knee_angle, r_hip_angle, l_hip_angle, back_angle,
            r_hip_depth, l_hip_depth, r_valgus, l_valgus, knee_diff, hip_diff
        ]
        
    # Velocity & Acceleration
    velocity = np.zeros(num_frames)
    acceleration = np.zeros(num_frames)
    for t in range(1, num_frames):
        velocity[t] = base_hip_heights[t] - base_hip_heights[t-1]
    for t in range(1, num_frames):
        acceleration[t] = velocity[t] - velocity[t-1]
        
    features[:, 11] = velocity
    features[:, 12] = acceleration
    
    # Phase Segmentation
    # Because negative Y might imply different things dependent on vertical axis,
    # bottom is when hip depth hits minimum extension.
    # We will use depth as our primary bottom tracker since it standardizes knee/hip differential
    depths = features[:, 5] + features[:, 6]
    bottom_frame = np.argmin(depths)
    
    phases = np.zeros(num_frames, dtype=int)
    margin = max(3, int(num_frames * 0.10)) # +/- 10% frames around absolute bottom
    start_bot = max(0, bottom_frame - margin)
    end_bot = min(num_frames, bottom_frame + margin)
    
    phases[:start_bot] = 0 # Descent
    phases[start_bot:end_bot] = 1 # Bottom
    phases[end_bot:] = 2 # Ascent
    
    return features, phases

if __name__ == "__main__":
    from data_parser import prepare_dataset
    train_dir = r"c:\Users\sriha\Desktop\ivp_proj\train"
    dataset = prepare_dataset(train_dir)
    if dataset:
        feats, ph = extract_features(dataset[0])
        print(f"Features shape: {feats.shape}, Phases length: {len(ph)}")
        print(f"Phase breakdown: {list(ph).count(0)} descent, {list(ph).count(1)} bottom, {list(ph).count(2)} ascent")
