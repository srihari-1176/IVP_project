import cv2
import numpy as np
import argparse
import os
import urllib.request
from data_parser import normalize_pose, JOINTS
from evaluate import evaluate_squat
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

def run_video_inference(video_path, model_path="autoencoder.pth"):
    # 1. Setup MediaPipe Tasks API
    task_model_path = 'pose_landmarker_heavy.task'
    if not os.path.exists(task_model_path):
        print("Downloading MediaPipe Pose model...")
        url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"
        urllib.request.urlretrieve(url, task_model_path)
        print("Download complete.")

    base_options = python.BaseOptions(model_asset_path=task_model_path)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        output_segmentation_masks=False)
    
    detector = vision.PoseLandmarker.create_from_options(options)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error opening video {video_path}")
        return
        
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    frames_joints = []         # For evaluation (3D world landmarks)
    frames_pixel_lms = []      # For drawing (2D pixel landmarks)
    
    print("Pass 1: Extracting skeleton data...")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        
        detection_result = detector.detect(mp_image)
        
        if detection_result.pose_world_landmarks and detection_result.pose_landmarks:
            lm_world = detection_result.pose_world_landmarks[0]
            lm_pixel = detection_result.pose_landmarks[0]
            
            # Store pixel landmarks for fast drawing in Pass 2
            frames_pixel_lms.append([(pt.x, pt.y) for pt in lm_pixel])
            
            def get_pt(idx):
                return np.array([lm_world[idx].x, lm_world[idx].y, lm_world[idx].z])
                
            r_sh = get_pt(12)
            l_sh = get_pt(11)
            r_hip = get_pt(24)
            l_hip = get_pt(23)
            r_knee = get_pt(26)
            l_knee = get_pt(25)
            r_ankle = get_pt(28)
            l_ankle = get_pt(27)
            
            neck = (r_sh + l_sh) / 2.0
            mid_hip = (r_hip + l_hip) / 2.0
            
            frame_25 = np.zeros((25, 3))
            frame_25[JOINTS['Neck']] = neck
            frame_25[JOINTS['RShoulder']] = r_sh
            frame_25[JOINTS['LShoulder']] = l_sh
            frame_25[JOINTS['MidHip']] = mid_hip
            frame_25[JOINTS['RHip']] = r_hip
            frame_25[JOINTS['LHip']] = l_hip
            frame_25[JOINTS['RKnee']] = r_knee
            frame_25[JOINTS['LKnee']] = l_knee
            frame_25[JOINTS['RAnkle']] = r_ankle
            frame_25[JOINTS['LAnkle']] = l_ankle
            
            frames_joints.append(frame_25)
        else:
            # If tracking was lost, just append empty to keep frame alignment
            frames_pixel_lms.append(None)
            
    cap.release()
    
    if len(frames_joints) == 0:
        print("No poses detected in the video!")
        return
        
    sequence = np.array(frames_joints) 
    norm_seq = normalize_pose(sequence)
    
    print("Evaluating logic...")
    feedback = evaluate_squat(norm_seq, model_path)
    
    print("\n" + "="*50)
    print(" SQUAT EVALUATION RESULTS FOR VIDEO")
    print("="*50)
    print("Squat Assessment:")
    for key, val in feedback['components'].items():
        print(f"- {key}: {val}/100")
        
    print(f"\nOverall Rating:\n- {feedback['overall_rating']}")
    
    print("\nKey Issues:")
    if feedback['key_issues']:
        for issue in feedback['key_issues']:
            print(f"- {issue}")
    else:
        print("- None")
        
    print("\nCoaching Cues:")
    for msg in feedback['coaching_cues']:
        print(f"- {msg}")
    print("="*50)

    # -----------------------------------------------------
    # PASS 2: Video Rendering
    # -----------------------------------------------------
    print("\nPass 2: Rendering annotated video...")
    cap = cv2.VideoCapture(video_path)
    
    out_path = "output_squat.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
    
    frame_idx = 0
    
    CONNECTIONS = [
        (11, 12), (11, 23), (12, 24), (23, 24), # Torso box
        (23, 25), (25, 27), # Left leg
        (24, 26), (26, 28)  # Right leg
    ]
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        if frame_idx < len(frames_pixel_lms) and frames_pixel_lms[frame_idx] is not None:
            lms = frames_pixel_lms[frame_idx]
            
            # Draw Skeleton
            for (i, j) in CONNECTIONS:
                p1 = (int(lms[i][0] * width), int(lms[i][1] * height))
                p2 = (int(lms[j][0] * width), int(lms[j][1] * height))
                cv2.line(frame, p1, p2, (0, 255, 0), 4)
                
            for idx in [11,12,23,24,25,26,27,28]:
                pt = (int(lms[idx][0] * width), int(lms[idx][1] * height))
                cv2.circle(frame, pt, 8, (0, 0, 255), -1)
                
        # Draw Feedback Box overlays
        cv2.rectangle(frame, (30, 30), (1400, 400), (0, 0, 0), -1)
        rating_color = (0, 255, 0) if feedback['overall_rating'] in ["Excellent", "Good"] else (0, 0, 255)
        cv2.putText(frame, f"Rating: {feedback['overall_rating']} ({feedback['form_score']}/100)", (50, 90), cv2.FONT_HERSHEY_SIMPLEX, 2, rating_color, 4)
        
        y_offset = 150
        for msg in feedback['coaching_cues']:
            cv2.putText(frame, "- " + msg, (50, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
            y_offset += 50

        out.write(frame)
        frame_idx += 1
        
    cap.release()
    out.release()
    print(f"Successfully saved annotated video to: {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Squat Form from Video")
    parser.add_argument("--video", "-v", required=True, help="Path to input video file")
    args = parser.parse_args()
    
    run_video_inference(args.video)
