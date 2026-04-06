import os
import argparse

# --- BLOCK 1: DATA PARSING & NORMALIZATION ---
from data_parser import prepare_dataset

# --- BLOCK 2: FEATURE ENGINEERING ---
from features import extract_features

# --- BLOCK 3: HEURISTICS EVALUATION ---
from heuristics import evaluate_heuristics

# --- BLOCK 4: AUTOENCODER TRAINING ---
from train import train_autoencoder

# --- BLOCK 5: SCORING & FEEDBACK ---
from evaluate import evaluate_squat
from test_synthetic import simulate_shallow_squat, simulate_knee_valgus, simulate_forward_lean

# --- BLOCK 6: VIDEO INFERENCE ---
from video_inference import run_video_inference

def run_pipeline(train_dir, video_path=None):
    print("="*50)
    print(" SQUAT EVALUATION PIPELINE")
    print("="*50)
    
    # Check if the autoencoder model exists, otherwise train it using the Fit3D dataset
    model_path = "autoencoder.pth"
    if not os.path.exists(model_path):
        print("\n[INIT] Autoencoder model not found. Training on Fit3D dataset...")
        train_autoencoder(train_dir, epochs=50, batch_size=8, model_path=model_path)
    else:
        print("\n[INIT] Autoencoder already trained! Ready for evaluation.")
        
    if video_path and os.path.exists(video_path):
        print(f"\n[VIDEO INFERENCE] Processing video: {video_path}")
        run_video_inference(video_path, model_path)
    else:
        print("\n[TEST INFERENCE] No video provided. Running synthetic validation tests...\n")
        dataset = prepare_dataset(train_dir)
        if not dataset:
            print("No valid squat data found in train directory!")
            return
            
        sample_seq = dataset[0]
        
        print(" -> Normal Squat Evaluation:")
        fb_orig = evaluate_squat(sample_seq, model_path)
        import pprint; pprint.pprint(fb_orig)
        
        print("\n -> Evaluating Synthetic Shallow Squat:")
        shallow = simulate_shallow_squat(sample_seq)
        fb_shallow = evaluate_squat(shallow, model_path)
        pprint.pprint(fb_shallow)
        
        print("\n -> Evaluating Synthetic Knee Valgus:")
        valgus = simulate_knee_valgus(sample_seq)
        fb_valgus = evaluate_squat(valgus, model_path)
        pprint.pprint(fb_valgus)
        
        print("\n -> Evaluating Synthetic Forward Lean:")
        lean = simulate_forward_lean(sample_seq)
        fb_lean = evaluate_squat(lean, model_path)
        pprint.pprint(fb_lean)
        
    print("\nPipeline execution complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Main Pipeline for Squat Evaluation")
    parser.add_argument("--train_dir", default=r"c:\Users\sriha\Desktop\ivp_proj\train", help="Path to Fit3D train dir")
    parser.add_argument("--video", "-v", default=r"C:\Users\sriha\Downloads\5319753-uhd_2160_3840_25fps.mp4", help="Path to input video file to evaluate")
    args = parser.parse_args()
    
    run_pipeline(args.train_dir, args.video)
