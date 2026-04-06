import torch
import torch.nn as nn
import numpy as np
from autoencoder import LSTMAutoencoder
from heuristics import evaluate_heuristics
from features import extract_features
from data_parser import prepare_dataset

def evaluate_squat(sequence, model_path="autoencoder.pth"):
    # 1. Feature Extraction & Phase Segmentation
    features, phases = extract_features(sequence)
    
    # 2. Phase-Aware Heuristics
    scores, phase_breakdown = evaluate_heuristics(features, phases)
    depth_score = scores['depth']
    valgus_score = scores['valgus']
    back_score = scores['back']
    sym_score = scores['symmetry']
    
    # 3. Anomaly Detection
    try:
        mean = np.load("feature_mean.npy")
        std = np.load("feature_std.npy")
    except FileNotFoundError:
        mean = np.zeros(13)
        std = np.ones(13)
        
    norm_features = (features - mean) / std
    tensor_input = torch.FloatTensor(norm_features).unsqueeze(0) 
    
    # Note: LSTMAutoencoder strictly uses 13 dims now
    model = LSTMAutoencoder(input_dim=13, hidden_dim=32, num_layers=2)
    model.load_state_dict(torch.load(model_path))
    model.eval()
    
    with torch.no_grad():
        recon = model(tensor_input)
        mse_loss = nn.MSELoss()(recon, tensor_input).item()
        
    anomaly_mse = mse_loss
    
    # 4. Score Fusion (Compositional Math)
    # Smooth normalization of MSE via tanh function. A 5.0 MSE is considered highly anomalous.
    anomaly_norm = np.tanh(anomaly_mse / 5.0) 
    stability_score = 1.0 - anomaly_norm
    
    w_depth = 0.30
    w_valgus = 0.20
    w_back = 0.20
    w_sym = 0.15
    w_anom = 0.15
    
    form_score = 100.0 * (
        w_depth * depth_score +
        w_valgus * valgus_score +
        w_back * back_score +
        w_sym * sym_score +
        w_anom * stability_score
    )
    form_score = max(0.0, min(100.0, form_score))
    
    # 5. Intelligent Coaching Feedback (Strict Priority Mapping)
    components = {
        "Depth": round(depth_score * 100, 1),
        "Valgus": round(valgus_score * 100, 1),
        "Back": round(back_score * 100, 1),
        "Symmetry": round(sym_score * 100, 1),
        "Stability": round(stability_score * 100, 1)
    }

    # DECISION LOGIC
    scores_list = list(components.values())
    if all(s >= 85 for s in scores_list):
        overall_rating = "Excellent"
    elif any(s < 60 for s in scores_list):
        overall_rating = "Poor"
    else:
        moderate_count = sum(60 <= s <= 74 for s in scores_list)
        if moderate_count >= 2:
            overall_rating = "Needs Improvement"
        else:
            overall_rating = "Good"

    # KEY ISSUES (<75, ordered worst to best)
    issues = {k: v for k, v in components.items() if v < 75}
    sorted_issues = sorted(issues.items(), key=lambda item: item[1]) 
    key_issues = [k for k, v in sorted_issues]

    # COACHING CUES
    cues_map = {
        "Depth": "Squat deeper until hips drop below the knees.",
        "Valgus": "Actively push knees outward against imaginary resistance.",
        "Back": "Brace core, keep chest high, and maintain a neutral spine.",
        "Symmetry": "Shift center of gravity to distribute weight evenly across both feet.",
        "Stability": "Control the descent to eliminate jerky, uncoordinated motion."
    }

    if all(s >= 85 for s in scores_list):
        coaching_cues = ["Form is strong. No major corrections needed."]
    else:
        coaching_cues = [cues_map[issue] for issue in key_issues]
        
    return {
        "form_score": round(form_score, 1),
        "components": components,
        "anomaly_mse": round(anomaly_mse, 4),
        "overall_rating": overall_rating,
        "key_issues": key_issues,
        "coaching_cues": coaching_cues,
        "phase_breakdown": phase_breakdown
    }

if __name__ == "__main__":
    train_dir = r"c:\Users\sriha\Desktop\ivp_proj\train"
    dataset = prepare_dataset(train_dir)
    if dataset:
        fb = evaluate_squat(dataset[0])
        print("Evaluation Feedback:")
        import pprint
        pprint.pprint(fb)
