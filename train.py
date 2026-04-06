import torch
import torch.nn as nn
from autoencoder import LSTMAutoencoder
from data_parser import prepare_dataset
from features import extract_features
# Import synthetics from our test script to build training robustness
from test_synthetic import simulate_shallow_squat, simulate_knee_valgus, simulate_forward_lean
import numpy as np

def pad_sequences(sequences, max_len):
    padded = np.zeros((len(sequences), max_len, sequences[0].shape[1]))
    for i, seq in enumerate(sequences):
        length = min(len(seq), max_len)
        padded[i, :length, :] = seq[:length]
    return padded

def train_autoencoder(train_dir, epochs=50, batch_size=8, model_path="autoencoder.pth"):
    print("Loading data...")
    dataset = prepare_dataset(train_dir)
    
    print("Synthesizing diverse human movements...")
    # Inject bad squats so the autoencoder learns generic human boundaries,
    # rather than classifying bad human form as a non-human anomaly!
    augmented_dataset = []
    for seq in dataset:
        augmented_dataset.append(seq)
        augmented_dataset.append(simulate_shallow_squat(seq))
        augmented_dataset.append(simulate_knee_valgus(seq))
        augmented_dataset.append(simulate_forward_lean(seq))
        
    print(f"Total sequences for training (w/ synthetics): {len(augmented_dataset)}")
    
    print("Extracting features...")
    # Features.py now returns (features, phases). We only need features for the AE
    feature_seqs = [extract_features(seq)[0] for seq in augmented_dataset]
    
    all_feats = np.concatenate(feature_seqs, axis=0)
    mean = np.mean(all_feats, axis=0)
    std = np.std(all_feats, axis=0) + 1e-6
    
    np.save("feature_mean.npy", mean)
    np.save("feature_std.npy", std)
    
    # Normalize
    norm_feature_seqs = [(seq - mean) / std for seq in feature_seqs]
    
    # Augment with Gaussian noise to improve domain robustness
    noisy_seqs = []
    for seq in norm_feature_seqs:
        noisy_seqs.append(seq)
        noise = np.random.normal(0, 0.1, seq.shape) # 10% structural noise
        noisy_seqs.append(seq + noise)
        
    max_len = max([len(seq) for seq in noisy_seqs])
    print(f"Max sequence length: {max_len}")
    
    padded_seqs = pad_sequences(noisy_seqs, max_len)
    tensor_data = torch.FloatTensor(padded_seqs)
    
    from torch.utils.data import DataLoader, TensorDataset
    dataset_torch = TensorDataset(tensor_data, tensor_data)
    loader = DataLoader(dataset_torch, batch_size=batch_size, shuffle=True)
    
    model = LSTMAutoencoder(input_dim=13, hidden_dim=32, num_layers=2)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    model.train()
    print("Training autoencoder...")
    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            recon = model(batch_x)
            loss = criterion(recon, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        if (epoch+1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss/len(loader):.4f}")
            
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")
    
if __name__ == "__main__":
    train_dir = r"c:\Users\sriha\Desktop\ivp_proj\train"
    train_autoencoder(train_dir)
