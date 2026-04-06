import torch
import torch.nn as nn

class LSTMAutoencoder(nn.Module):
    def __init__(self, input_dim=10, hidden_dim=32, num_layers=2):
        super(LSTMAutoencoder, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Encoder
        self.encoder = nn.LSTM(
            input_size=input_dim, 
            hidden_size=hidden_dim, 
            num_layers=num_layers, 
            batch_first=True
        )
        
        # Decoder
        self.decoder = nn.LSTM(
            input_size=hidden_dim, 
            hidden_size=hidden_dim, 
            num_layers=num_layers, 
            batch_first=True
        )
        
        self.output_layer = nn.Linear(hidden_dim, input_dim)
        
    def forward(self, x):
        # x is [batch_size, seq_len, input_dim]
        batch_size, seq_len, _ = x.size()
        
        # Encode
        _, (hidden, cell) = self.encoder(x)
        
        # hidden is [num_layers, batch_size, hidden_dim]
        # We use the last layer's hidden state to create the decoder input
        encoder_out = hidden[-1].unsqueeze(1).repeat(1, seq_len, 1) # [batch_size, seq_len, hidden_dim]
        
        # Decode
        decoder_out, _ = self.decoder(encoder_out, (hidden, cell))
        
        # Output mapping
        reconstruction = self.output_layer(decoder_out)
        
        return reconstruction

if __name__ == "__main__":
    model = LSTMAutoencoder()
    dummy_input = torch.randn(2, 50, 10)
    out = model(dummy_input)
    print(f"Model output shape: {out.shape} (Expected: 2, 50, 10)")
