import torch
import torch.nn as nn
import math

class MicroTransformerExpert(nn.Module):
    """
    A minimal, standardized Transformer designed to be used as a "Primitive Expert".
    
    Architecture Specs:
    - Embedding Dimension: 64 (Our 'Universal Latent Space' standard)
    - Layers: 2
    - Heads: 4
    - Output: Standardized 64-dimensional vector (Mean Pooled) OR sequence prediction
    """
    def __init__(self, vocab_size, d_model=64, n_heads=4, n_layers=2, max_seq_len=128):
        super().__init__()
        self.d_model = d_model
        
        # 1. Embedding Layer
        self.token_emb = nn.Embedding(vocab_size, d_model)
        
        # 2. Positional Encoding (Learnable for simplicity on small sequences)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        
        # 3. Transformer Encoder Blocks
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=n_heads, 
            dim_feedforward=d_model * 4, 
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        # 4. Task-Specific Output Head (Linear Probe)
        # We project the 64-dimensional latent space back to the vocabulary size
        # to calculate cross-entropy loss during primitive training.
        self.unembed = nn.Linear(d_model, vocab_size)

    def forward(self, x, return_latent=False):
        """
        x: Tensor of shape (batch_size, seq_len) containing integer tokens.
        return_latent: If True, bypasses the final linear head and returns the 
                       64-dimensional 'Universal Latent Space' vector.
        """
        seq_len = x.size(1)
        
        # Generate position indices [0, 1, 2, ..., seq_len-1]
        positions = torch.arange(0, seq_len, device=x.device).unsqueeze(0)
        
        # Add embeddings and positional encodings
        x_emb = self.token_emb(x) + self.pos_emb(positions)
        
        # Pass through the Transformer layers
        # Output shape: (batch_size, seq_len, d_model)
        hidden_states = self.transformer(x_emb)
        
        if return_latent:
            # To act as a 'Universal API', we take the Mean Pooling of the sequence.
            # This condenses the sequence into a single 64-dimensional vector.
            latent_vector = hidden_states.mean(dim=1)
            return latent_vector
            
        # Standard forward pass for training the primitive
        logits = self.unembed(hidden_states)
        return logits
