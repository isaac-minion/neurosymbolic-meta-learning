import torch
import torch.nn as nn
import torch.nn.functional as F

class MicroTransformer(nn.Module):
    """
    A tiny Transformer built to extract a Universal Latent Representation (D=64).
    Instead of 100 Billion parameters, this uses ~50k parameters so we can train 
    it perfectly in minutes and load dozens of them simultaneously.
    """
    def __init__(self, vocab_size, d_model=64, n_layers=2, n_heads=4, max_seq_len=32):
        super().__init__()
        self.d_model = d_model
        
        # 1. Embed the discrete inputs into continuous math space
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        
        # 2. The Core Brain: PyTorch's native Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=n_heads, 
            dim_feedforward=d_model * 4, 
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        # 3. The Universal Latent Space Adapter (D=64)
        # This forces the network to summarize its entire thought process into
        # exactly 64 numbers, creating our Universal API for Phase 2 routing.
        self.universal_bottleneck = nn.Linear(d_model, d_model)
        
        # 4. The Output Decoder (Only used during Phase 1 training)
        self.decoder = nn.Linear(d_model, vocab_size)

    def forward(self, x, return_latent=False):
        """
        x shape: (Batch, Sequence_Length)
        """
        B, seq_len = x.shape
        
        # Create positional indices (0, 1, 2, ...)
        positions = torch.arange(0, seq_len, device=x.device).unsqueeze(0).expand(B, seq_len)
        
        # Add Token embeddings + Positional embeddings
        x_emb = self.token_emb(x) + self.pos_emb(positions)
        
        # Pass through the Transformer
        hidden_states = self.transformer(x_emb)
        
        # For our Toy Tasks, the final answer always relies on the entire sequence.
        # We mean-pool across the sequence length to get 1 vector per batch item.
        pooled_hidden = hidden_states.mean(dim=1)
        
        # Pass through the Bottleneck to enforce our Universal Latent Geometry
        latent_vector = self.universal_bottleneck(pooled_hidden)
        
        if return_latent:
            # PHASE 2: The Apprentice only wants to read this vector!
            return latent_vector
            
        # PHASE 1: Normal training. Guess the answer.
        logits = self.decoder(latent_vector)
        return logits
