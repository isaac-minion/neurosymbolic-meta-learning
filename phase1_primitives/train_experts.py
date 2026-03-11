import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from model import MicroTransformer
from dataset_generators import (
    generate_modulo_math, 
    generate_caesar_cipher, 
    generate_sequence_reversal, 
    generate_bracket_matcher
)
import os

def train_expert(expert_name, dataset, vocab_size, epochs=15, batch_size=64):
    print(f"\n--- Training Expert: {expert_name} ---")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Initialize our Phase 1 Control Group Primitive
    model = MicroTransformer(vocab_size=vocab_size).to(device)
    
    # Standard multi-class classification setup
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    
    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0
        
        for batch_x, batch_y in dataloader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            logits = model(batch_x) # Phase 1: We want the final logits, not just the latent vector
            
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            # Calculate accuracy
            predictions = torch.argmax(logits, dim=-1)
            correct += (predictions == batch_y).sum().item()
            total += batch_y.size(0)
            
        acc = 100.0 * correct / total
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(dataloader):.4f} | Accuracy: {acc:.2f}%")
            
    # Freeze the expert for Phase 2!
    for param in model.parameters():
        param.requires_grad = False
        
    os.makedirs("weights", exist_ok=True)
    save_path = f"weights/{expert_name}.pt"
    torch.save(model.state_dict(), save_path)
    print(f"✅ Expert '{expert_name}' frozen and saved to {save_path}")

if __name__ == "__main__":
    # 1. Train Modulo 12
    ds_mod, v_mod = generate_modulo_math(10000)
    train_expert("expert_modulo_math", ds_mod, v_mod)
    
    # 2. Train Caesar Cipher
    ds_caes, v_caes = generate_caesar_cipher(10000)
    train_expert("expert_caesar_cipher", ds_caes, v_caes)
    
    # 3. Train Sequence Reversal
    ds_rev, v_rev = generate_sequence_reversal(10000)
    train_expert("expert_sequence_reversal", ds_rev, v_rev)
    
    # 4. Train Bracket Matcher
    ds_brack, v_brack = generate_bracket_matcher(10000)
    train_expert("expert_bracket_matcher", ds_brack, v_brack)
