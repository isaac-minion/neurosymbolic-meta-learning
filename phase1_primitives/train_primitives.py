import torch
import torch.nn as nn
import torch.optim as optim
import os
from architecture import MicroTransformerExpert
from dataset_generators import generate_modulo_math_dataset, generate_sequence_reversal_dataset, generate_bracket_matcher_dataset

def train_expert(model, X_train, Y_train, epochs=200, lr=0.001, task_type="classification"):
    """
    Standard training loop for the primitive experts.
    """
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1.0) # High weight decay encourages Grokking!
    criterion = nn.CrossEntropyLoss()
    
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        logits = model(X_train)
        
        if task_type == "classification":
            # We care about the final prediction (usually the last token's output, or a pooled output)
            # For simplicity in this toy script, we just take the mean of the sequence logits 
            # or the last token depending on the task. Let's take the mean for global classification tasks.
            logits = logits.mean(dim=1) 
            loss = criterion(logits, Y_train)
        elif task_type == "sequence":
            # For tasks like reversal, we want to predict the whole sequence
            loss = criterion(logits.view(-1, logits.size(-1)), Y_train.view(-1))
            
        loss.backward()
        optimizer.step()
        
        if epoch % 50 == 0:
            print(f"Epoch {epoch} | Loss: {loss.item():.4f}")

def main():
    os.makedirs("models", exist_ok=True)
    
    print("--- Training Modulo Math Expert ---")
    X, Y = generate_modulo_math_dataset(mod_base=12)
    # Vocab size is 12 (numbers 0-11). We use 12 for the mod base.
    model_mod = MicroTransformerExpert(vocab_size=12)
    train_expert(model_mod, X, Y, epochs=300, task_type="classification")
    torch.save(model_mod.state_dict(), "models/expert_modulo_12.pt")
    print("Saved Modulo 12 Expert!\n")
    
    print("--- Training Sequence Reversal Expert ---")
    X, Y = generate_sequence_reversal_dataset(vocab_size=20)
    model_rev = MicroTransformerExpert(vocab_size=20)
    train_expert(model_rev, X, Y, epochs=300, task_type="sequence")
    torch.save(model_rev.state_dict(), "models/expert_reversal.pt")
    print("Saved Sequence Reversal Expert!\n")
    
    print("--- Training Bracket Matcher Expert ---")
    X, Y = generate_bracket_matcher_dataset()
    model_bracket = MicroTransformerExpert(vocab_size=3) # 0, 1, and 2 (PAD)
    train_expert(model_bracket, X, Y, epochs=300, task_type="classification")
    torch.save(model_bracket.state_dict(), "models/expert_brackets.pt")
    print("Saved Bracket Matcher Expert!\n")
    
    print("Phase 1 Control Group Successfully Built and Frozen.")

if __name__ == "__main__":
    main()
