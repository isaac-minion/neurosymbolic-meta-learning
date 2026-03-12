import torch
import torch.nn as nn
import torch.optim as optim
import os
import matplotlib.pyplot as plt
from architecture import MicroTransformerExpert
from dataset_generators import generate_modulo_math_dataset, generate_sequence_reversal_dataset, generate_bracket_matcher_dataset

def train_expert(model, X_train, Y_train, epochs=250, lr=0.001, task_type="classification"):
    """
    Standard training loop for the primitive experts.
    Returns a list of loss values per epoch for graphing.
    """
    # High weight decay encourages Grokking by pushing for smaller, cleaner circuits
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    criterion = nn.CrossEntropyLoss()
    
    model.train()
    loss_history = []
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        # Forward pass
        logits = model(X_train)
        
        if task_type == "classification":
            # For classification tasks (Modulo, Brackets), we want the final global prediction.
            # We mean-pool the sequence dimension to get a single logit vector per batch item.
            logits = logits.mean(dim=1) 
            loss = criterion(logits, Y_train)
        elif task_type == "sequence":
            # For tasks like reversal, we want to predict the whole sequence token by token.
            loss = criterion(logits.view(-1, logits.size(-1)), Y_train.view(-1))
            
        # Backward pass
        loss.backward()
        optimizer.step()
        
        loss_val = loss.item()
        loss_history.append(loss_val)
        
        if epoch % 50 == 0:
            print(f"  Epoch {epoch} | Loss: {loss_val:.4f}")
            
    return loss_history

def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("graphs", exist_ok=True)
    
    all_losses = {}
    
    # --- Modulo Math (Base 12) ---
    print("--- Training Modulo Math Expert (Clock Math) ---")
    X, Y = generate_modulo_math_dataset(num_samples=10000, mod_base=12)
    model_mod = MicroTransformerExpert(vocab_size=12)
    loss_mod = train_expert(model_mod, X, Y, epochs=300, task_type="classification")
    torch.save(model_mod.state_dict(), "models/expert_modulo_12.pt")
    all_losses['Modulo Math'] = loss_mod
    print("✅ Saved Modulo 12 Expert!\n")
    
    # --- Sequence Reversal ---
    print("--- Training Sequence Reversal Expert ---")
    X, Y = generate_sequence_reversal_dataset(num_samples=10000, vocab_size=20)
    model_rev = MicroTransformerExpert(vocab_size=20)
    loss_rev = train_expert(model_rev, X, Y, epochs=300, task_type="sequence")
    torch.save(model_rev.state_dict(), "models/expert_reversal.pt")
    all_losses['Sequence Reversal'] = loss_rev
    print("✅ Saved Sequence Reversal Expert!\n")
    
    # --- Bracket Matcher ---
    print("--- Training Bracket Matcher Expert (Dyck Language) ---")
    X, Y = generate_bracket_matcher_dataset(num_samples=10000)
    # Vocab: 0='(', 1=')', 2='PAD'. So vocab_size=3.
    model_bracket = MicroTransformerExpert(vocab_size=3) 
    loss_brack = train_expert(model_bracket, X, Y, epochs=300, task_type="classification")
    torch.save(model_bracket.state_dict(), "models/expert_brackets.pt")
    all_losses['Bracket Matcher'] = loss_brack
    print("✅ Saved Bracket Matcher Expert!\n")

    # --- Plotting the Loss Curves ---
    print("Generating training graphs...")
    plt.figure(figsize=(10, 6))
    for name, losses in all_losses.items():
        plt.plot(losses, label=name, linewidth=2)
    
    plt.title('Phase 1 Primitive Experts: Training Loss (Grokking Phase)', fontsize=14)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Cross Entropy Loss', fontsize=12)
    plt.yscale('log') # Log scale helps see the sudden drop during grokking
    plt.legend(fontsize=10)
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig('graphs/training_loss_curves.png', dpi=300)
    print("✅ Graphs saved to phase1_primitives/graphs/training_loss_curves.png")
    
    print("\nPhase 1 Control Group Successfully Built and Frozen.")

if __name__ == "__main__":
    main()
