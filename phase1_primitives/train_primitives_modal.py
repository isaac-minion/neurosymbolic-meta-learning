import modal
import os

app = modal.App("neurosymbolic-primitives-training")

image = modal.Image.debian_slim().pip_install("torch", "numpy", "matplotlib").add_local_dir("/home/isaac/projects/neurosymbolic-meta-learning/phase1_primitives", remote_path="/root")
vol = modal.NetworkFileSystem.from_name("neurosymbolic-models-vol", create_if_missing=True)

@app.function(image=image, network_file_systems={"/data": vol}, timeout=1200)
def train_expert(expert_type: str, shared_volume_path: str):
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from architecture import MicroTransformerExpert
    from dataset_generators import generate_modulo_math_dataset, generate_sequence_reversal_dataset, generate_bracket_matcher_dataset
    import os

    # Generate datasets and initialize model based on expert_type
    if expert_type == 'Modulo Math (Base 12)':
        X_train, Y_train, X_test, Y_test = generate_modulo_math_dataset(num_samples=12000, mod_base=12)
        model = MicroTransformerExpert(vocab_size=12)
        task_type = "classification"
    elif expert_type == 'Modulo Math (Base 7)':
        X_train, Y_train, X_test, Y_test = generate_modulo_math_dataset(num_samples=12000, mod_base=7)
        model = MicroTransformerExpert(vocab_size=7)
        task_type = "classification"
    elif expert_type == 'Sequence Reversal':
        X_train, Y_train, X_test, Y_test = generate_sequence_reversal_dataset(num_samples=12000, vocab_size=20)
        model = MicroTransformerExpert(vocab_size=20)
        task_type = "sequence"
    elif expert_type == 'Bracket Matcher':
        X_train, Y_train, X_test, Y_test = generate_bracket_matcher_dataset(num_samples=12000)
        model = MicroTransformerExpert(vocab_size=3)
        task_type = "classification"
    else:
        raise ValueError(f"Unknown expert type: {expert_type}")

    epochs = 100
    lr = 0.001
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    criterion = nn.CrossEntropyLoss()

    train_loss_history = []
    val_loss_history = []

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        
        logits = model(X_train)
        if task_type == "classification":
            logits = logits.mean(dim=1)
            loss = criterion(logits, Y_train)
        elif task_type == "sequence":
            loss = criterion(logits.view(-1, logits.size(-1)), Y_train.view(-1))
            
        loss.backward()
        optimizer.step()
        train_loss = loss.item()
        train_loss_history.append(train_loss)
        
        # Validation
        model.eval()
        with torch.no_grad():
            val_logits = model(X_test)
            if task_type == "classification":
                val_logits = val_logits.mean(dim=1)
                val_loss = criterion(val_logits, Y_test)
            elif task_type == "sequence":
                val_loss = criterion(val_logits.view(-1, val_logits.size(-1)), Y_test.view(-1))
            val_loss_history.append(val_loss.item())

    # Save model
    model_name = expert_type.replace(' ', '_').replace('(', '').replace(')', '') + ".pt"
    model_path = os.path.join(shared_volume_path, model_name)
    torch.save(model.state_dict(), model_path)
    
    return {
        "expert_type": expert_type,
        "train_loss_history": train_loss_history,
        "val_loss_history": val_loss_history
    }

@app.local_entrypoint()
def main():
    import matplotlib.pyplot as plt
    import os

    expert_types = [
        'Modulo Math (Base 12)',
        'Modulo Math (Base 7)',
        'Sequence Reversal',
        'Bracket Matcher'
    ]

    print("Starting parallel training on Modal...")
    results = list(train_expert.map(expert_types, ["/data"] * len(expert_types)))
    print("Training complete!")

    # Plotting
    os.makedirs("training_results", exist_ok=True)
    plt.figure(figsize=(12, 8))
    
    colors = ['b', 'g', 'r', 'c']
    
    for i, res in enumerate(results):
        name = res["expert_type"]
        color = colors[i % len(colors)]
        plt.plot(res["train_loss_history"], label=f"{name} (Train)", color=color, linestyle='-')
        plt.plot(res["val_loss_history"], label=f"{name} (Val)", color=color, linestyle='--')
        
    plt.title('Phase 1 Parallel Expert Training: Train vs Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Cross Entropy Loss')
    plt.yscale('log')
    plt.legend()
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.tight_layout()
    
    save_path = "training_results/all_experts_loss_curves.png"
    plt.savefig(save_path, dpi=300)
    print(f"Plot saved to {save_path}")

