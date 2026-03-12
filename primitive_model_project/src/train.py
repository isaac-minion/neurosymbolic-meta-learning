
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import pandas as pd
import time
from model import PrimitiveModel

def train_model():
    """
    Loads the primitive data, trains the model, and saves the
    training history and the final model.
    """
    # Check for CUDA availability
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load data
    try:
        X = torch.load('primitive_model_project/data/features.pt')
        y = torch.load('primitive_model_project/data/labels.pt')
    except FileNotFoundError:
        print("Data not found. Please run generate_data.py first.")
        return

    # Create a dataset and dataloader
    dataset = TensorDataset(X, y)
    train_loader = DataLoader(dataset, batch_size=64, shuffle=True)

    # Initialize model, loss, and optimizer
    model = PrimitiveModel().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Training loop
    epochs = 100
    history = []
    start_time = time.time()

    print("Starting model training...")
    for epoch in range(epochs):
        epoch_loss = 0
        correct_predictions = 0
        total_samples = 0

        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_samples += batch_y.size(0)
            correct_predictions += (predicted == batch_y).sum().item()

        avg_loss = epoch_loss / len(train_loader)
        accuracy = (correct_predictions / total_samples) * 100
        
        history.append({
            'epoch': epoch + 1,
            'loss': avg_loss,
            'accuracy': accuracy
        })

        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%")

    end_time = time.time()
    print(f"Training finished in {end_time - start_time:.2f} seconds.")

    # Save training history
    history_df = pd.DataFrame(history)
    log_path = 'primitive_model_project/training_log.csv'
    history_df.to_csv(log_path, index=False)
    print(f"Training log saved to '{log_path}'.")

    # Save the model
    model_path = 'primitive_model_project/models/primitive_model.pth'
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to '{model_path}'.")

if __name__ == "__main__":
    train_model()
