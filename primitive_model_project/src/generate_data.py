
import torch
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons

def generate_and_save_data():
    """
    Generates a 'two moons' dataset and saves it.
    Also creates a plot to visualize the data distribution.
    """
    # Generate the dataset
    X, y = make_moons(n_samples=1000, noise=0.1, random_state=42)
    
    # Convert to PyTorch tensors
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.long)

    # Save the tensors
    torch.save(X_tensor, 'primitive_model_project/data/features.pt')
    torch.save(y_tensor, 'primitive_model_project/data/labels.pt')

    print("Data generated and saved to 'primitive_model_project/data/'.")

    # Plot the data
    plt.figure(figsize=(8, 6))
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.viridis, edgecolors='k')
    plt.title('Generated Primitive Data ("Two Moons")')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plot_path = 'primitive_model_project/plots/00_data_visualization.png'
    plt.savefig(plot_path)
    plt.close()
    
    print(f"Data visualization saved to '{plot_path}'.")

if __name__ == "__main__":
    generate_and_save_data()
