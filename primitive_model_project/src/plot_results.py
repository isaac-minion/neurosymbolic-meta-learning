
import pandas as pd
import matplotlib.pyplot as plt

def plot_training_results():
    """
    Reads the training log and generates plots for loss and accuracy.
    """
    log_path = 'primitive_model_project/training_log.csv'
    try:
        history_df = pd.read_csv(log_path)
    except FileNotFoundError:
        print(f"Log file not found at '{log_path}'. Please run train.py first.")
        return

    # Plot 1: Loss vs. Epochs
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history_df['epoch'], history_df['loss'], label='Training Loss')
    plt.title('Loss vs. Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()

    # Plot 2: Accuracy vs. Epochs
    plt.subplot(1, 2, 2)
    plt.plot(history_df['epoch'], history_df['accuracy'], label='Training Accuracy', color='orange')
    plt.title('Accuracy vs. Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.grid(True)
    plt.legend()
    
    plt.tight_layout()
    plot_path = 'primitive_model_project/plots/01_training_performance.png'
    plt.savefig(plot_path)
    plt.close()

    print(f"Training performance plots saved to '{plot_path}'.")

if __name__ == "__main__":
    plot_training_results()
