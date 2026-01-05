import os
import subprocess
import argparse
import matplotlib.pyplot as plt
import torch
from pathlib import Path

def run_comparison(data_dir, output_dir, epochs=5):
    optimizers = ['adam', 'adamax', 'adagrad', 'sgd', 'adadelta']
    
    # Run training for each optimizer
    for opt in optimizers:
        print(f"Running training with {opt}...")
        cmd = [
            "python", "src/training/train.py",
            "--data_dir", data_dir,
            "--output_dir", output_dir,
            "--optimizer", opt,
            "--epochs", str(epochs),
            "--batch_size", "32" 
        ]
        subprocess.run(cmd, check=True)
        
    # Plot results
    plt.figure(figsize=(10, 6))
    
    for opt in optimizers:
        metrics_path = os.path.join(output_dir, opt, 'metrics.pth')
        if os.path.exists(metrics_path):
            metrics = torch.load(metrics_path)
            val_losses = metrics['val_losses']
            plt.plot(val_losses, label=f'{opt}')
        else:
            print(f"Metrics not found for {opt}")
            
    plt.title('Validation Loss Comparison by Optimizer')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    save_path = os.path.join(output_dir, 'optimizer_comparison.png')
    plt.savefig(save_path)
    print(f"Comparison plot saved to {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default=r'data/Processed_Aligned')
    parser.add_argument('--output_dir', type=str, default=r'outputs/optimizer_comparison')
    parser.add_argument('--epochs', type=int, default=5)
    
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    
    run_comparison(args.data_dir, args.output_dir, args.epochs)
