import os
import subprocess
import argparse
import matplotlib.pyplot as plt
import torch
from pathlib import Path

def run_comparison(data_dir, output_dir, epochs=5):
    models = ['custom', 'resnet50', 'vgg16', 'vgg19']
    optimizer = 'adam' # Use Adam for consistency
    
    # Run training for each model
    for model_name in models:
        print(f"Running comparison for {model_name}...")
        cmd = [
            "python", "src/training/train.py",
            "--data_dir", data_dir,
            "--output_dir", output_dir,
            "--model", model_name,
            "--optimizer", optimizer,
            "--epochs", str(epochs),
            "--batch_size", "16", # Lower batch size for VGG memory safety
            "--lr", "0.0001" # Lower LR for pretrained finetuning verification
        ]
        
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as e:
            print(f"Failed to train {model_name}: {e}")
            continue
        
    # Plot results
    plt.figure(figsize=(10, 6))
    
    for model_name in models:
        # Path structure: output_dir/model_name/optimizer/metrics.pth
        metrics_path = os.path.join(output_dir, model_name, optimizer, 'metrics.pth')
        if os.path.exists(metrics_path):
            metrics = torch.load(metrics_path)
            val_losses = metrics['val_losses']
            plt.plot(val_losses, label=f'{model_name}')
        else:
            print(f"Metrics not found for {model_name}")
            
    plt.title('Validation Loss Comparison by Model')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    save_path = os.path.join(output_dir, 'model_comparison.png')
    plt.savefig(save_path)
    print(f"Comparison plot saved to {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default=r'data/Processed_Aligned')
    parser.add_argument('--output_dir', type=str, default=r'outputs/model_comparison')
    parser.add_argument('--epochs', type=int, default=5)
    
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    
    run_comparison(args.data_dir, args.output_dir, args.epochs)
