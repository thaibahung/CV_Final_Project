import matplotlib.pyplot as plt
import re
import os

def parse_log_file(file_path):
    data = {}
    current_model = None
    
    with open(file_path, 'r') as f:
        lines = f.readlines()
        
    for line in lines:
        line = line.strip()
        if not line:
            continue
            
        # Check if line is a model name (not starting with Epoch)
        if not line.startswith('Epoch'):
            # It's likely a model name (Resnet50, Custom, Vgg16, Vgg19)
            # But wait, looking at the file, the 'Val Loss' lines are indented but might look like "Val Loss..." if we strip.
            # However, the file shows "          Val Loss:..." which definitely doesn't start with Epoch.
            
            # Let's distinguish between model name and Val Loss line
            if line.startswith('Val Loss'):
                # formatting: Val Loss: 86.3554 (Age MAE: 6.86)
                if current_model:
                    # Extract Val Loss and Val MAE
                    # Regex for: Val Loss: <float> (Age MAE: <float>)
                    match = re.search(r'Val Loss:\s*([\d\.]+)\s*\(Age MAE:\s*([\d\.]+)\)', line)
                    if match:
                        val_loss = float(match.group(1))
                        val_mae = float(match.group(2))
                        data[current_model]['val_loss'].append(val_loss)
                        data[current_model]['val_mae'].append(val_mae)
            
            elif line.startswith('Train Loss'):
                # Should not happen if format is "Epoch X: Train Loss..."
                pass
            
            else:
                # Assume it's a model name
                current_model = line.strip()
                if current_model not in data:
                    data[current_model] = {
                        'train_loss': [],
                        'train_mae': [],
                        'val_loss': [],
                        'val_mae': []
                    }
        
        elif line.startswith('Epoch'):
            # formatting: Epoch 1: Train Loss: 211.1336 (Age MAE: 10.23)
            if current_model:
                match = re.search(r'Train Loss:\s*([\d\.]+)\s*\(Age MAE:\s*([\d\.]+)\)', line)
                if match:
                    train_loss = float(match.group(1))
                    train_mae = float(match.group(2))
                    data[current_model]['train_loss'].append(train_loss)
                    data[current_model]['train_mae'].append(train_mae)

    return data

def plot_metrics(data, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    
    metrics = ['train_loss', 'val_loss', 'train_mae', 'val_mae']
    titles = {
        'train_loss': 'Training Loss Comparison',
        'val_loss': 'Validation Loss Comparison',
        'train_mae': 'Training MAE Comparison',
        'val_mae': 'Validation MAE Comparison'
    }
    ylabels = {
        'train_loss': 'Loss (MSE)',
        'val_loss': 'Loss (MSE)',
        'train_mae': 'MAE (Years)',
        'val_mae': 'MAE (Years)'
    }
    
    for metric in metrics:
        plt.figure(figsize=(10, 6))
        
        for model_name, model_data in data.items():
            values = model_data[metric]
            epochs = range(1, len(values) + 1)
            plt.plot(epochs, values, label=model_name, marker='.')
            
        plt.title(titles[metric])
        plt.xlabel('Epochs')
        plt.ylabel(ylabels[metric])
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.7)
        
        filename = f"{metric}_comparison.png"
        save_path = os.path.join(output_dir, filename)
        plt.savefig(save_path)
        plt.close()
        print(f"Saved plot to {save_path}")

if __name__ == "__main__":
    log_file = "mae.txt"
    # Ensure correct path if running from root
    if not os.path.exists(log_file):
        # try referencing from known location if script is run from slightly different place
        log_file = os.path.join(os.path.dirname(__file__), '../../mae.txt')
        
    output_dir = "outputs/comparison_plots"
    
    print(f"Reading log file: {log_file}")
    data = parse_log_file(log_file)
    
    print("Models found:", list(data.keys()))
    plot_metrics(data, output_dir)
