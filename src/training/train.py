import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import os
import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt
import sys
# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.data.dataset import AgeDataset
from src.models.baseline import MultiTaskCNN
from src.models.pretrained import MultiTaskResNet50, MultiTaskVGG

def train_model(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Transforms
    # ImageNet Mean and Std are required for pretrained models
    # We apply them to Custom model too for consistency, or keep it [0,1].
    # Result: Better convergence for ResNet/VGG.
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(45),
        transforms.RandomAffine(degrees=0, shear=11, scale=(0.85, 1.15)), 
        transforms.ToTensor(),
        normalize
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        normalize
    ])
    
    # Datasets
    train_dataset = AgeDataset(
        csv_file=os.path.join(args.data_dir, 'dataset.csv'),
        root_dir=args.data_dir,
        split='train',
        transform=train_transform
    )
    
    val_dataset = AgeDataset(
        csv_file=os.path.join(args.data_dir, 'dataset.csv'),
        root_dir=args.data_dir,
        split='test',
        transform=val_transform
    )
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    
    # Model Selection
    if args.model.lower() == 'custom':
        model = MultiTaskCNN().to(device)
    elif args.model.lower() == 'resnet50':
        model = MultiTaskResNet50(pretrained=True).to(device)
    elif args.model.lower() == 'vgg16':
        model = MultiTaskVGG(version='vgg16', pretrained=True).to(device)
    elif args.model.lower() == 'vgg19':
        model = MultiTaskVGG(version='vgg19', pretrained=True).to(device)
    else:
        raise ValueError(f"Unsupported model: {args.model}")
    
    # Losses
    # Losses
    criterion_age = nn.MSELoss()
    # criterion_gender = nn.BCELoss()
    
    # Optimizer selection
    # Adjust LR for pretrained models if using default
    learning_rate = args.lr
    if args.model.lower() != 'custom' and args.lr == 0.001:
        print("Using lower learning rate (1e-4) for pretrained model fine-tuning.")
        learning_rate = 1e-4

    if args.optimizer.lower() == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    elif args.optimizer.lower() == 'adamax':
        optimizer = optim.Adamax(model.parameters(), lr=learning_rate)
    elif args.optimizer.lower() == 'adagrad':
        optimizer = optim.Adagrad(model.parameters(), lr=learning_rate)
    elif args.optimizer.lower() == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)
    elif args.optimizer.lower() == 'adadelta':
        optimizer = optim.Adadelta(model.parameters(), lr=learning_rate)
    else:
        raise ValueError(f"Unsupported optimizer: {args.optimizer}")
    
    # Update output dir to include model and optimizer name
    # structure: output_dir/model_name/optimizer_name/
    run_output_dir = os.path.join(args.output_dir, args.model.lower(), args.optimizer.lower())
    os.makedirs(run_output_dir, exist_ok=True)
    
    best_val_loss = float('inf')
    train_losses = []
    val_losses = []
    
    print(f"Starting training {args.model} with {args.optimizer} for {args.epochs} epochs...")
    
    patience = 5
    patience_counter = 0
    
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        age_mae = 0.0
        # gender_acc = 0.0
        total_samples = 0
        
        for images, targets in tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}"):
            images = images.to(device)
            age_targets = targets['age'].to(device).float().unsqueeze(1) # [Batch, 1]
            # Gender removed
            
            optimizer.zero_grad()
            age_preds = model(images) # [Batch, 1]
            
            loss = criterion_age(age_preds, age_targets)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            
            # Metrics: MAE
            age_mae += torch.abs(age_preds - age_targets).sum().item()
            
            total_samples += images.size(0)
            
        epoch_loss = running_loss / total_samples
        epoch_age_mae = age_mae / total_samples
        train_losses.append(epoch_loss)
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_age_mae = 0.0
        val_total = 0
        
        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(device)
                age_targets = targets['age'].to(device).float().unsqueeze(1)
                
                age_preds = model(images)
                
                loss = criterion_age(age_preds, age_targets)
                val_loss += loss.item() * images.size(0)
                
                val_age_mae += torch.abs(age_preds - age_targets).sum().item()
                
                val_total += images.size(0)
                
        val_loss = val_loss / val_total
        val_age_mae = val_age_mae / val_total
        val_losses.append(val_loss)
        
        print(f"Epoch {epoch+1}: Train Loss: {epoch_loss:.4f} (Age MAE: {epoch_age_mae:.2f})")
        print(f"          Val Loss: {val_loss:.4f} (Age MAE: {val_age_mae:.2f})")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(run_output_dir, 'best_multitask_model.pth'))
            print("Saved new best model.")
        else:
            patience_counter += 1
            print(f"No improvement. Patience: {patience_counter}/{patience}")
            
        if patience_counter >= patience:
            print("Early stopping triggered.")
            break

    # Save metrics for comparison
    metrics = {
        'train_losses': train_losses,
        'val_losses': val_losses
    }
    torch.save(metrics, os.path.join(run_output_dir, 'metrics.pth'))

    # Plot
    plt.figure()
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.legend()
    plt.title(f'Multi-Task Model Training ({args.model} - {args.optimizer})')
    plt.savefig(os.path.join(run_output_dir, 'training_curve.png'))
    print("Training finished.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default=r'c:\Users\Lenovo\Desktop\CV_Final_Project\data\Processed')
    parser.add_argument('--output_dir', type=str, default=r'c:\Users\Lenovo\Desktop\CV_Final_Project\outputs')
    parser.add_argument('--epochs', type=int, default=50) 
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--optimizer', type=str, default='adam', choices=['adam', 'adamax', 'adagrad', 'sgd', 'adadelta'])
    parser.add_argument('--model', type=str, default='custom', choices=['custom', 'resnet50', 'vgg16', 'vgg19'])
    
    args = parser.parse_args()
    train_model(args)
