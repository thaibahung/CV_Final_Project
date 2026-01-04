import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import os
import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt

from src.data.dataset import AgeDataset
from src.models.baseline import BaselineCNN

def train_model(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Transforms
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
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
        split='test', # Using 'test' split as validation for now based on folder structure
        transform=val_transform
    )
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0) # num_workers=0 for Windows compatibility often
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    
    model = BaselineCNN().to(device)
    
    criterion = nn.L1Loss() # MAE
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    best_mae = float('inf')
    train_losses = []
    val_maes = []
    
    print(f"Starting training for {args.epochs} epochs...")
    
    patience = 5
    patience_counter = 0
    
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        
        for images, ages in tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}"):
            images = images.to(device)
            ages = ages.to(device).unsqueeze(1) # [batch, 1]
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, ages)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            
        epoch_loss = running_loss / len(train_dataset)
        train_losses.append(epoch_loss)
        
        # Validation
        model.eval()
        val_mae = 0.0
        with torch.no_grad():
            for images, ages in val_loader:
                images = images.to(device)
                ages = ages.to(device).unsqueeze(1)
                
                outputs = model(images)
                val_mae += torch.abs(outputs - ages).sum().item()
                
        val_mae = val_mae / len(val_dataset)
        val_maes.append(val_mae)
        
        print(f"Epoch {epoch+1}: Train MAE (Loss): {epoch_loss:.4f}, Val MAE: {val_mae:.4f}")
        
        if val_mae < best_mae:
            best_mae = val_mae
            patience_counter = 0
            os.makedirs(args.output_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(args.output_dir, 'best_baseline_model.pth'))
            print(f"Saved new best model with Val MAE: {val_mae:.4f}")
        else:
            patience_counter += 1
            print(f"No improvement. Patience: {patience_counter}/{patience}")
            
        if patience_counter >= patience:
            print("Early stopping triggered.")
            break

    # Plot
    plt.figure()
    plt.plot(train_losses, label='Train MAE')
    plt.plot(val_maes, label='Val MAE')
    plt.legend()
    plt.title('Baseline Model Training')
    plt.savefig(os.path.join(args.output_dir, 'training_curve.png'))
    print("Training finished.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default=r'c:\Users\Lenovo\Desktop\CV_Final_Project\data\Processed')
    parser.add_argument('--output_dir', type=str, default=r'c:\Users\Lenovo\Desktop\CV_Final_Project\outputs')
    parser.add_argument('--epochs', type=int, default=50) # Increased default epochs since we have early stopping
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.001)
    
    args = parser.parse_args()
    train_model(args)
