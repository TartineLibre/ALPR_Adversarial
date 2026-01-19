import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
import argparse
import sys

from platejammer.utils.dataset import PlateDataset, get_transforms
from platejammer.models.surrogate import SurrogateALPR
from platejammer.config import Config

def train_surrogate(
    data_dir: str | Path,
    output_path: str | Path,
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 0.001
):
    """
    Train a surrogate model on the local dataset.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Training on {device}")
    
    # 1. Setup Data
    transform = get_transforms()
    dataset = PlateDataset(data_dir, transform=transform)
    
    # Split train/val (simple 90/10 split)
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    # val_loader = DataLoader(val_ds, batch_size=batch_size) # Not strictly needed for this quick proof of concept but good practice
    
    print(f"📊 Dataset: {len(dataset)} images found.")
    print(f"   Train: {len(train_ds)}, Val: {len(val_ds)}")
    
    if len(dataset) == 0:
        print("❌ No data found! Check input directory.")
        return

    # 2. Setup Model
    model = SurrogateALPR(max_len=10).to(device)
    
    # 3. Optimization
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    # 4. Training Loop
    best_loss = float("inf")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        correct_chars = 0
        total_chars = 0
        
        for batch_idx, batch in enumerate(train_loader):
            images = batch["image"].to(device)
            labels = batch["label"].to(device) # [B, max_len]
            
            optimizer.zero_grad()
            
            # Forward
            outputs = model(images) # [B, max_len, num_classes]
            
            # Loss computation
            # Flatten to [B*max_len, num_classes] for CrossEntropy
            loss = criterion(outputs.view(-1, model.num_classes), labels.view(-1))
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            # Accuracy metric
            preds = torch.argmax(outputs, dim=2)
            mask = labels != 36 # Ignore padding (36 is padding index)
            correct_chars += (preds[mask] == labels[mask]).sum().item()
            total_chars += mask.sum().item()
            
        avg_loss = total_loss / len(train_loader)
        acc = correct_chars / total_chars if total_chars > 0 else 0
        
        print(f"Epoch [{epoch+1}/{epochs}] Loss: {avg_loss:.4f} Char Acc: {acc:.1%}")
        
        # Save best
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), output_path)
            
    print(f"✅ Training complete. Model saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="Path to State-wise_OLX folder")
    parser.add_argument("--output", type=str, default="models/surrogate_best.pt")
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    
    train_surrogate(args.data, args.output, args.epochs)
