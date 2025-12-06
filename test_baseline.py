"""
Quick test script for baseline model
Tests with 5 epochs to verify the pipeline works
"""
import torch
from dataset import get_dataloaders
from train_baseline import train_baseline

print("=" * 60)
print("BASELINE MODEL - QUICK TEST (5 EPOCHS)")
print("=" * 60)

# Configuration
config = {
    'batch_size': 8,
    'img_size': 512,
    'num_workers': 4,
    'epochs': 5,
    'use_videos': False  # Using synthetic images for quick test
}

print("\nConfiguration:")
for k, v in config.items():
    print(f"  {k}: {v}")

# Check GPU
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"\nDevice: {device}")
if device == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

# Load dataset
print("\n" + "=" * 60)
print("Loading dataset...")
print("=" * 60)
train_loader, val_loader, num_classes = get_dataloaders(
    batch_size=config['batch_size'],
    img_size=config['img_size'],
    num_workers=config['num_workers'],
    use_videos=config['use_videos']
)

print(f"\nDataset ready:")
print(f"  Train batches: {len(train_loader)}")
print(f"  Val batches: {len(val_loader)}")
print(f"  Number of classes: {num_classes}")

# Train
print("\n" + "=" * 60)
print("Starting training...")
print("=" * 60)

model, history = train_baseline(
    train_loader,
    val_loader,
    num_classes=num_classes,
    epochs=config['epochs'],
    device=device
)

print("\n" + "=" * 60)
print("QUICK TEST COMPLETE!")
print("=" * 60)
print("\nResults summary:")
print(f"  Final train dice: {history['train_dice'][-1]:.4f}")
print(f"  Final val dice: {history['val_metrics'][-1]['dice']:.4f}")
print(f"  Final val IoU: {history['val_metrics'][-1]['iou']:.4f}")
print(f"  Final val precision: {history['val_metrics'][-1]['precision']:.4f}")
print(f"  Final val recall: {history['val_metrics'][-1]['recall']:.4f}")
print(f"  Final pixel accuracy: {history['val_metrics'][-1]['pixel_accuracy']:.4f}")

print("\nModel saved to:")
print("  - /root/scripts/baseline_best.pth")
print("  - /root/scripts/baseline_final.pth")
print("  - /root/scripts/baseline_history.json")

print("\n" + "=" * 60)
print("NOTE: This test uses synthetic images generated from masks.")
print("For production use, extract actual video frames for better accuracy.")
print("=" * 60)
