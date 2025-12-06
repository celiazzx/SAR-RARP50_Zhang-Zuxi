"""
High-Precision Full Version Model
Uses DeepLabV3+ with advanced training techniques
"""
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
import numpy as np
from tqdm import tqdm
import json
from pathlib import Path
import ttach as tta  # Test Time Augmentation


class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance"""

    def __init__(self, alpha=0.25, gamma=2.0, num_classes=10):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.num_classes = num_classes

    def forward(self, logits, targets):
        """
        Args:
            logits: (B, C, H, W)
            targets: (B, H, W)
        """
        ce_loss = nn.functional.cross_entropy(logits, targets.long(), reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()


class CombinedLossAdvanced(nn.Module):
    """Advanced combined loss with Focal + Dice + Tversky"""

    def __init__(self, num_classes=10):
        super().__init__()
        self.focal = FocalLoss(num_classes=num_classes)
        self.dice = DiceLoss(num_classes=num_classes)
        self.tversky = TverskyLoss(num_classes=num_classes)

    def forward(self, logits, targets):
        focal_loss = self.focal(logits, targets)
        dice_loss = self.dice(logits, targets)
        tversky_loss = self.tversky(logits, targets)
        return 0.4 * focal_loss + 0.3 * dice_loss + 0.3 * tversky_loss


class DiceLoss(nn.Module):
    """Dice Loss"""

    def __init__(self, num_classes=10, ignore_index=0):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index

    def forward(self, logits, targets):
        probs = torch.softmax(logits, dim=1)
        dice_loss = 0

        for cls in range(self.num_classes):
            if cls == self.ignore_index:
                continue

            pred_cls = probs[:, cls, :, :]
            target_cls = (targets == cls).float()

            intersection = (pred_cls * target_cls).sum()
            union = pred_cls.sum() + target_cls.sum()

            dice = (2.0 * intersection) / (union + 1e-8)
            dice_loss += (1 - dice)

        return dice_loss / (self.num_classes - 1)


class TverskyLoss(nn.Module):
    """Tversky Loss for better handling of small objects"""

    def __init__(self, num_classes=10, alpha=0.7, beta=0.3, ignore_index=0):
        super().__init__()
        self.num_classes = num_classes
        self.alpha = alpha  # weight for false negatives
        self.beta = beta    # weight for false positives
        self.ignore_index = ignore_index

    def forward(self, logits, targets):
        probs = torch.softmax(logits, dim=1)
        tversky_loss = 0

        for cls in range(self.num_classes):
            if cls == self.ignore_index:
                continue

            pred_cls = probs[:, cls, :, :]
            target_cls = (targets == cls).float()

            tp = (pred_cls * target_cls).sum()
            fp = (pred_cls * (1 - target_cls)).sum()
            fn = ((1 - pred_cls) * target_cls).sum()

            tversky = tp / (tp + self.alpha * fn + self.beta * fp + 1e-8)
            tversky_loss += (1 - tversky)

        return tversky_loss / (self.num_classes - 1)


def create_advanced_model(num_classes=10, encoder_name='resnet101', encoder_weights='imagenet'):
    """
    Create advanced DeepLabV3+ model

    Args:
        num_classes: Number of segmentation classes
        encoder_name: Encoder architecture (resnet50, resnet101, efficientnet-b5, etc.)
        encoder_weights: Pretrained weights

    Returns:
        model: Advanced segmentation model
    """
    model = smp.DeepLabV3Plus(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=num_classes,
        encoder_depth=5,
        decoder_channels=256,
    )
    return model


class EarlyStopping:
    """Early stopping to prevent overfitting"""

    def __init__(self, patience=7, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, val_metric):
        score = val_metric

        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0


def train_epoch_advanced(model, dataloader, criterion, optimizer, device, num_classes, scaler=None):
    """Train for one epoch with mixed precision"""
    from train_baseline import SegmentationMetrics

    model.train()
    total_loss = 0
    all_dice = []
    metrics = SegmentationMetrics()

    use_amp = scaler is not None

    pbar = tqdm(dataloader, desc='Training')
    for images, masks in pbar:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()

        if use_amp:
            with torch.cuda.amp.autocast():
                outputs = model(images)
                loss = criterion(outputs, masks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()

        total_loss += loss.item()

        # Calculate metrics
        with torch.no_grad():
            preds = torch.argmax(outputs, dim=1)
            dice_scores = metrics.dice_coefficient(preds, masks, num_classes)
            all_dice.extend(dice_scores)

        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'dice': f'{np.mean(dice_scores):.4f}'})

    avg_loss = total_loss / len(dataloader)
    avg_dice = np.mean(all_dice)

    return avg_loss, avg_dice


def validate_with_tta(model, dataloader, criterion, device, num_classes, use_tta=False):
    """Validate with optional Test Time Augmentation"""
    from train_baseline import SegmentationMetrics

    if use_tta:
        # Create TTA wrapper
        tta_transforms = tta.Compose([
            tta.HorizontalFlip(),
            tta.VerticalFlip(),
            tta.Rotate90(angles=[0, 90, 180, 270]),
        ])
        model = tta.SegmentationTTAWrapper(model, tta_transforms, merge_mode='mean')

    model.eval()
    total_loss = 0
    all_dice = []
    all_iou = []
    all_precision = []
    all_recall = []
    all_pixel_acc = []

    metrics = SegmentationMetrics()

    with torch.no_grad():
        pbar = tqdm(dataloader, desc='Validation')
        for images, masks in pbar:
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)

            # For TTA, outputs might be logits directly
            if not use_tta:
                loss = criterion(outputs, masks)
                total_loss += loss.item()

            preds = torch.argmax(outputs, dim=1)

            # Calculate metrics
            dice_scores = metrics.dice_coefficient(preds, masks, num_classes)
            iou_scores = metrics.iou(preds, masks, num_classes)
            precision, recall = metrics.precision_recall(preds, masks, num_classes)
            pixel_acc = metrics.pixel_accuracy(preds, masks)

            all_dice.extend(dice_scores)
            all_iou.extend(iou_scores)
            all_precision.extend(precision)
            all_recall.extend(recall)
            all_pixel_acc.append(pixel_acc)

            pbar.set_postfix({'dice': f'{np.mean(dice_scores):.4f}'})

    return {
        'loss': total_loss / len(dataloader) if not use_tta else 0,
        'dice': np.mean(all_dice),
        'iou': np.mean(all_iou),
        'precision': np.mean(all_precision),
        'recall': np.mean(all_recall),
        'pixel_accuracy': np.mean(all_pixel_acc)
    }


def train_advanced(train_loader, val_loader, num_classes=10, epochs=50, device='cuda', use_amp=True):
    """
    Train advanced model with all bells and whistles

    Args:
        train_loader: Training dataloader
        val_loader: Validation dataloader
        num_classes: Number of classes
        epochs: Number of training epochs
        device: Device to train on
        use_amp: Use automatic mixed precision

    Returns:
        model: Trained model
        history: Training history
    """
    print("Creating advanced DeepLabV3+ model...")
    model = create_advanced_model(num_classes=num_classes, encoder_name='resnet101')
    model = model.to(device)

    criterion = CombinedLossAdvanced(num_classes=num_classes)
    optimizer = AdamW(model.parameters(), lr=3e-4, weight_decay=1e-5)

    # Cosine annealing with warm restarts
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-6)

    # Mixed precision scaler
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    # Early stopping
    early_stopping = EarlyStopping(patience=15, min_delta=0.001)

    best_dice = 0
    history = {'train_loss': [], 'train_dice': [], 'val_metrics': []}

    print(f"\nStarting advanced training for {epochs} epochs...")
    print(f"Device: {device}")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Mixed Precision: {use_amp}")

    for epoch in range(epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")

        # Train
        train_loss, train_dice = train_epoch_advanced(
            model, train_loader, criterion, optimizer, device, num_classes, scaler
        )
        history['train_loss'].append(train_loss)
        history['train_dice'].append(train_dice)

        # Validate (use TTA every 5 epochs)
        use_tta = (epoch + 1) % 5 == 0
        val_metrics = validate_with_tta(model, val_loader, criterion, device, num_classes, use_tta=use_tta)
        history['val_metrics'].append(val_metrics)

        print(f"Train Loss: {train_loss:.4f}, Train Dice: {train_dice:.4f}")
        print(f"Val Loss: {val_metrics['loss']:.4f}, Val Dice: {val_metrics['dice']:.4f}")
        print(f"Val IoU: {val_metrics['iou']:.4f}, Val Pixel Acc: {val_metrics['pixel_accuracy']:.4f}")
        print(f"Val Precision: {val_metrics['precision']:.4f}, Val Recall: {val_metrics['recall']:.4f}")
        if use_tta:
            print("  ✓ Used TTA for validation")

        # Save best model
        if val_metrics['dice'] > best_dice:
            best_dice = val_metrics['dice']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'dice': best_dice,
            }, '/root/scripts/advanced_best.pth')
            print(f"✓ Saved best model (Dice: {best_dice:.4f})")

        # Early stopping check
        early_stopping(val_metrics['dice'])
        if early_stopping.early_stop:
            print(f"\nEarly stopping triggered at epoch {epoch + 1}")
            break

        scheduler.step()

    # Save final model
    torch.save(model.state_dict(), '/root/scripts/advanced_final.pth')
    with open('/root/scripts/advanced_history.json', 'w') as f:
        history_serializable = {
            'train_loss': [float(x) for x in history['train_loss']],
            'train_dice': [float(x) for x in history['train_dice']],
            'val_metrics': [
                {k: float(v) for k, v in metrics.items()}
                for metrics in history['val_metrics']
            ]
        }
        json.dump(history_serializable, f, indent=2)

    print(f"\n✓ Training complete! Best Dice: {best_dice:.4f}")

    return model, history


if __name__ == '__main__':
    from dataset import get_dataloaders

    # Load data with larger image size
    print("Loading dataset for advanced training...")
    train_loader, val_loader, num_classes = get_dataloaders(
        batch_size=4,  # Smaller batch size for larger images
        img_size=768,  # Larger input size
        num_workers=4,
        use_videos=False
    )

    # Train
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, history = train_advanced(
        train_loader,
        val_loader,
        num_classes=num_classes,
        epochs=50,
        device=device,
        use_amp=True
    )
