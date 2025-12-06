"""
Baseline U-Net Model for Surgical Instrument Segmentation
Simple and fast version using segmentation_models_pytorch
"""
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
from tqdm import tqdm
import json
from pathlib import Path


class SegmentationMetrics:
    """Calculate segmentation metrics"""

    @staticmethod
    def dice_coefficient(pred, target, num_classes, ignore_background=True):
        """
        Calculate Dice coefficient per class

        Args:
            pred: Predictions (B, H, W)
            target: Ground truth (B, H, W)
            num_classes: Number of classes
            ignore_background: Whether to ignore class 0 in metrics

        Returns:
            dice_scores: Dice score per class
        """
        dice_scores = []
        start_class = 1 if ignore_background else 0

        for cls in range(start_class, num_classes):
            pred_cls = (pred == cls).float()
            target_cls = (target == cls).float()

            intersection = (pred_cls * target_cls).sum()
            union = pred_cls.sum() + target_cls.sum()

            if union == 0:
                dice_scores.append(1.0 if intersection == 0 else 0.0)
            else:
                dice = (2.0 * intersection) / (union + 1e-8)
                dice_scores.append(dice.item())

        return dice_scores

    @staticmethod
    def iou(pred, target, num_classes, ignore_background=True):
        """Calculate IoU per class"""
        iou_scores = []
        start_class = 1 if ignore_background else 0

        for cls in range(start_class, num_classes):
            pred_cls = (pred == cls)
            target_cls = (target == cls)

            intersection = (pred_cls & target_cls).sum().float()
            union = (pred_cls | target_cls).sum().float()

            if union == 0:
                iou_scores.append(1.0 if intersection == 0 else 0.0)
            else:
                iou = intersection / (union + 1e-8)
                iou_scores.append(iou.item())

        return iou_scores

    @staticmethod
    def pixel_accuracy(pred, target):
        """Calculate pixel-wise accuracy"""
        correct = (pred == target).sum().float()
        total = torch.numel(pred)
        return (correct / total).item()

    @staticmethod
    def precision_recall(pred, target, num_classes, ignore_background=True):
        """Calculate precision and recall per class"""
        precision_scores = []
        recall_scores = []
        start_class = 1 if ignore_background else 0

        for cls in range(start_class, num_classes):
            pred_cls = (pred == cls)
            target_cls = (target == cls)

            tp = (pred_cls & target_cls).sum().float()
            fp = (pred_cls & ~target_cls).sum().float()
            fn = (~pred_cls & target_cls).sum().float()

            precision = tp / (tp + fp + 1e-8)
            recall = tp / (tp + fn + 1e-8)

            precision_scores.append(precision.item())
            recall_scores.append(recall.item())

        return precision_scores, recall_scores


class DiceLoss(nn.Module):
    """Dice Loss for segmentation"""

    def __init__(self, num_classes=10, ignore_index=0):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index

    def forward(self, logits, targets):
        """
        Args:
            logits: (B, C, H, W)
            targets: (B, H, W)
        """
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


class CombinedLoss(nn.Module):
    """Combined Cross Entropy and Dice Loss"""

    def __init__(self, num_classes=10, ce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()
        self.dice = DiceLoss(num_classes=num_classes)
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

    def forward(self, logits, targets):
        ce_loss = self.ce(logits, targets.long())
        dice_loss = self.dice(logits, targets)
        return self.ce_weight * ce_loss + self.dice_weight * dice_loss


def create_baseline_model(num_classes=10, encoder_name='resnet34', encoder_weights='imagenet'):
    """
    Create baseline U-Net model

    Args:
        num_classes: Number of segmentation classes
        encoder_name: Encoder architecture
        encoder_weights: Pretrained weights

    Returns:
        model: Segmentation model
    """
    model = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=num_classes,
    )
    return model


def train_epoch(model, dataloader, criterion, optimizer, device, num_classes):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    all_dice = []
    metrics = SegmentationMetrics()

    pbar = tqdm(dataloader, desc='Training')
    for images, masks in pbar:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        # Calculate metrics
        preds = torch.argmax(outputs, dim=1)
        dice_scores = metrics.dice_coefficient(preds, masks, num_classes)
        all_dice.extend(dice_scores)

        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'dice': f'{np.mean(dice_scores):.4f}'})

    avg_loss = total_loss / len(dataloader)
    avg_dice = np.mean(all_dice)

    return avg_loss, avg_dice


def validate(model, dataloader, criterion, device, num_classes):
    """Validate the model"""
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

            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'dice': f'{np.mean(dice_scores):.4f}'})

    avg_loss = total_loss / len(dataloader)
    avg_dice = np.mean(all_dice)
    avg_iou = np.mean(all_iou)
    avg_precision = np.mean(all_precision)
    avg_recall = np.mean(all_recall)
    avg_pixel_acc = np.mean(all_pixel_acc)

    return {
        'loss': avg_loss,
        'dice': avg_dice,
        'iou': avg_iou,
        'precision': avg_precision,
        'recall': avg_recall,
        'pixel_accuracy': avg_pixel_acc
    }


def train_baseline(train_loader, val_loader, num_classes=10, epochs=20, device='cuda'):
    """
    Train baseline model

    Args:
        train_loader: Training dataloader
        val_loader: Validation dataloader
        num_classes: Number of classes
        epochs: Number of training epochs
        device: Device to train on

    Returns:
        model: Trained model
        history: Training history
    """
    print("Creating baseline U-Net model...")
    model = create_baseline_model(num_classes=num_classes)
    model = model.to(device)

    criterion = CombinedLoss(num_classes=num_classes)
    optimizer = AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    best_dice = 0
    history = {'train_loss': [], 'train_dice': [], 'val_metrics': []}

    print(f"\nStarting training for {epochs} epochs...")
    print(f"Device: {device}")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters()):,}")

    for epoch in range(epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")

        # Train
        train_loss, train_dice = train_epoch(model, train_loader, criterion, optimizer, device, num_classes)
        history['train_loss'].append(train_loss)
        history['train_dice'].append(train_dice)

        # Validate
        val_metrics = validate(model, val_loader, criterion, device, num_classes)
        history['val_metrics'].append(val_metrics)

        print(f"Train Loss: {train_loss:.4f}, Train Dice: {train_dice:.4f}")
        print(f"Val Loss: {val_metrics['loss']:.4f}, Val Dice: {val_metrics['dice']:.4f}")
        print(f"Val IoU: {val_metrics['iou']:.4f}, Val Pixel Acc: {val_metrics['pixel_accuracy']:.4f}")
        print(f"Val Precision: {val_metrics['precision']:.4f}, Val Recall: {val_metrics['recall']:.4f}")

        # Save best model
        if val_metrics['dice'] > best_dice:
            best_dice = val_metrics['dice']
            torch.save(model.state_dict(), '/root/scripts/baseline_best.pth')
            print(f"✓ Saved best model (Dice: {best_dice:.4f})")

        scheduler.step()

    # Save final model and history
    torch.save(model.state_dict(), '/root/scripts/baseline_final.pth')
    with open('/root/scripts/baseline_history.json', 'w') as f:
        # Convert numpy types to native Python types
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

    # Load data
    print("Loading dataset...")
    train_loader, val_loader, num_classes = get_dataloaders(
        batch_size=8,
        img_size=512,
        num_workers=4,
        use_videos=False
    )

    # Train
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, history = train_baseline(
        train_loader,
        val_loader,
        num_classes=num_classes,
        epochs=20,
        device=device
    )
