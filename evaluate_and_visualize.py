"""
Evaluation and Mask Visualization Script
Generates sample predictions and visualizations
"""
import torch
import torch.nn.functional as F
import numpy as np
import cv2
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from dataset import get_dataloaders
from train_baseline import create_baseline_model
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Class color mapping
CLASS_COLORS = {
    0: (0, 0, 0),         # Background - Black
    1: (255, 0, 0),       # Shaft - Red
    2: (0, 255, 0),       # Wrist - Green
    3: (0, 0, 255),       # Claspers - Blue
    4: (255, 255, 0),     # Other - Yellow
    5: (255, 0, 255),     # Other - Magenta
    6: (0, 255, 255),     # Other - Cyan
    7: (128, 128, 128),   # Other - Gray
    8: (255, 128, 0),     # Suture/needle - Orange
    9: (128, 0, 255),     # Clips - Purple
}

CLASS_NAMES = {
    0: 'Background',
    1: 'Shaft',
    2: 'Wrist',
    3: 'Claspers',
    4: 'Instrument Part 4',
    5: 'Instrument Part 5',
    6: 'Instrument Part 6',
    7: 'Instrument Part 7',
    8: 'Suture/Needle',
    9: 'Surgical Clip',
}

def load_model(checkpoint_path, num_classes=10, device='cuda'):
    """Load trained model from checkpoint"""
    model = create_baseline_model(num_classes=num_classes)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    return model

def colorize_mask(mask, class_colors=CLASS_COLORS):
    """Convert class mask to RGB visualization"""
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for cls_id, color in class_colors.items():
        rgb[mask == cls_id] = color
    return rgb

def predict_sample(model, image, device='cuda'):
    """Generate prediction for a single image"""
    with torch.no_grad():
        image = image.unsqueeze(0).to(device)
        output = model(image)
        pred = torch.argmax(output, dim=1).squeeze(0).cpu().numpy()
    return pred

def visualize_predictions(num_samples=5, save_dir='/root/scripts/visualizations'):
    """Generate and save prediction visualizations"""
    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True)

    print("Loading model...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_model('/root/scripts/ultra_optimized_best.pth', device=device)

    print("Loading validation dataset...")
    _, val_loader, num_classes = get_dataloaders(
        batch_size=1,
        img_size=512,
        num_workers=4,
        use_videos=False
    )

    print(f"Generating {num_samples} sample predictions...")

    samples_saved = 0
    for i, (image, mask) in enumerate(val_loader):
        if samples_saved >= num_samples:
            break

        # Generate prediction
        pred = predict_sample(model, image[0], device)

        # Convert to numpy for visualization
        image_np = image[0].cpu().numpy().transpose(1, 2, 0)
        image_np = (image_np * np.array([0.229, 0.224, 0.225]) +
                   np.array([0.485, 0.456, 0.406]))  # Denormalize
        image_np = np.clip(image_np, 0, 1)

        mask_np = mask[0].cpu().numpy()

        # Colorize masks
        mask_rgb = colorize_mask(mask_np)
        pred_rgb = colorize_mask(pred)

        # Create visualization
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))

        axes[0].imshow(image_np)
        axes[0].set_title('Input Image (Synthetic)', fontsize=14)
        axes[0].axis('off')

        axes[1].imshow(mask_rgb)
        axes[1].set_title('Ground Truth Mask', fontsize=14)
        axes[1].axis('off')

        axes[2].imshow(pred_rgb)
        axes[2].set_title('Predicted Mask', fontsize=14)
        axes[2].axis('off')

        # Overlay: prediction on image
        overlay = (image_np * 0.6 + pred_rgb.astype(float) / 255 * 0.4)
        axes[3].imshow(overlay)
        axes[3].set_title('Prediction Overlay', fontsize=14)
        axes[3].axis('off')

        # Add legend
        legend_elements = [
            mpatches.Patch(facecolor=np.array(CLASS_COLORS[1])/255, label='Shaft'),
            mpatches.Patch(facecolor=np.array(CLASS_COLORS[2])/255, label='Wrist'),
            mpatches.Patch(facecolor=np.array(CLASS_COLORS[3])/255, label='Claspers'),
            mpatches.Patch(facecolor=np.array(CLASS_COLORS[8])/255, label='Suture/Needle'),
            mpatches.Patch(facecolor=np.array(CLASS_COLORS[9])/255, label='Surgical Clip'),
        ]
        fig.legend(handles=legend_elements, loc='lower center', ncol=5,
                  bbox_to_anchor=(0.5, -0.05), fontsize=12)

        plt.tight_layout()

        # Save figure
        save_path = save_dir / f'prediction_sample_{samples_saved+1}.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"Saved: {save_path}")
        samples_saved += 1

    print(f"\nGenerated {samples_saved} visualizations in {save_dir}")
    return save_dir

def calculate_detailed_metrics(checkpoint_path='/root/scripts/ultra_optimized_best.pth'):
    """Calculate per-class metrics on validation set"""
    print("Loading model and dataset...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_model(checkpoint_path, device=device)

    _, val_loader, num_classes = get_dataloaders(
        batch_size=16,
        img_size=512,
        num_workers=4,
        use_videos=False
    )

    print("Calculating detailed metrics...")

    # Per-class metrics accumulators
    class_tp = np.zeros(num_classes)
    class_fp = np.zeros(num_classes)
    class_fn = np.zeros(num_classes)
    class_tn = np.zeros(num_classes)

    total_pixels = 0
    correct_pixels = 0

    with torch.no_grad():
        for images, masks in val_loader:
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)

            # Calculate per-class metrics
            for cls in range(num_classes):
                pred_cls = (preds == cls).cpu().numpy().flatten()
                mask_cls = (masks == cls).cpu().numpy().flatten()

                class_tp[cls] += np.sum(pred_cls & mask_cls)
                class_fp[cls] += np.sum(pred_cls & ~mask_cls)
                class_fn[cls] += np.sum(~pred_cls & mask_cls)
                class_tn[cls] += np.sum(~pred_cls & ~mask_cls)

            # Overall pixel accuracy
            correct_pixels += (preds == masks).sum().item()
            total_pixels += masks.numel()

    # Calculate metrics
    results = {}
    for cls in range(num_classes):
        tp, fp, fn, tn = class_tp[cls], class_fp[cls], class_fn[cls], class_tn[cls]

        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        dice = 2 * tp / (2 * tp + fp + fn + 1e-8)
        iou = tp / (tp + fp + fn + 1e-8)

        results[cls] = {
            'name': CLASS_NAMES[cls],
            'dice': dice,
            'iou': iou,
            'precision': precision,
            'recall': recall,
            'support': int(tp + fn)  # Ground truth pixels
        }

    overall_pixel_acc = correct_pixels / total_pixels

    print("\n" + "="*80)
    print("PER-CLASS METRICS")
    print("="*80)
    print(f"{'Class':<20} {'Dice':>8} {'IoU':>8} {'Precision':>10} {'Recall':>8} {'Support':>10}")
    print("-"*80)

    for cls in range(num_classes):
        r = results[cls]
        print(f"{r['name']:<20} {r['dice']:>8.4f} {r['iou']:>8.4f} "
              f"{r['precision']:>10.4f} {r['recall']:>8.4f} {r['support']:>10}")

    print("-"*80)
    print(f"{'Overall Pixel Accuracy':<20} {overall_pixel_acc:>8.4f}")
    print("="*80)

    return results, overall_pixel_acc

if __name__ == '__main__':
    print("SAR-RARP50 Surgical Instrument Segmentation")
    print("Evaluation and Visualization Script")
    print("="*80)

    # Generate visualizations
    vis_dir = visualize_predictions(num_samples=5)

    # Calculate detailed metrics
    results, pixel_acc = calculate_detailed_metrics()

    print("\n✅ Evaluation complete!")
    print(f"Visualizations saved to: {vis_dir}")
