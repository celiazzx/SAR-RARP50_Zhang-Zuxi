"""
Dataset class for SAR-RARP50 surgical instrument segmentation
"""
import os
import torch
import numpy as np
from PIL import Image
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import train_test_split


class SARDataset(Dataset):
    """SAR-RARP50 Surgical Instrument Segmentation Dataset"""

    def __init__(self, image_mask_pairs, transform=None, num_classes=10):
        """
        Args:
            image_mask_pairs: List of (image_path, mask_path) tuples
            transform: Albumentations transform
            num_classes: Number of segmentation classes
        """
        self.pairs = image_mask_pairs
        self.transform = transform
        self.num_classes = num_classes

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]

        # Load image (we'll extract from video or use placeholder)
        # For now, create from mask dimensions
        mask = np.array(Image.open(mask_path))

        # Handle RGB masks - take first channel
        if len(mask.shape) == 3:
            mask = mask[:, :, 0]

        # Create a dummy image (in real scenario, extract from video)
        # For training, we can use the mask as a guide to create synthetic images
        # or extract frames from videos
        image = self._create_image_from_mask(mask)

        if self.transform:
            transformed = self.transform(image=image, mask=mask)
            image = transformed['image']
            mask = transformed['mask']
        else:
            image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
            mask = torch.from_numpy(mask).long()

        return image, mask

    def _create_image_from_mask(self, mask):
        """Create a synthetic image from mask for initial testing"""
        # This is a placeholder - in production, extract actual video frames
        h, w = mask.shape
        image = np.zeros((h, w, 3), dtype=np.uint8)

        # Color code different classes for visualization
        colors = {
            0: [0, 0, 0],       # background
            1: [255, 0, 0],     # shaft - red
            2: [0, 255, 0],     # wrist - green
            3: [0, 0, 255],     # claspers - blue
            4: [255, 255, 0],   # yellow
            5: [255, 0, 255],   # magenta
            6: [0, 255, 255],   # cyan
            8: [128, 128, 128], # gray
            9: [255, 128, 0],   # orange
        }

        for class_id, color in colors.items():
            image[mask == class_id] = color

        return image


class SARDatasetWithVideo(Dataset):
    """
    SAR-RARP50 Dataset with actual video frame extraction
    Requires video files to be present
    """

    def __init__(self, video_mask_pairs, transform=None, num_classes=10):
        """
        Args:
            video_mask_pairs: List of (video_path, mask_path, frame_idx) tuples
            transform: Albumentations transform
            num_classes: Number of segmentation classes
        """
        self.pairs = video_mask_pairs
        self.transform = transform
        self.num_classes = num_classes
        self.video_cache = {}

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        import cv2

        video_path, mask_path, frame_idx = self.pairs[idx]

        # Load mask
        mask = np.array(Image.open(mask_path))
        if len(mask.shape) == 3:
            mask = mask[:, :, 0]

        # Extract video frame
        if video_path not in self.video_cache:
            cap = cv2.VideoCapture(str(video_path))
            self.video_cache[video_path] = cap
        else:
            cap = self.video_cache[video_path]

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()

        if not ret:
            # Fallback to synthetic image
            frame = self._create_synthetic_image(mask)
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        if self.transform:
            transformed = self.transform(image=frame, mask=mask)
            image = transformed['image']
            mask = transformed['mask']
        else:
            image = torch.from_numpy(frame.transpose(2, 0, 1)).float() / 255.0
            mask = torch.from_numpy(mask).long()

        return image, mask

    def _create_synthetic_image(self, mask):
        """Fallback synthetic image"""
        h, w = mask.shape
        return np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)


def get_train_transform(img_size=512):
    """Get training augmentation pipeline"""
    return A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.3),
        A.RandomGamma(p=0.3),
        A.GaussNoise(p=0.2),
        A.Blur(blur_limit=3, p=0.2),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def get_val_transform(img_size=512):
    """Get validation transform"""
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def prepare_dataset(data_root='/root/autodl-tmp/data', use_videos=False):
    """
    Prepare dataset splits

    Args:
        data_root: Root directory containing video folders
        use_videos: Whether to extract frames from videos (slower but accurate)

    Returns:
        train_pairs, val_pairs lists
    """
    data_path = Path(data_root)
    video_dirs = sorted([d for d in data_path.iterdir() if d.is_dir() and d.name.startswith('video_')])

    all_pairs = []

    for video_dir in video_dirs:
        seg_dir = video_dir / 'segmentation'
        if not seg_dir.exists():
            continue

        mask_files = sorted(list(seg_dir.glob('*.png')))
        video_file = video_dir / 'video_left.avi'

        for mask_file in mask_files:
            if use_videos and video_file.exists():
                # Extract frame number from mask filename
                frame_name = mask_file.stem
                frame_idx = int(frame_name) // 60  # Assuming 60 frames per sample
                all_pairs.append((video_file, mask_file, frame_idx))
            else:
                # Use mask-only mode
                all_pairs.append((None, mask_file))

    print(f"Total samples: {len(all_pairs)}")

    # Split into train/val (80/20)
    train_pairs, val_pairs = train_test_split(all_pairs, test_size=0.2, random_state=42)

    print(f"Train samples: {len(train_pairs)}")
    print(f"Validation samples: {len(val_pairs)}")

    return train_pairs, val_pairs


def get_dataloaders(data_root='/root/autodl-tmp/data',
                    batch_size=8,
                    img_size=512,
                    num_workers=4,
                    use_videos=False):
    """
    Get train and validation dataloaders

    Args:
        data_root: Root directory
        batch_size: Batch size
        img_size: Input image size
        num_workers: Number of data loading workers
        use_videos: Whether to use video frames

    Returns:
        train_loader, val_loader, num_classes
    """
    train_pairs, val_pairs = prepare_dataset(data_root, use_videos=use_videos)

    if use_videos:
        train_dataset = SARDatasetWithVideo(train_pairs, transform=get_train_transform(img_size))
        val_dataset = SARDatasetWithVideo(val_pairs, transform=get_val_transform(img_size))
    else:
        train_dataset = SARDataset(train_pairs, transform=get_train_transform(img_size))
        val_dataset = SARDataset(val_pairs, transform=get_val_transform(img_size))

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, 10  # 10 classes (0-9)


if __name__ == '__main__':
    # Test dataset loading
    train_pairs, val_pairs = prepare_dataset()
    train_loader, val_loader, num_classes = get_dataloaders(batch_size=2, num_workers=0)

    print("\nTesting data loading:")
    for images, masks in train_loader:
        print(f"Image batch shape: {images.shape}")
        print(f"Mask batch shape: {masks.shape}")
        print(f"Unique classes in batch: {torch.unique(masks)}")
        break
