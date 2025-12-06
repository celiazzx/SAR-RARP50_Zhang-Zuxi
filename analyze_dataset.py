"""
SAR-RARP50 Dataset Analysis Script
Analyzes the surgical instrument segmentation dataset
"""
import os
import numpy as np
from PIL import Image
from pathlib import Path
from collections import Counter
import json

def analyze_dataset(data_root='/root/autodl-tmp/data'):
    """Analyze the SAR-RARP50 dataset structure and class distribution"""

    data_path = Path(data_root)
    video_dirs = sorted([d for d in data_path.iterdir() if d.is_dir() and d.name.startswith('video_')])

    print(f"Dataset Analysis")
    print("=" * 60)
    print(f"Total videos: {len(video_dirs)}")

    # Analyze first few videos
    total_frames = 0
    class_counts = Counter()
    sample_sizes = []

    for i, video_dir in enumerate(video_dirs[:5]):  # Analyze first 5 videos
        seg_dir = video_dir / 'segmentation'
        if not seg_dir.exists():
            continue

        mask_files = sorted(list(seg_dir.glob('*.png')))
        total_frames += len(mask_files)

        print(f"\nVideo {video_dir.name}:")
        print(f"  Frames with masks: {len(mask_files)}")

        # Sample a few masks to understand class distribution
        for mask_file in mask_files[::100]:  # Sample every 100th frame
            mask = np.array(Image.open(mask_file))
            sample_sizes.append(mask.shape)
            unique_classes = np.unique(mask)
            for cls in unique_classes:
                class_counts[cls] += np.sum(mask == cls)

    print(f"\nTotal analyzed frames (first 5 videos): {total_frames}")
    print(f"\nImage size: {sample_sizes[0] if sample_sizes else 'Unknown'}")
    print(f"\nClass distribution in sampled frames:")
    print(f"Classes found: {sorted(class_counts.keys())}")

    # According to SAR-RARP50 dataset documentation
    class_names = {
        0: 'background',
        1: 'shaft',
        2: 'wrist',
        3: 'claspers',
        # Additional classes for different instruments
        8: 'unknown/other instrument'
    }

    print(f"\nClass mapping (based on dataset):")
    for cls_id in sorted(class_counts.keys()):
        pixel_count = class_counts[cls_id]
        percentage = (pixel_count / sum(class_counts.values())) * 100
        class_name = class_names.get(cls_id, f'class_{cls_id}')
        print(f"  Class {cls_id} ({class_name}): {percentage:.2f}%")

    # Count total masks across all videos
    total_masks = 0
    for video_dir in video_dirs:
        seg_dir = video_dir / 'segmentation'
        if seg_dir.exists():
            total_masks += len(list(seg_dir.glob('*.png')))

    print(f"\nTotal masks across all {len(video_dirs)} videos: {total_masks}")

    # Dataset info
    dataset_info = {
        'num_videos': len(video_dirs),
        'total_masks': total_masks,
        'image_size': sample_sizes[0] if sample_sizes else None,
        'classes': sorted([int(c) for c in class_counts.keys()]),
        'class_names': class_names
    }

    # Save dataset info
    with open('/root/scripts/dataset_info.json', 'w') as f:
        json.dump(dataset_info, f, indent=2)

    print(f"\nDataset info saved to: /root/scripts/dataset_info.json")

    return dataset_info

if __name__ == '__main__':
    info = analyze_dataset()
