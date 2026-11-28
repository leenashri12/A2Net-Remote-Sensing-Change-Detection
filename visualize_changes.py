import os
import sys
sys.path.insert(0, '.')

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt

from models.model import BaseNet
import Transforms as myTransforms
import dataset as myDataLoader

def run_visualization(model_path='results_LEVIR_iter_40000_lr_0.0005/best_model.pth',
                      data_root='d:/projects/btp2/Levir_256_patches',
                      output_dir='visual_results',
                      num_samples=15):
    """
    Runs A2Net model on test samples that contain ACTIVE building changes.
    Generates high-contrast pixel maps (White = Changed region).
    """
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load model
    model = BaseNet(3, 1)
    if os.path.exists(model_path):
        print(f"Loading pre-trained checkpoint from: {model_path}")
        try:
            checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(model_path, map_location=device)

        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            model.load_state_dict(checkpoint)
    else:
        print(f"Error: Checkpoint file {model_path} not found.")
        return

    model = model.to(device)
    model.eval()

    # Data preprocessing
    mean = [0.406, 0.456, 0.485, 0.406, 0.456, 0.485]
    std = [0.225, 0.224, 0.229, 0.225, 0.224, 0.229]
    transform = myTransforms.Compose([
        myTransforms.Normalize(mean=mean, std=std),
        myTransforms.Scale(256, 256),
        myTransforms.ToTensor()
    ])

    test_dataset = myDataLoader.Dataset("test", file_root=data_root, transform=transform)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1, shuffle=False)

    print(f"Searching for test samples with clear building changes...")

    saved_count = 0
    with torch.no_grad():
        for i, (img, target) in enumerate(test_loader):
            if saved_count >= num_samples:
                break

            # Filter: only select samples that have significant changes (GT mask has > 1000 change pixels)
            gt_pixels = target.sum().item()
            if gt_pixels < 1000:
                continue

            img_name = test_dataset.file_list[i]
            pre_img = img[:, 0:3].to(device)
            post_img = img[:, 3:6].to(device)
            target = target.to(device)

            # Model prediction
            mask_p2, mask_p3, mask_p4, mask_p5 = model(pre_img, post_img)
            pred_prob = mask_p2
            pred_binary = (pred_prob > 0.5).float()

            # Read raw un-normalized images for visual display
            raw_a_path = os.path.join(data_root, 'test', 'A', img_name)
            raw_b_path = os.path.join(data_root, 'test', 'B', img_name)
            raw_gt_path = os.path.join(data_root, 'test', 'label', img_name)

            img_a = cv2.imread(raw_a_path)
            img_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2RGB) if img_a is not None else np.zeros((256,256,3), dtype=np.uint8)
            
            img_b = cv2.imread(raw_b_path)
            img_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2RGB) if img_b is not None else np.zeros((256,256,3), dtype=np.uint8)

            gt_mask = cv2.imread(raw_gt_path, cv2.IMREAD_GRAYSCALE) if os.path.exists(raw_gt_path) else np.zeros((256,256), dtype=np.uint8)

            pred_np = (pred_binary[0, 0].cpu().numpy() * 255).astype(np.uint8)

            # Compute confusion matrix map
            # White: True Positive (TP), Black: True Negative (TN), Red: False Positive (FP), Cyan: False Negative (FN)
            pr = (pred_binary[0, 0].cpu().numpy() > 0.5).astype(np.uint8)
            gt = (target[0, 0].cpu().numpy() > 0.5).astype(np.uint8)

            color_map = np.zeros((256, 256, 3), dtype=np.uint8)
            color_map[np.logical_and(pr == 1, gt == 1)] = [255, 255, 255] # White (TP)
            color_map[np.logical_and(pr == 1, gt == 0)] = [255, 0, 0]     # Red (FP)
            color_map[np.logical_and(pr == 0, gt == 0)] = [0, 0, 0]       # Black (TN)
            color_map[np.logical_and(pr == 0, gt == 1)] = [0, 255, 255]   # Cyan (FN)

            # Save standalone predicted binary change map (White = Change, Black = Background)
            save_mask_path = os.path.join(output_dir, f"change_map_white_{img_name}")
            cv2.imwrite(save_mask_path, pred_np)

            # Generate combined comparison plot
            fig, axes = plt.subplots(1, 4, figsize=(16, 4))
            axes[0].imshow(img_a)
            axes[0].set_title("Pre-Change (t1)")
            axes[0].axis('off')

            axes[1].imshow(img_b)
            axes[1].set_title("Post-Change (t2)")
            axes[1].axis('off')

            axes[2].imshow(gt_mask, cmap='gray')
            axes[2].set_title("Ground Truth Mask")
            axes[2].axis('off')

            axes[3].imshow(color_map)
            axes[3].set_title("Predicted (White=Match, Red=FP, Cyan=FN)")
            axes[3].axis('off')

            plt.tight_layout()
            vis_save_path = os.path.join(output_dir, f"vis_comparison_{img_name}")
            plt.savefig(vis_save_path, bbox_inches='tight', dpi=150)
            plt.close()

            saved_count += 1
            print(f"[{saved_count}/{num_samples}] Saved active change map for {img_name} -> {vis_save_path}")

    print(f"\nSuccessfully generated {saved_count} active change comparisons in: {os.path.abspath(output_dir)}")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="A2Net Active Change Visualizer")
    parser.add_argument('--dataset', type=str, default='LEVIR', choices=['LEVIR', 'BCDD', 'SYSU'], help="Dataset name")
    parser.add_argument('--model_path', type=str, default=None, help="Path to checkpoint")
    parser.add_argument('--data_root', type=str, default=None, help="Root folder of cropped dataset")
    parser.add_argument('--output_dir', type=str, default=None, help="Output directory")
    parser.add_argument('--num_samples', type=int, default=5, help="Number of active change comparisons to generate")

    args = parser.parse_args()

    if args.dataset == 'BCDD':
        model_path = args.model_path or 'results_BCDD_iter_40000_lr_0.0005/best_model.pth'
        data_root = args.data_root or 'd:/projects/btp2/BCDD'
        output_dir = args.output_dir or 'bcdd'
    elif args.dataset == 'SYSU':
        model_path = args.model_path or 'results_SYSU_iter_40000_lr_0.0005/best_model.pth'
        data_root = args.data_root or 'd:/projects/btp2/SYSU-CD'
        output_dir = args.output_dir or 'sysu'
    else:
        model_path = args.model_path or 'results_LEVIR_iter_40000_lr_0.0005/best_model.pth'
        data_root = args.data_root or 'd:/projects/btp2/Levir_256_patches'
        output_dir = args.output_dir or 'levir'

    run_visualization(model_path=model_path, data_root=data_root, output_dir=output_dir, num_samples=args.num_samples)
