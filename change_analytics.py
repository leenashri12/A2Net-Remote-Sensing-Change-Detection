import os
import sys
sys.path.insert(0, '.')

import argparse
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt

from models.model import BaseNet

def analyze_and_predict(img1_path, img2_path, dataset='LEVIR', output_dir='analysis_output', resolution=0.5):
    """
    Given any two satellite images (Before & After), performs change detection
    and automatically calculates real-world metrics:
    - Total Changed Surface Area in square meters (m^2)
    - Percentage of Landscape Changed
    - Individual Number of New Building Footprints
    - Per-building property table (Area, Perimeter, Centroid)
    """
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Select model weights based on dataset
    if dataset.upper() == 'BCDD':
        model_path = 'results_BCDD_iter_40000_lr_0.0005/best_model.pth'
        resolution = 0.075 # BCDD has 0.075 m/pixel
    elif dataset.upper() == 'SYSU':
        model_path = 'results_SYSU_iter_40000_lr_0.0005/best_model.pth'
        resolution = 0.5   # SYSU has 0.5 m/pixel
    else:
        model_path = 'results_LEVIR_iter_40000_lr_0.0005/best_model.pth'
        resolution = 0.5   # LEVIR has 0.5 m/pixel

    # Fallback if provided paths don't exist
    if not os.path.exists(img1_path) or not os.path.exists(img2_path):
        sample_a = 'samples/test/A/test_2_0000_0000.png'
        sample_b = 'samples/test/B/test_2_0000_0000.png'
        if os.path.exists(sample_a) and os.path.exists(sample_b):
            print(f"Provided path not found ({img1_path}), defaulting to sample pair:\n  {sample_a}\n  {sample_b}")
            img1_path, img2_path = sample_a, sample_b
        else:
            print(f"Error: Input images not found at {img1_path} or {img2_path}")
            return

    img1_raw = cv2.imread(img1_path)
    img2_raw = cv2.imread(img2_path)
    h, w = img1_raw.shape[:2]

    # Preprocessing
    img1_resized = cv2.resize(img1_raw, (256, 256))
    img2_resized = cv2.resize(img2_raw, (256, 256))

    mean = [0.406, 0.456, 0.485, 0.406, 0.456, 0.485]
    std = [0.225, 0.224, 0.229, 0.225, 0.224, 0.229]
    concat = np.concatenate([img1_resized, img2_resized], axis=2).astype(np.float32) / 255.0
    for i in range(6):
        concat[:, :, i] = (concat[:, :, i] - mean[i]) / std[i]
    concat = concat[:, :, ::-1].copy()
    tensor_in = torch.from_numpy(concat.transpose((2, 0, 1))).unsqueeze(0).float().to(device)

    # Load Model
    model = BaseNet(3, 1)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    state = checkpoint['state_dict'] if isinstance(checkpoint, dict) and 'state_dict' in checkpoint else checkpoint
    model.load_state_dict(state)
    model.to(device).eval()

    # Inference
    with torch.no_grad():
        mask_p2, _, _, _ = model(tensor_in[:, 0:3], tensor_in[:, 3:6])
        pred_bin = (mask_p2[0, 0] > 0.5).cpu().numpy().astype(np.uint8)

    mask_orig = cv2.resize(pred_bin * 255, (w, h), interpolation=cv2.INTER_NEAREST)

    # -------------------------------------------------------------
    # EXTRA FEATURE 1: QUANTITATIVE SURFACE METRICS & BUILDING COUNT
    # -------------------------------------------------------------
    pixel_area_m2 = resolution * resolution
    changed_pixels = np.count_nonzero(mask_orig)
    total_pixels = h * w
    total_changed_m2 = changed_pixels * pixel_area_m2
    percent_growth = (changed_pixels / total_pixels) * 100.0

    # Connected Components analysis for individual buildings
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats((mask_orig > 128).astype(np.uint8))
    # Filter out tiny noise specks (< 15 pixels)
    min_size = 15
    building_list = []
    for label_id in range(1, num_labels):
        area_pixels = stats[label_id, cv2.CC_STAT_AREA]
        if area_pixels >= min_size:
            b_area_m2 = area_pixels * pixel_area_m2
            cx, cy = centroids[label_id]
            building_list.append({
                'id': len(building_list) + 1,
                'centroid': (round(cx, 1), round(cy, 1)),
                'area_pixels': int(area_pixels),
                'area_m2': round(b_area_m2, 2)
            })

    building_count = len(building_list)

    # Print Report to Console
    print("\n" + "=" * 65)
    print("      AUTOMATED REMOTE SENSING CHANGE ANALYTICS REPORT")
    print("=" * 65)
    print(f"  Target Dataset Model    :  {dataset.upper()}")
    print(f"  Spatial Resolution      :  {resolution} m/pixel")
    print(f"  Total Image Dimensions  :  {w} x {h} pixels")
    print(f"  Total Changed Area      :  {total_changed_m2:,.2f} m²  ({total_changed_m2 / 10000:.4f} hectares)")
    print(f"  Percentage Urban Growth :  {percent_growth:.2f}% of total scene")
    print(f"  New Building Structures :  {building_count} individual building footprints")
    print("=" * 65)

    if building_list:
        print("\n  Top Detected Building Footprints:")
        print(f"  {'ID':<5} {'Centroid (X, Y)':<22} {'Area (m²)':<12} {'Area (pixels)'}")
        print("  " + "-" * 55)
        for b in building_list[:8]:
            print(f"  #{b['id']:<4} {str(b['centroid']):<22} {b['area_m2']:<12.2f} {b['area_pixels']}")
        if len(building_list) > 8:
            print(f"  ... and {len(building_list) - 8} more building structures.")
    print("=" * 65)

    # -------------------------------------------------------------
    # EXTRA FEATURE 2: GEOSPATIAL VECTOR BOUNDARY OVERLAY
    # -------------------------------------------------------------
    overlay = img2_raw.copy()
    contours, _ = cv2.findContours((mask_orig > 128).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Fill with semi-transparent red
    colored_mask = np.zeros_like(img2_raw)
    colored_mask[mask_orig > 128] = [0, 0, 255] # Red BGR
    cv2.addWeighted(colored_mask, 0.45, overlay, 0.55, 0, overlay)

    # Draw sharp building perimeter boundaries in bright yellow
    cv2.drawContours(overlay, contours, -1, (0, 255, 255), 2)

    # Annotate top buildings with ID numbers
    for b in building_list[:10]:
        cx, cy = int(b['centroid'][0]), int(b['centroid'][1])
        cv2.circle(overlay, (cx, cy), 3, (255, 255, 255), -1)
        cv2.putText(overlay, f"#{b['id']}", (cx + 5, cy - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)

    # Save Outputs
    cv2.imwrite(os.path.join(output_dir, 'change_mask_binary.png'), mask_orig)
    cv2.imwrite(os.path.join(output_dir, 'annotated_vector_overlay.png'), overlay)

    # Comprehensive Figure Plot
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    axes[0].imshow(cv2.cvtColor(img1_raw, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Input Image 1 (Before)")
    axes[0].axis('off')

    axes[1].imshow(cv2.cvtColor(img2_raw, cv2.COLOR_BGR2RGB))
    axes[1].set_title("Input Image 2 (After)")
    axes[1].axis('off')

    axes[2].imshow(mask_orig, cmap='gray')
    axes[2].set_title(f"Change Mask ({total_changed_m2:,.0f} m² changed)")
    axes[2].axis('off')

    axes[3].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    axes[3].set_title(f"Vectorized Contours ({building_count} Buildings)")
    axes[3].axis('off')

    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'full_analytics_dashboard.png')
    plt.savefig(plot_path, bbox_inches='tight', dpi=150)
    plt.close()

    print(f"\nAll generated analytics outputs saved in: {os.path.abspath(output_dir)}")
    print(f"  - Clean Mask      : {os.path.join(output_dir, 'change_mask_binary.png')}")
    print(f"  - Vector Overlay  : {os.path.join(output_dir, 'annotated_vector_overlay.png')}")
    print(f"  - 4-Panel Report  : {plot_path}\n")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="A2Net Remote Sensing Change Analytics & Vectorization Engine")
    parser.add_argument('--image1', type=str, default='samples/test/A/test_2_0000_0000.png', help="Path to 1st image (Before)")
    parser.add_argument('--image2', type=str, default='samples/test/B/test_2_0000_0000.png', help="Path to 2nd image (After)")
    parser.add_argument('--dataset', type=str, default='LEVIR', choices=['LEVIR', 'BCDD', 'SYSU'])
    parser.add_argument('--output_dir', type=str, default='analysis_output')
    args = parser.parse_args()

    analyze_and_predict(args.image1, args.image2, dataset=args.dataset, output_dir=args.output_dir)
