import os
import glob
import cv2
import argparse
from tqdm import tqdm

def crop_split(src_dir, dst_dir, split_name, patch_size=256):
    """
    Crops images in A, B, label from src_dir/split_name into patch_size x patch_size non-overlapping patches,
    and writes patch names to dst_dir/split_name/list/split_name.txt
    """
    # Handle possible case sensitivity for split folder names
    split_src = None
    for s in [split_name, split_name.lower(), split_name.capitalize(), split_name.upper()]:
        candidate = os.path.join(src_dir, s)
        if os.path.exists(candidate):
            split_src = candidate
            break

    if not split_src:
        print(f"Warning: Split directory for '{split_name}' not found in {src_dir}. Skipping.")
        return

    # Output directories (using standard names matching dataset.py: train, val, test)
    out_split_name = split_name.lower()
    dst_split_dir = os.path.join(dst_dir, out_split_name)
    dst_a = os.path.join(dst_split_dir, 'A')
    dst_b = os.path.join(dst_split_dir, 'B')
    dst_label = os.path.join(dst_split_dir, 'label')
    dst_list = os.path.join(dst_split_dir, 'list')

    os.makedirs(dst_a, exist_ok=True)
    os.makedirs(dst_b, exist_ok=True)
    os.makedirs(dst_label, exist_ok=True)
    os.makedirs(dst_list, exist_ok=True)

    src_a = os.path.join(split_src, 'A')
    src_b = os.path.join(split_src, 'B')
    src_label = os.path.join(split_src, 'label')

    img_files = sorted(glob.glob(os.path.join(src_a, '*.*')))
    img_files = [f for f in img_files if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.bmp'))]

    if not img_files:
        print(f"No image files found in {src_a}")
        return

    patch_names = []
    print(f"Processing split '{split_name}' ({len(img_files)} images)...")

    for img_path in tqdm(img_files):
        fname = os.path.basename(img_path)
        name, ext = os.path.splitext(fname)

        path_a = img_path
        path_b = os.path.join(src_b, fname)
        path_label = os.path.join(src_label, fname)

        if not os.path.exists(path_b):
            print(f"Warning: {path_b} does not exist. Skipping {fname}.")
            continue

        img_a = cv2.imread(path_a)
        img_b = cv2.imread(path_b)
        img_lbl = cv2.imread(path_label, cv2.IMREAD_GRAYSCALE) if os.path.exists(path_label) else None

        if img_a is None or img_b is None:
            print(f"Warning: Failed to read {fname}. Skipping.")
            continue

        h, w = img_a.shape[:2]

        patch_idx = 0
        for y in range(0, h, patch_size):
            for x in range(0, w, patch_size):
                if y + patch_size > h or x + patch_size > w:
                    continue  # Skip incomplete patches at border

                crop_a = img_a[y:y+patch_size, x:x+patch_size]
                crop_b = img_b[y:y+patch_size, x:x+patch_size]
                
                patch_name = f"{name}_{patch_idx}{ext}"

                cv2.imwrite(os.path.join(dst_a, patch_name), crop_a)
                cv2.imwrite(os.path.join(dst_b, patch_name), crop_b)

                if img_lbl is not None:
                    crop_lbl = img_lbl[y:y+patch_size, x:x+patch_size]
                    cv2.imwrite(os.path.join(dst_label, patch_name), crop_lbl)

                patch_names.append(patch_name)
                patch_idx += 1

    # Write list file
    list_txt_path = os.path.join(dst_list, f"{out_split_name}.txt")
    with open(list_txt_path, 'w') as f:
        for p in patch_names:
            f.write(f"{p}\n")

    print(f"Finished split '{split_name}': Created {len(patch_names)} patches of size {patch_size}x{patch_size}.")
    print(f"List file saved at: {list_txt_path}")

def main():
    parser = argparse.ArgumentParser(description="Crop LEVIR-CD 1024x1024 images into 256x256 patches.")
    parser.add_argument('--input_dir', type=str, required=True, help="Path to original LEVIR-CD dataset root")
    parser.add_argument('--output_dir', type=str, required=True, help="Path to output cropped LEVIR-CD_256_patches directory")
    parser.add_argument('--patch_size', type=int, default=256, help="Crop patch size (default: 256)")

    args = parser.parse_args()

    for split in ['train', 'val', 'test']:
        crop_split(args.input_dir, args.output_dir, split, patch_size=args.patch_size)

if __name__ == '__main__':
    main()
