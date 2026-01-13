import os
import cv2
import numpy as np
import sys
import argparse
from tqdm import tqdm # For a progress bar
import random

# Import LSB logic
from lsb_steganography import encode_message_in_memory, get_random_string, DELIMITER

# --- Config ---
IMAGE_SIZE = (256, 256) # (Height, Width)
PAYLOAD_RATE = 0.5 # 50% payload

def find_image_files(dataset_root):
    """Finds all image files in the dataset directory."""
    print(f"Scanning for images in: {dataset_root}")
    image_files = []
    supported_exts = ['.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff']
    
    for root, _, files in os.walk(dataset_root):
        for file in files:
            if os.path.splitext(file)[1].lower() in supported_exts:
                image_files.append(os.path.join(root, file))
                
    print(f"Found {len(image_files)} total images.")
    return image_files

def process_and_save_images(cover_paths, output_dir):
    """
    Processes all cover images and saves a 'clean' and 'stego'
    version of each.
    """
    clean_dir = os.path.join(output_dir, "clean")
    stego_dir = os.path.join(output_dir, "stego")
    
    os.makedirs(clean_dir, exist_ok=True)
    os.makedirs(stego_dir, exist_ok=True)
    
    print(f"Saving clean images to: {clean_dir}")
    print(f"Saving stego images to: {stego_dir}")
    
    processed_count = 0
    
    # Use tqdm for a progress bar
    for image_path in tqdm(cover_paths, desc="Processing Images"):
        try:
            # Load image
            image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
            
            if image is None:
                print(f"Warning: Could not read image {image_path}. Skipping.")
                continue
            
            # Handle grayscale/alpha
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            if image.shape[2] == 4:
                image = image[:, :, :3]
            
            # --- 1. Create and save CLEAN image ---
            # Resize image (Width, Height for cv2)
            resized_clean = cv2.resize(image, (IMAGE_SIZE[1], IMAGE_SIZE[0]), interpolation=cv2.INTER_AREA)
            
            # Get a unique filename (using index)
            base_filename = f"{processed_count:06d}.png" # e.g., 000001.png
            clean_save_path = os.path.join(clean_dir, base_filename)
            
            # Save as PNG (lossless)
            cv2.imwrite(clean_save_path, resized_clean)
            
            # --- 2. Create and save STEGO image ---
            # We use the *resized* clean image to create the stego image
            # to ensure the payload calculation is correct
            max_bytes = (IMAGE_SIZE[0] * IMAGE_SIZE[1] * 3) // 8
            payload_size = int(max_bytes * PAYLOAD_RATE) - len(DELIMITER) - 1
            
            if payload_size <= 0:
                print(f"Warning: Image {image_path} too small for payload. Skipping stego.")
                continue
            
            message = get_random_string(payload_size)
            
            # Use the resized_clean image as the base
            image_stego = encode_message_in_memory(resized_clean, message)
            
            stego_save_path = os.path.join(stego_dir, base_filename)
            cv2.imwrite(stego_save_path, image_stego)
            
            processed_count += 1

        except Exception as e:
            print(f"Error processing image {image_path}: {e}")
            
    print(f"--- Pre-processing Complete ---")
    print(f"Successfully created {processed_count} clean images.")
    print(f"Successfully created {processed_count} stego images.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pre-process steganalysis dataset.")
    parser.add_argument("input_dir", help="Directory of raw cover images (e.g., 'MyDatasets')")
    parser.add_argument("output_dir", help="Directory to save processed images (e.g., 'ProcessedData')")
    
    args = parser.parse_args()
    
    cover_paths = find_image_files(args.input_dir)
    if not cover_paths:
        print("Error: No images found in input directory.")
    else:
        process_and_save_images(cover_paths, args.output_dir)
