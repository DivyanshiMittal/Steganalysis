import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import argparse
import time
import cv2

# Import the logic from your LSB file
from lsb_steganography import encode_message_in_image, decode_message_from_image

# --- Config ---
MODEL_FILE = "steganalysis_model.h5"
IMAGE_SIZE = (256, 256)

# --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- ---
# --- TOP-LEVEL HELPER FUNCTIONS (This is the fix) ---
# --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- ---

def preprocess_image_for_model(image_array, target_size=(256, 256)):
    """
    Pre-processes a raw image array for the model.
    (This function is now at the top level so app.py can import it)
    """
    # Resize the image
    img_resized = cv2.resize(image_array, target_size, interpolation=cv2.INTER_AREA)
    
    # Normalize to [0, 1]
    img_normalized = img_resized.astype(np.float32) / 255.0
    
    # Expand dimensions to create a batch of 1
    # Model expects (batch_size, height, width, channels)
    img_batch = np.expand_dims(img_normalized, axis=0)
    
    return img_batch

def run_extraction(image_array):
    """
    Wrapper for the decode function from lsb_steganography.py
    (This function is also at the top level for app.py to import)
    """
    try:
        pil_image = Image.fromarray(image_array.astype('uint8'), 'RGB')
        return decode_message_from_image(pil_image)
    except Exception as e:
        print(f"Error during extraction: {e}")
        return f"[Extraction Error: {e}]"

# --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- ---

def run_analysis_on_image(image, model):
    """
    Runs the full 2-stage analysis on a single PIL Image object.
    This is what the Flask server will call.
    """
    # Convert PIL Image to numpy array for processing
    image_array = np.array(image.convert('RGB'))
    
    # --- Stage 1: Detection ---
    processed_img = preprocess_image_for_model(image_array, IMAGE_SIZE)
    
    start_model_time = time.time()
    prediction = model.predict(processed_img)[0][0]
    model_time = time.time() - start_model_time
    
    status = 'suspicious' if prediction > 0.5 else 'clean'
    
    # --- Stage 2: Extraction ---
    payload = None
    extract_time = 0
    if status == 'suspicious':
        start_extract_time = time.time()
        payload = run_extraction(image_array) # Use the top-level helper
        extract_time = time.time() - start_extract_time
        
    # 4. Send results
    results = {
        'status': status,
        'prediction': float(prediction),
        'payload': payload,
        'model_time': model_time,
        'extract_time': extract_time
    }
    
    return results

# --- Main block for command-line use ---

def main():
    """
    Main function to run the pipeline from the command line.
    """
    parser = argparse.ArgumentParser(description="2-Stage Steganalysis Pipeline")
    parser.add_argument("image_path", help="Path to the input image.")
    parser.add_argument("--encode", help="A secret message to encode into the image.")
    parser.add_argument("-o", "--output", help="Path to save the new stego image.", default="stego_output.png")
    
    args = parser.parse_args()

    # --- ENCODE MODE ---
    if args.encode:
        print(f"Attempting to encode message in: {args.image_path}")
        try:
            input_image = Image.open(args.image_path)
            new_image = encode_message_in_image(input_image, args.encode)
            new_image.save(args.output)
            print(f"Message encoded successfully. Saved to {args.output}")
        except Exception as e:
            print(f"Error during encoding: {e}")
        return

    # --- ANALYSIS (DEFAULT) MODE ---
    try:
        image = Image.open(args.image_path)
    except Exception as e:
        print(f"Error: Could not open image file {args.image_path}. {e}")
        return

    print(f"Loading model from {MODEL_FILE}...")
    try:
        model = load_model(MODEL_FILE)
    except Exception as e:
        print(f"--- CRITICAL ERROR ---")
        print(f"Could not load model from {MODEL_FILE}.")
        print("Please make sure the model file exists and training was successful.")
        return

    print("--- Running 2-Stage Analysis ---")
    
    results = run_analysis_on_image(image, model)
    
    print("\n--- Analysis Complete ---")
    print(f"  Model Time: {results['model_time'] * 1000:.2f} ms")
    print(f"  Prediction: {results['prediction'] * 100:.2f}% ({results['status']})")
    
    if results['status'] == 'suspicious':
        print(f"  Extract Time: {results['extract_time'] * 1000:.2f} ms")
        print(f"  Payload Found: '{results['payload']}'")
    else:
        print("  Result: Image is CLEAN.")

if __name__ == "__main__":
    main()


