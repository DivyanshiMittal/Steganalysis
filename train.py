import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# Import our custom files
from steganalysis_model import build_steganalysis_model

# --- Config ---
IMAGE_SIZE = (256, 256)
BATCH_SIZE = 32
EPOCHS = 30
MODEL_FILE = "steganalysis_model.h5"

# --- Data Loading (from Pre-processed folder) ---

def load_processed_data(data_dir):
    """
    Loads the pre-processed images and labels from the ProcessedData folder.
    """
    clean_dir = os.path.join(data_dir, 'clean')
    stego_dir = os.path.join(data_dir, 'stego')

    filepaths = []
    labels = []

    print(f"Scanning for images in {data_dir}...")

    # Load clean images (label 0)
    clean_files = os.listdir(clean_dir)
    for f in clean_files:
        filepaths.append(os.path.join(clean_dir, f))
        labels.append(0.0) # 0.0 for 'clean'

    # Load stego images (label 1)
    stego_files = os.listdir(stego_dir)
    for f in stego_files:
        filepaths.append(os.path.join(stego_dir, f))
        labels.append(1.0) # 1.0 for 'stego'

    print(f"Found {len(filepaths)} total processed images.")
    return filepaths, labels

def data_generator(filepaths, labels, batch_size):
    """
    A generator to load images in batches during training.
    """
    num_samples = len(filepaths)
    while True:
        # Shuffle data at the start of each epoch
        indices = np.arange(num_samples)
        np.random.shuffle(indices)
        
        for offset in range(0, num_samples, batch_size):
            batch_indices = indices[offset:offset+batch_size]
            
            batch_filepaths = [filepaths[i] for i in batch_indices]
            batch_labels = [labels[i] for i in batch_indices]
            
            x_batch = []
            y_batch = []
            
            for f, l in zip(batch_filepaths, batch_labels):
                try:
                    # Load the pre-processed image
                    img = cv2.imread(f, cv2.IMREAD_COLOR) # Load as 3-channel
                    if img is None:
                        print(f"Warning: Could not read {f}. Skipping.")
                        continue
                    
                    # Normalize to [0, 1]
                    x_batch.append(img.astype(np.float32) / 255.0)
                    y_batch.append(l)
                except Exception as e:
                    print(f"Error loading {f}: {e}. Skipping.")

            yield np.array(x_batch), np.array(y_batch)

# --- Main Training Function ---

def main():
    """
    Main function to run the training.
    """
    import sys
    if len(sys.argv) < 2:
        print("Error: Please provide the path to the 'ProcessedData' directory.")
        print("Usage: python3 train.py /path/to/ProcessedData")
        return

    data_dir = sys.argv[1]
    if not os.path.exists(data_dir):
        print(f"Error: Directory not found at {data_dir}")
        return

    # 1. Load data
    filepaths, labels = load_processed_data(data_dir)
    if not filepaths:
        print("Error: No images found. Did pre-processing fail?")
        return

    # Split into training and validation
    train_files, val_files, train_labels, val_labels = train_test_split(
        filepaths, labels, test_size=0.1, random_state=42, stratify=labels
    )
    
    print(f"Training with {len(train_files)} images.")
    print(f"Validating with {len(val_files)} images.")

    # 2. Create generators
    train_gen = data_generator(train_files, train_labels, BATCH_SIZE)
    val_gen = data_generator(val_files, val_labels, BATCH_SIZE)

    train_steps = len(train_files) // BATCH_SIZE
    val_steps = len(val_files) // BATCH_SIZE

    if train_steps == 0 or val_steps == 0:
        print(f"Error: Not enough data for batch size {BATCH_SIZE}.")
        print(f"Train steps: {train_steps}, Val steps: {val_steps}")
        return

    # 3. Build and compile model
    print("Building and compiling model...")
    # Use the function name from steganalysis_model.py
    model = build_steganalysis_model(input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3))
    
    optimizer = Adam(learning_rate=0.001)
    
    # --- THIS IS THE UPDATED PART ---
    # We now track accuracy, precision, and recall
    metrics_to_track = [
        'accuracy', 
        tf.keras.metrics.Precision(name='precision'),
        tf.keras.metrics.Recall(name='recall')
    ]
    
    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=metrics_to_track  # Use the new metrics list
    )
    # ----------------------------------
    
    model.summary()

    # 4. Callbacks
    callbacks = [
        ModelCheckpoint(MODEL_FILE, monitor='val_accuracy', save_best_only=True, mode='max', verbose=1),
        EarlyStopping(monitor='val_accuracy', patience=5, mode='max', verbose=1, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=2, min_lr=0.00001, verbose=1)
    ]

    # 5. Start training
    print(f"\n--- Starting Model Training (Epochs: {EPOCHS}) ---")
    
    model.fit(
        train_gen,
        steps_per_epoch=train_steps,
        epochs=EPOCHS,
        validation_data=val_gen,
        validation_steps=val_steps,
        callbacks=callbacks,
        verbose=1
    )
    
    print(f"\n--- Training Complete ---")
    print(f"Best model saved to {MODEL_FILE}")

if __name__ == "__main__":
    main()

