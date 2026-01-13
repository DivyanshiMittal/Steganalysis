import tensorflow as tf
from tensorflow.keras.layers import Conv2D, SeparableConv2D, BatchNormalization, Activation, MaxPooling2D, GlobalAveragePooling2D, Dense, Dropout, Input
from tensorflow.keras.models import Model
import numpy as np

# --- HIGH-PASS FILTER KERNEL (THE "SECRET SAUCE") ---
# These are the Spatially Rich Model (SRM) filters, a standard in steganalysis.
# They are designed to suppress image content and amplify steganographic noise.

def get_srm_kernels():
    """
    Returns the 3x3 SRM high-pass filter kernels as a non-trainable
    Keras initializer.
    """
    
    # --- This is the fix ---
    # Define the 3 high-pass kernels
    # Shape (3, 3, 3) -> (num_kernels, height, width)
    kv = np.array([
        [[-1, 2, -1], [-2, 4, -2], [-1, 2, -1]],  # Kernel 0
        [[-1, -2, -1], [2, 4, 2], [-1, -2, -1]],  # Kernel 1
        [[0, 1, 0], [1, -4, 1], [0, 1, 0]],      # Kernel 2 (Laplacian)
    ], dtype=np.float32) / 12.0 # Normalize
    
    # Keras expects kernel shape (height, width, in_channels, out_channels)
    # We want to apply each kernel to its own corresponding input channel
    # R -> K0 -> Out0
    # G -> K1 -> Out1
    # B -> K2 -> Out2
    
    # Create an empty kernel of shape (3, 3, 3, 3)
    kernels = np.zeros((3, 3, 3, 3), dtype=np.float32)
    
    # Assign each kernel to its respective input/output channel
    kernels[:, :, 0, 0] = kv[0] # Apply kernel 0 to input channel 0 -> output channel 0
    kernels[:, :, 1, 1] = kv[1] # Apply kernel 1 to input channel 1 -> output channel 1
    kernels[:, :, 2, 2] = kv[2] # Apply kernel 2 to input channel 2 -> output channel 2
    
    # Keras expects (height, width, in_channels, out_channels)
    return tf.keras.initializers.Constant(kernels)

    
# --- MODEL ARCHITECTURE ---

def build_steganalysis_model(input_shape=(256, 256, 3)):
    """
    Builds the lightweight CNN model for steganalysis.
    This version includes the mandatory high-pass filter layer.
    """
    
    inputs = Input(shape=input_shape)

    # --- 1. High-Pass Filter Layer (CRITICAL FIX) ---
    # This is the new, non-trainable first layer.
    # It extracts the noise/residual features from the image.
    high_pass_layer = Conv2D(
        filters=3,
        kernel_size=3,
        padding='same',
        activation=None, # No activation
        kernel_initializer=get_srm_kernels(), # Use our filters
        trainable=False, # This layer MUST NOT be trained
        name='high_pass_filter'
    )
    
    # Apply the filter to the inputs
    noise_features = high_pass_layer(inputs)
    
    # --- 2. Standard CNN (now sees *only* the noise) ---
    # The rest of the model is now a standard classifier.
    # It learns to find patterns *in the noise features*.
    
    # Block 1
    x = Conv2D(64, (3, 3), padding='same', name='conv1')(noise_features)
    x = BatchNormalization(name='bn1')(x)
    x = Activation('relu', name='relu1')(x)
    x = MaxPooling2D(pool_size=(2, 2), name='pool1')(x)

    # Block 2
    x = SeparableConv2D(128, (3, 3), padding='same', name='conv2')(x)
    x = BatchNormalization(name='bn2')(x)
    x = Activation('relu', name='relu2')(x)
    x = MaxPooling2D(pool_size=(2, 2), name='pool2')(x)

    # Block 3
    x = SeparableConv2D(256, (3, 3), padding='same', name='conv3')(x)
    x = BatchNormalization(name='bn3')(x)
    x = Activation('relu', name='relu3')(x)
    x = MaxPooling2D(pool_size=(2, 2), name='pool3')(x)

    # Block 4
    x = SeparableConv2D(512, (3, 3), padding='same', name='conv4')(x)
    x = BatchNormalization(name='bn4')(x)
    x = Activation('relu', name='relu4')(x)

    # --- 3. Classifier Head ---
    x = GlobalAveragePooling2D(name='gap')(x)
    x = Dropout(0.5, name='dropout')(x)
    x_classifier = Dense(128, activation='relu', name='dense1')(x)
    
    # Output layer: 1 neuron (stego/clean) with sigmoid
    outputs = Dense(1, activation='sigmoid', name='output')(x_classifier)
    
    # Build the model
    model = Model(inputs=inputs, outputs=outputs)
    
    return model

