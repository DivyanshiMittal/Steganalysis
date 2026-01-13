from PIL import Image
import numpy as np

# --- Public constant for the delimiter ---
DELIMITER = "STEGSTOP"

def text_to_binary(text):
    """Converts a text string to its 8-bit binary representation."""
    return ''.join(format(ord(char), '08b') for char in text)

def binary_to_text(binary):
    """Converts a binary string back to a text string."""
    try:
        binary_values = [binary[i:i+8] for i in range(0, len(binary), 8)]
        text = ""
        for val in binary_values:
            if len(val) == 8:
                text += chr(int(val, 2))
            else:
                # Incomplete byte, likely end of message
                pass
        return text
    except Exception as e:
        print(f"Error converting binary to text: {e}, binary was: {binary[:50]}...")
        return None

def encode_message_in_image(image, message):
    """
    Encodes a secret message into a PIL Image object and returns a new PIL Image.
    This is the function name `main_pipeline.py` expects.
    """
    
    # Create a copy to modify
    new_image = image.copy()
    width, height = new_image.size
    
    # Convert message to binary
    binary_message = text_to_binary(message) + text_to_binary(DELIMITER)
    message_len = len(binary_message)
    
    if message_len > (width * height * 3):
        raise ValueError("Message is too large to encode in this image.")
        
    data_index = 0
    
    # Use numpy for much faster pixel manipulation
    pixels = np.array(new_image)
    
    for y in range(height):
        for x in range(width):
            # Get the RGB values
            rgb = pixels[y, x]
            
            # Iterate over R, G, B channels
            for i in range(3):
                if data_index < message_len:
                    # Get the current pixel's LSB
                    current_lsb = rgb[i] & 1
                    message_bit = int(binary_message[data_index])
                    
                    if current_lsb != message_bit:
                        # Flip the LSB
                        rgb[i] = rgb[i] ^ 1
                        
                    data_index += 1
                else:
                    # Message is done, break all loops
                    break
            if data_index >= message_len:
                break
        if data_index >= message_len:
            break
            
    # Create a new PIL Image from the modified numpy array
    return Image.fromarray(pixels)

def decode_message_from_image(image):
    """
    Decodes a secret message from a PIL Image object.
    This is the function name `main_pipeline.py` expects.
    """
    
    pixels = np.array(image)
    width, height = image.size
    
    binary_message = ""
    
    # --- THIS IS THE FIX ---
    # The variable is DELIMITER (one 'T'), not DELIMITTER (two 'T's)
    delimiter_binary = text_to_binary(DELIMITER)
    # --- END OF FIX ---
    
    delimiter_len = len(delimiter_binary)
    
    for y in range(height):
        for x in range(width):
            rgb = pixels[y, x]
            
            for i in range(3):
                # Extract the LSB
                binary_message += str(rgb[i] & 1)
                
                # Check if the end of the message (delimiter) has been found
                if len(binary_message) > delimiter_len:
                    if binary_message[-delimiter_len:] == delimiter_binary:
                        # Found the delimiter, return the message without it
                        return binary_to_text(binary_message[:-delimiter_len])
    
    # If we get here, the delimiter was not found
    return "[No Message Found or Delimiter Missing]"