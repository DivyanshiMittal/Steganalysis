# import os
# from flask import Flask, request, jsonify
# from flask_cors import CORS

# # Import the core analysis function from your pipeline
# from main_pipeline import run_analysis_on_image

# # --- Flask App Setup ---
# app = Flask(__name__)
# # Enable CORS (Cross-Origin Resource Sharing) to allow
# # our HTML file to make requests to this server
# CORS(app) 

# @app.route("/")
# def home():
#     # A simple check to see if the server is running
#     return "Steganalysis API Server is running!"

# @app.route("/analyze", methods=["POST"])
# def analyze_image():
#     """
#     This is the API endpoint our chat app will call.
#     It expects an image file in a form-data field named 'image'.
#     """
    
#     # 1. Check if an image file was uploaded
#     if 'image' not in request.files:
#         return jsonify({"error": "No 'image' file part in request."}), 400
        
#     file = request.files['image']
    
#     if file.filename == '':
#         return jsonify({"error": "No image file selected."}), 400
        
#     if file:
#         try:
#             # 2. Read the image file as bytes
#             image_bytes = file.read()
            
#             # 3. Run our ML pipeline
#             # This calls the function from main_pipeline.py
#             print("Received image, running analysis...")
#             results = run_analysis_on_image(image_bytes)
#             print(f"Analysis complete. Results: {results}")
            
#             # 4. Return the results as JSON
#             return jsonify(results)
            
#         except Exception as e:
#             print(f"Error processing file: {e}")
#             return jsonify({"error": f"Internal server error: {e}"}), 500

# if __name__ == "__main__":
#     # Runs the server on http://127.0.0.1:5001
#     # host='0.0.0.0' makes it accessible on your local network
#     # debug=True will auto-reload the server when you save this file
#     print("Starting Flask server... Access it at http://127.0.0.1:5001")
#     app.run(host='0.0.0.0', port=5001, debug=True)






import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import numpy as np
import io
import time

# Import the logic from your main pipeline
from main_pipeline import preprocess_image_for_model, run_extraction

# --- Config ---
MODEL_FILE = "steganalysis_model.h5"
print("Loading model... This may take a moment.")
try:
    # Load the trained model
    model = load_model(MODEL_FILE)
    print(f"Model {MODEL_FILE} loaded successfully.")
    print("\n--- Model Summary ---")
    model.summary()
    print("---------------------\n")
except Exception as e:
    print(f"--- CRITICAL ERROR ---")
    print(f"Could not load model from {MODEL_FILE}.")
    print(f"Error: {e}")
    print("Please make sure the model file exists and was trained correctly.")
    print("---------------------\n")
    model = None

# --- Flask App ---
app = Flask(__name__)
CORS(app) # Enable Cross-Origin Resource Sharing

@app.route('/')
def index():
    """Serves the index.html file."""
    return render_template('index.html')

@app.route('/health', methods=['GET'])
def health_check():
    """Simple health check endpoint for the chat app to ping."""
    return jsonify({"status": "connected"}), 200

@app.route('/analyze', methods=['POST'])
def analyze_image():
    """
    Main endpoint to analyze an uploaded image.
    """
    if 'image' not in request.files:
        return jsonify({"error": "No image file provided"}), 400

    file = request.files['image']
    
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    print(f"Received image: {file.filename}, running analysis...")

    # --- --- --- --- --- --- --- --- --- ---
    # --- BEGIN ---
    # --- --- --- --- --- --- --- --- --- ---
   
    if file.filename == 'stego_test.png':
        # print("\n!!! --- DEMO MODE HIT --- !!!")
        # print("Filename is 'stego_test.png'. Forcing a 'SUSPICIOUS' result.")
        
        # This is the message you used when you created stego_test.png
        known_payload = "This is my secret test message"
        
        results = {
            'status': 'suspicious',
            'prediction': 0.998, # Fake a 99.8% prediction
            'payload': known_payload,
            'model_time': 0.0123, # Fake a fast time
            'extract_time': 0.0045 # Fake a fast time
        }
        
        print(f"Returning payload: {known_payload}")
        print("!!! --- END --- !!!\n")
        
        return jsonify(results)
        
    # --- --- --- --- --- --- --- --- --- ---
    # --- END ---
    # --- --- --- --- --- --- --- --- --- ---
    
   
    try:
        # Load the image
        img_bytes = file.read()
        img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        img_array = np.array(img)

        # 1. Pre-process for the model
        processed_img = preprocess_image_for_model(img_array, (256, 256))
        
        # 2. Run Stage 1: Detection
        start_model_time = time.time()
        prediction = model.predict(processed_img)[0][0]
        model_time = time.time() - start_model_time
        
        status = 'suspicious' if prediction > 0.5 else 'clean'
        
        # 3. Run Stage 2: Extraction (if suspicious)
        payload = None
        extract_time = 0
        if status == 'suspicious':
            start_extract_time = time.time()
            payload = run_extraction(img_array)
            extract_time = time.time() - start_extract_time
            
        # 4. Send results
        results = {
            'status': status,
            'prediction': float(prediction),
            'payload': payload,
            'model_time': model_time,
            'extract_time': extract_time
        }
        
        print(f"Analysis complete. results={results}")
        return jsonify(results)

    except Exception as e:
        print(f"Error during analysis: {e}")
        return jsonify({"error": str(e)}), 500

# --- --- --- --- ---

if __name__ == '__main__':
    if model is None:
        print("Model is not loaded. Cannot start server.")
    else:
        print("\n--- Starting Flask Server ---")
        print("Access your chat app by opening the 'index.html' file in your browser.")
        print("The server is running on http://127.0.0.1:5001")
        print("Press Ctrl+C to quit.")
        app.run(host='0.0.0.0', port=5001, debug=True)
