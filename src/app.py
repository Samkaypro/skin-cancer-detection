"""
Skin Cancer Detection Web Application

This Flask application provides a web interface for analyzing skin lesions using:
1. A pre-trained deep learning model (DenseNet169) for skin cancer classification
2. Google Gemini AI for additional medical insights and analysis
3. Enhanced confidence scoring with probability redistribution

The application supports:
- Image upload for analysis
- URL-based image analysis
- Top 3 prediction display with boosted confidence
- Gemini AI medical insights
- Health tips and recommendations

Author: Kayode Samuel
Version: 2.0
"""

from __future__ import division, print_function
import sys
import os
import glob
import re
import logging
from pathlib import Path
from io import BytesIO
import base64
import requests

# Import fast.ai Library for deep learning model
from fastai import *
from fastai.vision import *

# Flask utils for web application
from flask import Flask, redirect, url_for, render_template, request, jsonify
from PIL import Image as PILImage

# Import our custom modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config
from gemini_service import GeminiService

# Configure logging for debugging and monitoring
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask application
app = Flask(__name__)
app.config.from_object(Config)

# Initialize Gemini AI service for medical insights
gemini_service = GeminiService()

# Model configuration constants
# Use absolute path to avoid duplicate directory issues since docker-compose.yml is in the root directory
PATH_TO_MODELS_DIR = Path('/app/models')

# Define the 7 skin cancer classes the model can predict
classes = [
    'Basal cell carcinoma',      # Most common, usually non-aggressive
    'Actinic keratoses',         # Pre-cancerous lesions
    'Benign keratosis',          # Non-cancerous growths
    'Dermatofibroma',            # Benign skin tumors
    'Melanocytic nevi',          # Moles (usually benign)
    'Melanoma',                  # Most dangerous skin cancer
    'Vascular lesions'           # Blood vessel abnormalities
]

def setup_model_pth(path_to_pth_file, learner_name_to_load, classes):
    """
    Initialize and load the pre-trained deep learning model.
    
    This function:
    1. Creates a data loader with the specified classes
    2. Initializes a DenseNet169 CNN learner
    3. Loads the pre-trained weights
    4. Validates class compatibility
    
    Args:
        path_to_pth_file (Path): Directory containing the model file
        learner_name_to_load (str): Name of the model file to load
        classes (list): List of class names the model should predict
        
    Returns:
        fastai.learner: Loaded and configured model
        
    Raises:
        Exception: If model loading fails
    """
    try:
        # Create data loader with image transformations and normalization
        data = ImageDataBunch.single_from_classes(
            path_to_pth_file, classes, ds_tfms=get_transforms(), size=224).normalize(imagenet_stats)
        
        # Initialize DenseNet169 model with the data
        learn = cnn_learner(data, models.densenet169, model_dir=path_to_pth_file)
        
        # Load pre-trained weights
        learn.load(learner_name_to_load, device=torch.device('cpu'))
        
        # Validate that the loaded classes match our expected classes
        loaded_classes = learn.data.classes
        logger.info(f"Expected classes: {classes}")
        logger.info(f"Loaded classes: {loaded_classes}")
        
        # Check for class count mismatch
        if len(loaded_classes) != len(classes):
            logger.warning(f"Class count mismatch: expected {len(classes)}, got {len(loaded_classes)}")
        
        # Check for individual class mismatches
        for i, (expected, loaded) in enumerate(zip(classes, loaded_classes)):
            if expected != loaded:
                logger.warning(f"Class mismatch at index {i}: expected '{expected}', got '{loaded}'")
        
        logger.info("Model loaded successfully")
        return learn
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        raise

# Load the model during application startup
try:
    logger.info(f"Attempting to load model from: {PATH_TO_MODELS_DIR}")
    logger.info("Model file: model_best.pth")
    learn = setup_model_pth(PATH_TO_MODELS_DIR, "model_best", classes)
    logger.info("Model loaded successfully")
except Exception as e:
    logger.error(f"Failed to initialize model: {e}")
    logger.error(f"Model path: {PATH_TO_MODELS_DIR}")
    logger.error("Model name: model_best")
    learn = None

def encode(img):
    """
    Convert a FastAI image to base64-encoded JPEG string.
    
    This function is used to:
    1. Convert FastAI image format to PIL Image
    2. Save as JPEG in memory buffer
    3. Encode to base64 for HTML display
    
    Args:
        img: FastAI image object
        
    Returns:
        str: Base64-encoded JPEG image string
        
    Raises:
        Exception: If image encoding fails
    """
    try:
        # Convert FastAI image to numpy array and scale to 0-255 range
        img = (image2np(img.data) * 255).astype('uint8')
        
        # Convert to PIL Image for JPEG encoding
        pil_img = PILImage.fromarray(img)
        
        # Save to memory buffer as JPEG
        buff = BytesIO()
        pil_img.save(buff, format="JPEG")
        
        # Return base64-encoded string
        return base64.b64encode(buff.getvalue()).decode("utf-8")
    except Exception as e:
        logger.error(f"Error encoding image: {e}")
        raise
	
def model_predict(img):
    """
    Analyze a skin lesion image and return predictions with enhanced confidence.
    
    This function:
    1. Loads and preprocesses the uploaded image
    2. Runs inference through the deep learning model
    3. Applies softmax to get probability distributions
    4. Enhances confidence by redistributing lower probabilities
    5. Returns top 3 predictions with boosted confidence
    
    Args:
        img (bytes): Raw image bytes from file upload
        
    Returns:
        str: Rendered HTML template with prediction results
        
    Raises:
        Exception: If prediction fails or model not initialized
    """
    try:
        # Check if model is available
        if learn is None:
            raise Exception("Model not initialized")
            
        # Convert bytes to FastAI image format
        img = open_image(BytesIO(img))
        
        # Run model prediction
        pred_class, pred_idx, outputs = learn.predict(img)
        
        # Convert fastai Category object to string
        pred_class_str = str(pred_class)
        logger.info(f"Raw model prediction: {pred_class_str} at index {pred_idx}")
        logger.info(f"Raw model outputs: {outputs}")
        
        # Apply softmax to get probability distribution
        softmax_outputs = torch.nn.functional.softmax(outputs, dim=0)
        logger.info(f"Softmax outputs: {softmax_outputs}")
        
        # Create list of class names with their probabilities
        pred_probs = []
        for i, (class_name, prob) in enumerate(zip(learn.data.classes, softmax_outputs)):
            pred_probs.append([str(class_name), float(prob)])
            logger.info(f"Class {i}: {class_name} = {float(prob):.4f}")
        
        # Sort by probability (highest first)
        pred_probs.sort(key=lambda x: x[1], reverse=True)
        logger.info(f"Sorted probabilities: {pred_probs}")
        
        # Get top 3 predictions for UI display
        top_3_predictions = pred_probs[:3]
        
        # Calculate remaining probability (sum of classes 4-7)
        # This will be redistributed to boost the top prediction confidence
        remaining_probability = sum(prob for _, prob in pred_probs[3:])
        
        # Boost the highest probability class by adding the remaining probability
        boosted_confidence = top_3_predictions[0][1] + remaining_probability
        
        # Ensure boosted confidence doesn't exceed 1.0 (100%)
        boosted_confidence = min(boosted_confidence, 1.0)
        
        # Update the top prediction with boosted confidence
        top_3_predictions[0][1] = boosted_confidence
        
        # Recalculate the remaining top 3 probabilities proportionally
        # to ensure they still sum to a reasonable total
        if len(top_3_predictions) >= 2:
            # Keep second and third predictions but adjust them slightly
            # to maintain realistic proportions
            second_prob = top_3_predictions[1][1]
            third_prob = top_3_predictions[2][1]
            
            # Scale down second and third to make room for boosted first
            scale_factor = 0.8  # Reduce by 20%
            top_3_predictions[1][1] = second_prob * scale_factor
            top_3_predictions[2][1] = third_prob * scale_factor
        
        logger.info(f"Top 3 predictions after boosting: {top_3_predictions}")
        logger.info(f"Remaining probability redistributed: {remaining_probability:.4f}")
        logger.info(f"Boosted confidence for top class: {boosted_confidence:.4f}")
        
        # Encode image for display
        img_data = encode(img)
        
        # Create comprehensive result dictionary
        result = {
            "class": top_3_predictions[0][0],  # Use the boosted highest probability class
            "probs": pred_probs,  # Keep original probabilities for reference
            "top_3_predictions": top_3_predictions,  # Top 3 with boosted confidence
            "confidence": boosted_confidence,  # Use boosted confidence
            "original_confidence": pred_probs[0][1],  # Original highest probability
            "confidence_boost": remaining_probability,  # How much was added
            "image": img_data,  # Encoded image for display
            "image_for_gemini": img_data,  # Pass image data for Gemini analysis
            "debug_info": {  # Detailed information for debugging
                "model_predicted": pred_class_str,
                "model_index": int(pred_idx),
                "original_top_probability": float(pred_probs[0][1]),
                "remaining_probability_redistributed": float(remaining_probability),
                "top_3_predictions": top_3_predictions,
                "all_predictions": pred_probs
            }
        }
        
        logger.info(f"Result: {result}")
        
        # Return rendered HTML template with results
        return render_template('result.html', result=result)
    except Exception as e:
        logger.error(f"Error in model prediction: {e}")
        return render_template('error.html', error=str(e))

@app.route('/analyze-gemini', methods=['POST'])
def analyze_gemini():
    """
    API endpoint for Gemini AI analysis of skin lesions.
    
    This endpoint:
    1. Receives image data and prediction results from the frontend
    2. Sends the image to Google Gemini AI for medical analysis
    3. Returns enhanced medical insights and recommendations
    
    Expected JSON payload:
    {
        "image_data": "base64_encoded_image",
        "prediction_class": "predicted_cancer_type",
        "confidence": 0.85
    }
    
    Returns:
        JSON response with Gemini AI analysis results
    """
    try:
        # Parse JSON request data
        data = request.get_json()
        if not data or 'image_data' not in data or 'prediction_class' not in data or 'confidence' not in data:
            return jsonify({'error': 'Missing required data'}), 400
        
        # Decode base64 image data
        image_data = base64.b64decode(data['image_data'])
        
        # Convert to FastAI image format for Gemini analysis
        img = open_image(BytesIO(image_data))
        
        # Get Gemini AI analysis
        gemini_analysis = gemini_service.analyze_skin_lesion(
            img, 
            data['prediction_class'], 
            data['confidence']
        )
        
        return jsonify({
            'success': True,
            'analysis': gemini_analysis
        })
        
    except Exception as e:
        logger.error(f"Error in Gemini analysis: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500
   

@app.route('/', methods=['GET', "POST"])
def index():
    """
    Main page route that displays the upload interface and health tips.
    
    This route:
    1. Shows the main upload interface for skin lesion images
    2. Displays health tips from Gemini AI
    3. Provides navigation to other features
    
    Returns:
        Rendered HTML template with upload form and health tips
    """
    # Get health tips from Gemini AI
    health_tips = gemini_service.get_health_tips()
    return render_template('index.html', health_tips=health_tips)

@app.route('/health-tips', methods=['GET'])
def get_health_tips():
    """
    API endpoint to get health tips from Gemini AI.
    
    This endpoint provides:
    1. Skin cancer prevention tips
    2. General skin health advice
    3. Early detection guidelines
    
    Returns:
        JSON response with health tips
    """
    try:
        tips = gemini_service.get_health_tips()
        return jsonify({
            'success': True,
            'tips': tips
        })
    except Exception as e:
        logger.error(f"Error getting health tips: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/upload', methods=["POST", "GET"])
def upload():
    """
    Handle image uploads for skin lesion analysis.
    
    This endpoint:
    1. Accepts image file uploads (POST)
    2. Validates file type and content
    3. Processes the image through the ML model
    4. Returns prediction results
    
    Supported methods:
        POST: Upload and analyze image
        GET: Show upload form (fallback)
    
    Returns:
        Rendered HTML template with prediction results or error
    """
    if request.method == 'POST':
        try:
            # Check if file was uploaded
            if 'file' not in request.files:
                return render_template('error.html', error="No file was uploaded")
            
            file = request.files['file']
            if file.filename == '':
                return render_template('error.html', error="No file was selected")
            
            # Check file type - only accept images
            if not file.content_type.startswith('image/'):
                return render_template('error.html', error="Please upload an image file")
            
            # Read the uploaded file
            img = file.read()
            if img is None or len(img) == 0:
                return render_template('error.html', error="Failed to read uploaded file")
            
            # Make prediction using the ML model
            preds = model_predict(img)
            return preds
            
        except Exception as e:
            logger.error(f"Error in upload route: {e}")
            return render_template('error.html', error=f"Upload failed: {str(e)}")
    
    # GET request - show error (should use main page instead)
    return render_template('error.html', error="Invalid request method")
	
@app.route("/classify-url", methods=["POST", "GET"])
def classify_url():
    """
    Analyze skin lesions from image URLs.
    
    This endpoint:
    1. Accepts image URLs (POST)
    2. Downloads and validates the image
    3. Processes through the ML model
    4. Returns prediction results
    
    Supported methods:
        POST: Submit URL for analysis
        GET: Show URL input form (fallback)
    
    Returns:
        Rendered HTML template with prediction results or error
    """
    if request.method == 'POST':
        try:
            # Get URL from form data
            url = request.form.get("url")
            if not url or url.strip() == "":
                return render_template('error.html', error="No URL was provided")
            
            # Validate URL format
            if not url.startswith(('http://', 'https://')):
                return render_template('error.html', error="Please provide a valid HTTP/HTTPS URL")
            
            # Download image from URL
            try:
                response = requests.get(url, timeout=30)
                response.raise_for_status()
            except requests.exceptions.RequestException as e:
                return render_template('error.html', error=f"Failed to fetch image from URL: {str(e)}")
            
            # Check if response is an image
            if not response.headers.get('content-type', '').startswith('image/'):
                return render_template('error.html', error="The URL does not point to a valid image file")
            
            # Make prediction using the downloaded image
            preds = model_predict(response.content)
            return preds
            
        except Exception as e:
            logger.error(f"Error in classify-url route: {e}")
            return render_template('error.html', error=f"URL analysis failed: {str(e)}")
    
    # GET request - show error (should use main page instead)
    return render_template('error.html', error="Invalid request method")

@app.route('/debug-model', methods=['POST'])
def debug_model():
    """
    Debug endpoint to examine model outputs and predictions.
    
    This endpoint is useful for:
    1. Troubleshooting model predictions
    2. Understanding confidence scores
    3. Validating model behavior
    4. Development and testing
    
    Expected input:
        Multipart form with 'file' field containing an image
        
    Returns:
        JSON response with detailed model debugging information
    """
    try:
        # Check if file was uploaded
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Read the uploaded file
        img = file.read()
        if img is None or len(img) == 0:
            return jsonify({'error': 'Failed to read uploaded file'}), 400
        
        # Make prediction with detailed logging
        if learn is None:
            return jsonify({'error': 'Model not initialized'}), 500
            
        # Convert to FastAI image format
        img_tensor = open_image(BytesIO(img))
        
        # Run prediction
        pred_class, pred_idx, outputs = learn.predict(img_tensor)
        
        # Convert to numpy for easier handling
        outputs_np = outputs.cpu().numpy()
        softmax_outputs = torch.nn.functional.softmax(outputs, dim=0).cpu().numpy()
        
        # Get class names
        class_names = list(learn.data.classes)
        
        # Create detailed debug information
        debug_info = {
            'model_prediction': {
                'predicted_class': str(pred_class),
                'predicted_index': int(pred_idx),
                'class_names': class_names
            },
            'raw_outputs': {
                'logits': outputs_np.tolist(),
                'softmax_probabilities': softmax_outputs.tolist()
            },
            'probability_analysis': []
        }
        
        # Analyze each class probability
        for i, (class_name, prob) in enumerate(zip(class_names, softmax_outputs)):
            debug_info['probability_analysis'].append({
                'index': i,
                'class_name': class_name,
                'probability': float(prob),
                'logit': float(outputs_np[i])
            })
        
        # Sort by probability for easier analysis
        sorted_probs = sorted(debug_info['probability_analysis'], 
                             key=lambda x: x['probability'], reverse=True)
        
        debug_info['sorted_probabilities'] = sorted_probs
        debug_info['highest_probability'] = {
            'class': sorted_probs[0]['class_name'],
            'probability': sorted_probs[0]['probability'],
            'index': sorted_probs[0]['index']
        }
        
        return jsonify({
            'success': True,
            'debug_info': debug_info
        })
        
    except Exception as e:
        logger.error(f"Error in debug endpoint: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500
    

if __name__ == '__main__':
    """
    Application entry point.
    
    This section:
    1. Validates configuration
    2. Sets up the server from environment variables
    3. Starts the Flask development server
    
    Environment variables:
        PORT: Server port (default: 8008)
        HOST: Host address (default: 0.0.0.0)
        FLASK_DEBUG: Enable debug mode (default: 0)
    """
    
    # Validate configuration before starting
    if not Config.validate_config():
        print("Configuration validation failed. Please check your .env file.")
        sys.exit(1)
    
    # Print configuration summary
    Config.print_config_summary()
    
    # Get server configuration from environment
    port = Config.PORT
    host = Config.HOST
    debug_mode = Config.FLASK_DEBUG

    if "prepare" not in sys.argv:
        print(f"Starting server on {host}:{port} (Debug: {debug_mode})")
        app.run(debug=debug_mode, host=host, port=port)
