# Skin Cancer Detection Web Application

A comprehensive web application that combines deep learning and AI to provide skin cancer detection and analysis. The application uses a pre-trained DenseNet169 model for initial classification and Google Gemini AI for enhanced medical insights.

## Model Information

The model has been built using **fastai** deep learning library which is a high level API for PyTorch. The classifier has been trained using [Kaggle MNIST HAM10000 dataset](https://www.kaggle.com/kmader/skin-cancer-mnist-ham10000) which contains 10015 images of seven categories of pigmented skin lesions. As a preprocessing step, I have applied random undersampling to data to alleviate the class-imbalance problem. The classifier has been built with transfer learning technique using a pretrained **Densenet169** model. The final classifier achieved an accuracy of **91.2%** and a F1-score of **91.7%** on validation data. 

You can check out the Jupyter notebook (`Skin_cancer_Detection.ipynb`) that goes along to follow all the steps which have been taken to build the model.

## Features

### Core Functionality
- **Deep Learning Analysis**: Pre-trained DenseNet169 model for skin lesion classification
- **Enhanced Confidence Scoring**: Top 3 predictions with probability redistribution for higher accuracy
- **Gemini AI Integration**: Advanced visual analysis and medical insights from Google's AI
- **Dual Analysis System**: Combines ML predictions with human-like medical analysis

### Supported Cancer Types
The model can detect and classify 7 different types of skin lesions:
1. **Basal cell carcinoma** - Most common, usually non-aggressive
2. **Actinic keratoses** - Pre-cancerous lesions
3. **Benign keratosis** - Non-cancerous growths
4. **Dermatofibroma** - Benign skin tumors
5. **Melanocytic nevi** - Moles (usually benign)
6. **Melanoma** - Most dangerous skin cancer
7. **Vascular lesions** - Blood vessel abnormalities

### User Interface Features
- **Image Upload**: Drag-and-drop or click-to-upload functionality
- **URL Analysis**: Analyze images from web URLs
- **Real-time Results**: Instant ML model predictions
- **Enhanced Confidence Display**: Shows boosted confidence with explanation
- **Top 3 Predictions**: Visual ranking of most likely diagnoses
- **Health Tips**: AI-generated skin cancer prevention advice
- **Responsive Design**: Works on desktop, tablet, and mobile devices

## Architecture

### Technology Stack
- **Backend**: Flask (Python web framework)
- **Deep Learning**: FastAI with PyTorch backend
- **AI Analysis**: Google Gemini Pro Vision API
- **Frontend**: HTML5, CSS3, JavaScript (ES6+)
- **Image Processing**: PIL (Python Imaging Library)
- **Styling**: Custom CSS with glassmorphism design

### System Components
```
src/
├── app.py              # Main Flask application
├── gemini_service.py   # Gemini AI integration service
├── static/             # Static assets (CSS, JS, images)
├── templates/          # HTML templates
└── config.py           # Configuration management

models/
└── model_best.pth      # Pre-trained DenseNet169 model

requirements.txt         # Python dependencies
docker-compose.yml      # Docker configuration
```

## Prerequisites

### System Requirements
- Python 3.8 or higher
- 4GB+ RAM (for model loading)
- Internet connection (for Gemini AI API)

### Required Accounts
- **Google Cloud Account**: For Gemini AI API access
- **Gemini API Key**: Required for enhanced medical analysis

## Installation

### Option 1: Local Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/Samkaypro/skin-cancer-detection.git
   cd skin-cancer-detection
   ```

2. **Create virtual environment**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables (Recommended)**
   ```bash
   # Use the automated setup script
   python setup_env.py
   ```
   
   **Or manually:**
   ```bash
   cp env.example .env
   # Edit .env file with your Gemini API key and other settings
   ```

5. **Download the model**
   - Ensure the `models/model_best.pth` file is present
   - The model file should be approximately 69MB

### Option 2: Docker Installation

1. **Build and run with Docker Compose**
   ```bash
   docker-compose up --build
   ```

2. **Access the application**
   - Open http://localhost:8008 in your browser

## How It Works

### 1. Image Processing
- Uploaded images are converted to FastAI format
- Resized to 224x224 pixels for model compatibility
- Normalized using ImageNet statistics

### 2. Deep Learning Analysis
- DenseNet169 model processes the image
- Outputs raw logits for all 7 classes
- Softmax function converts to probabilities
- Top 3 predictions are identified

### 3. Gemini AI Analysis
- Image is sent to Google Gemini Pro Vision
- AI provides medical context and insights
- Risk assessment and recommendations
- Warning signs and next steps

### 4. Result Compilation
- ML predictions and Gemini insights are combined
- Comprehensive analysis is presented to user
- All data is logged for debugging and monitoring

## Acknowledgments

- This project is based on the excellent work by [Ejazul Hassan](https://github.com/hassanejazul786/SkinCancerDetection-WebApp) 
- **FastAI Community**: For the deep learning framework
- **Google Gemini AI**: For advanced medical analysis capabilities
- **Medical Professionals**: For guidance on skin cancer detection
- **Open Source Community**: For various supporting libraries 


**Medical Disclaimer**: This application is designed for educational and research purposes only. It is not intended to replace professional medical advice, diagnosis, or treatment. Always seek the advice of qualified healthcare providers with questions about medical conditions.

**Research Use**: This tool may be useful for researchers studying computer-aided diagnosis and medical imaging analysis. Please ensure compliance with relevant institutional review board (IRB) requirements when using with human subjects.
