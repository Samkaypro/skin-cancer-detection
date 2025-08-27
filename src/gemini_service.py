"""
Gemini AI Service for Skin Cancer Detection

This module provides integration with Google's Gemini AI service to enhance
the skin cancer detection application with:

1. Advanced visual analysis of skin lesions
2. Medical context and risk assessment
3. Professional medical recommendations
4. Health tips and prevention advice

The service uses the Gemini Pro Vision model to analyze uploaded images
and provide medical insights that complement the ML model predictions.

Author: AI Assistant
Version: 2.0
"""

import os
import json
import re
import logging
import google.generativeai as genai
from PIL import Image
from typing import Dict, List, Optional
from fastai.vision import open_image

# Configure logging for debugging
logger = logging.getLogger(__name__)

class GeminiService:
    """
    Service class for interacting with Google Gemini AI.
    
    This class handles:
    - Image analysis using Gemini Pro Vision
    - Medical insights generation
    - Health tips and recommendations
    - Error handling and fallback responses
    
    The service enhances the ML model predictions by providing
    human-like medical analysis and context.
    """
    
    def __init__(self):
        """
        Initialize the Gemini AI service.
        
        Sets up the API key and configures the Gemini model.
        Falls back to a mock service if API key is not available.
        """
        try:
            # Get API key from environment or config
            api_key = os.getenv('GEMINI_API_KEY')
            
            # Configure Gemini AI
            genai.configure(api_key=api_key)
            
            # Initialize the Gemini Pro Vision model
            self.model = genai.GenerativeModel('gemini-pro-vision')
            
            logger.info("Gemini AI service initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize Gemini AI service: {e}")
            # Fallback to mock service for development
            self.model = None
    
    def _convert_fastai_to_pil(self, fastai_image) -> Image.Image:
        """
        Convert FastAI image format to PIL Image for Gemini AI.
        
        Args:
            fastai_image: FastAI image object
            
        Returns:
            PIL.Image: Converted PIL image object
            
        Raises:
            Exception: If conversion fails
        """
        try:
            # Convert FastAI image to PIL format
            pil_image = fastai_image.to_pil()
            return pil_image
        except Exception as e:
            logger.error(f"Error converting FastAI image to PIL: {e}")
            # Fallback: try to get the underlying data
            try:
                pil_image = Image.fromarray(fastai_image.data)
                return pil_image
            except Exception as e2:
                logger.error(f"Fallback conversion also failed: {e2}")
                raise
    
    def analyze_skin_lesion(self, image_data, prediction_class: str, confidence: float) -> Dict:
        """
        Analyze a skin lesion image using Gemini AI.
        
        This method:
        1. Converts the image to PIL format
        2. Sends it to Gemini AI with medical analysis prompt
        3. Parses the response for structured medical insights
        4. Provides fallback responses if parsing fails
        
        Args:
            image_data: FastAI image object
            prediction_class (str): ML model's predicted cancer type
            confidence (float): ML model's confidence score (0-1)
            
        Returns:
            Dict: Structured medical analysis including:
                - visual_analysis: Description of what's seen
                - cancer_type_assessment: Analysis of cancer type
                - risk_assessment: Risk level and explanation
                - medical_context: Medical background information
                - recommendations: Next steps and advice
                - warning_signs: Concerning features to watch for
                - gemini_confidence: AI's confidence in analysis (1-10)
        """
        try:
            # Convert FastAI image to PIL for Gemini
            pil_image = self._convert_fastai_to_pil(image_data)
            
            # Create analysis prompt
            prompt = self._create_analysis_prompt(prediction_class, confidence)
            
            # Get response from Gemini AI
            response = self.model.generate_content([prompt, pil_image])
            
            # Parse the response
            analysis = self._parse_gemini_response(response.text, prediction_class, confidence)
            
            logger.info("Gemini AI analysis completed successfully" + response.text)
            return analysis
            
        except Exception as e:
            logger.error(f"Error in Gemini AI analysis: {e}")
            # Return fallback response
            return self._get_fallback_response(prediction_class, confidence)
    
    def _create_analysis_prompt(self, prediction_class: str, confidence: float) -> str:
        """
        Create a structured prompt for Gemini AI medical analysis.
        
        The prompt guides the AI to provide structured medical insights
        in a consistent format that can be parsed programmatically.
        
        Args:
            prediction_class (str): ML model's predicted cancer type
            confidence (float): ML model's confidence score
            
        Returns:
            str: Formatted prompt for Gemini AI
        """
        prompt = f"""
        You are a medical AI assistant specializing in dermatology. Analyze this skin lesion image and provide your response in the following JSON format:
        
        {{
            "visual_analysis": "Describe what you see in the image (color, shape, texture, borders, etc.)",
            "cancer_type_assessment": "Analyze the likelihood of {prediction_class} based on visual features. ML confidence: {confidence:.2f}",
            "risk_assessment": {{
                "level": "Low/Medium/High",
                "explanation": "Explain why this risk level was assigned"
            }},
            "medical_context": "Provide relevant medical background about this type of lesion",
            "recommendations": "What should the person do next? Include urgency and specialist recommendations",
            "warning_signs": "List any concerning features that require immediate attention",
            "confidence_score": {{
                "score": "1-10 rating of your confidence in this analysis",
                "explanation": "Why you assigned this confidence level"
            }}
        }}
        
        Focus on providing accurate, helpful medical information. If you cannot analyze the image properly, indicate this in your response.
        """
        return prompt
    
    def _parse_gemini_response(self, response_text: str, prediction_class: str, confidence: float) -> Dict:
        """
        Parse Gemini AI response into structured medical analysis.
        
        This method attempts to extract structured data from the AI response
        and falls back to text parsing if JSON parsing fails.
        
        Args:
            response_text (str): Raw response from Gemini AI
            prediction_class (str): ML model's predicted cancer type
            confidence (float): ML model's confidence score
            
        Returns:
            Dict: Parsed medical analysis data
        """
        try:
            # Try to extract JSON from the response
            # Look for JSON content between triple backticks or curly braces
            json_match = re.search(r'```json\s*(\{.*?\})\s*```', response_text, re.DOTALL)
            if json_match:
                json_content = json_match.group(1)
            else:
                # Look for JSON content between curly braces
                json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
                if json_match:
                    json_content = json_match.group(0)
                else:
                    raise ValueError("No JSON content found in response")
            
            # Clean the JSON content
            cleaned_response = json_content.strip()
            
            # Parse JSON
            analysis_data = json.loads(cleaned_response)
            
            # Extract confidence score
            gemini_confidence = 5  # Default confidence
            if 'confidence_score' in analysis_data and 'score' in analysis_data['confidence_score']:
                try:
                    gemini_confidence = int(analysis_data['confidence_score']['score'])
                    # Ensure confidence is between 1-10
                    gemini_confidence = max(1, min(10, gemini_confidence))
                except (ValueError, TypeError):
                    gemini_confidence = 5
            
            # Build the analysis result
            analysis = {
                'visual_analysis': analysis_data.get('visual_analysis', ''),
                'cancer_type_assessment': analysis_data.get('cancer_type_assessment', ''),
                'risk_assessment': analysis_data.get('risk_assessment', {}),
                'medical_context': analysis_data.get('medical_context', ''),
                'recommendations': analysis_data.get('recommendations', ''),
                'warning_signs': analysis_data.get('warning_signs', ''),
                'gemini_confidence': gemini_confidence,
                'confidence_score': analysis_data.get('confidence_score', {})
            }
            
            logger.info(f"Successfully parsed Gemini JSON response with confidence: {analysis['gemini_confidence']}/10")
            return analysis
            
        except json.JSONDecodeError as e:
            logger.error(f"Error parsing Gemini response as JSON: {e}")
            logger.error(f"Raw response: {response_text[:200]}...")
            # Fall back to text parsing
            return self._parse_text_fallback(response_text, prediction_class, confidence)
        except Exception as e:
            logger.error(f"Error parsing Gemini response: {e}")
            # Fall back to text parsing
            return self._parse_text_fallback(response_text, prediction_class, confidence)
    
    def _parse_text_fallback(self, response_text: str, prediction_class: str, confidence: float) -> Dict:
        """
        Fallback text parsing when JSON parsing fails.
        
        This method attempts to extract useful information from unstructured
        text responses by looking for key phrases and sections.
        
        Args:
            response_text (str): Raw text response from Gemini AI
            prediction_class (str): ML model's predicted cancer type
            confidence (float): ML model's confidence score
            
        Returns:
            Dict: Parsed medical analysis data
        """
        # Split response into sections
        sections = response_text.split('\n\n')
        
        analysis = {
            'visual_analysis': '',
            'cancer_type_assessment': '',
            'risk_assessment': {'level': 'Unknown', 'explanation': ''},
            'medical_context': '',
            'recommendations': '',
            'warning_signs': '',
            'gemini_confidence': 5,
            'confidence_score': {'score': '5', 'explanation': 'Text parsing fallback'}
        }
        
        # Parse each section
        for section in sections:
            section_lower = section.lower()
            if 'visual' in section_lower or 'appearance' in section_lower:
                analysis['visual_analysis'] = section.strip()
            elif 'cancer type' in section_lower or 'type assessment' in section_lower:
                analysis['cancer_type_assessment'] = section.strip()
            elif 'risk' in section_lower:
                # Extract risk level
                if 'high' in section_lower:
                    risk_level = 'High'
                elif 'medium' in section_lower:
                    risk_level = 'Medium'
                elif 'low' in section_lower:
                    risk_level = 'Low'
                else:
                    risk_level = 'Unknown'
                analysis['risk_assessment'] = {'level': risk_level, 'explanation': section.strip()}
            elif 'medical' in section_lower or 'context' in section_lower:
                analysis['medical_context'] = section.strip()
            elif 'recommend' in section_lower or 'next' in section_lower:
                analysis['recommendations'] = section.strip()
            elif 'warning' in section_lower or 'concerning' in section_lower:
                analysis['warning_signs'] = section.strip()
            elif 'confidence' in section_lower:
                # Try to extract confidence score
                confidence_match = re.search(r'(\d+)/10|confidence.*?(\d+)', section_lower)
                if confidence_match:
                    score = confidence_match.group(1) or confidence_match.group(2)
                    try:
                        analysis['gemini_confidence'] = int(score)
                    except ValueError:
                        pass
        
        logger.info(f"Used text fallback parsing with confidence: {analysis['gemini_confidence']}/10")
        return analysis
    
    def _get_fallback_response(self, prediction_class: str, confidence: float) -> Dict:
        """
        Provide fallback response when Gemini AI analysis fails.
        
        This method ensures users always get some medical guidance
        even when the AI service is unavailable.
        
        Args:
            prediction_class (str): ML model's predicted cancer type
            confidence (float): ML model's confidence score
            
        Returns:
            Dict: Basic medical guidance and recommendations
        """
        return {
            'visual_analysis': 'Unable to perform visual analysis at this time.',
            'cancer_type_assessment': f'ML model predicts {prediction_class} with {confidence:.1%} confidence.',
            'risk_assessment': {
                'level': 'Unknown',
                'explanation': 'Risk assessment unavailable. Please consult a healthcare professional.'
            },
            'medical_context': 'Medical analysis service temporarily unavailable.',
            'recommendations': 'Consult with a dermatologist for professional medical evaluation.',
            'warning_signs': 'Seek immediate medical attention if you notice rapid changes, bleeding, or pain.',
            'gemini_confidence': 1,
            'confidence_score': {
                'score': '1',
                'explanation': 'Fallback response due to service unavailability'
            }
        }
    
    def get_health_tips(self) -> List[str]:
        """
        Get general health tips for skin cancer prevention.
        
        This method provides:
        1. Prevention strategies
        2. Early detection guidelines
        3. Lifestyle recommendations
        4. Professional consultation advice
        
        Returns:
            List[str]: List of health tips and recommendations
        """
        try:
            # Try to get tips from Gemini AI
            if self.model:
                prompt = """
                Provide 5 practical health tips for skin cancer prevention and early detection.
                Focus on practical advice that people can follow daily.
                Format as a simple list with clear, actionable items.
                """
                
                response = self.model.generate_content(prompt)
                # Parse response into tips
                tips = [tip.strip() for tip in response.text.split('\n') if tip.strip()]
                return tips[:5]  # Return first 5 tips
        except Exception as e:
            logger.error(f"Error getting health tips: {e}")
        
        # Fallback tips if Gemini AI is unavailable
        return [
            "Use broad-spectrum sunscreen (SPF 30+) daily, even on cloudy days.",
            "Avoid tanning beds and excessive sun exposure, especially between 10 AM and 4 PM.",
            "Perform monthly self-examinations of your skin, looking for new or changing moles.",
            "Schedule annual skin checks with a dermatologist, especially if you have risk factors.",
            "Be aware of the ABCDE rule: Asymmetry, Border irregularity, Color variation, Diameter >6mm, Evolution over time."
        ] 