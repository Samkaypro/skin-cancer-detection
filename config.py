"""
Configuration management for the Skin Cancer Detection Web Application.

This module provides centralized configuration management using environment variables.
It loads configuration from a .env file and provides easy access to all settings.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class Config:
    """
    Configuration class for the Skin Cancer Detection Web Application.
    
    This class loads all configuration values from environment variables
    and provides them as class attributes for easy access throughout the application.
    """
    
    # =============================================================================
    # REQUIRED CONFIGURATION
    # =============================================================================
    
    # Google Gemini AI API key for enhanced medical analysis
    GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')
    
    # Secret key for Flask sessions and CSRF protection
    SECRET_KEY = os.getenv('SECRET_KEY')
    
    # =============================================================================
    # OPTIONAL CONFIGURATION
    # =============================================================================
    
    # Flask environment: 'development' or 'production'
    FLASK_ENV = os.getenv('FLASK_ENV', 'development')
    
    # Enable Flask debug mode
    FLASK_DEBUG = os.getenv('FLASK_DEBUG', '1').lower() in ('1', 'true', 'yes')
    
    # Server port
    PORT = int(os.getenv('PORT', 8008))
    
    # Host address
    HOST = os.getenv('HOST', '0.0.0.0')
    
    # =============================================================================
    # VALIDATION METHODS
    # =============================================================================
    
    @classmethod
    def validate_config(cls) -> bool:
        """
        Validate that all required configuration variables are set.
        
        Returns:
            bool: True if all required variables are set, False otherwise
        """
        required_vars = ['GEMINI_API_KEY', 'SECRET_KEY']
        missing_vars = []
        
        for var in required_vars:
            if not getattr(cls, var):
                missing_vars.append(var)
        
        if missing_vars:
            print(f"ERROR: Missing required environment variables: {', '.join(missing_vars)}")
            return False
        
        return True
    
    @classmethod
    def print_config_summary(cls) -> None:
        """
        Print a summary of the current configuration.
        """
        print("=" * 60)
        print("SKIN CANCER DETECTION WEB APP - CONFIGURATION SUMMARY")
        print("=" * 60)
        
        print(f"Flask Environment: {cls.FLASK_ENV}")
        print(f"Debug Mode: {'Enabled' if cls.FLASK_DEBUG else 'Disabled'}")
        print(f"Server Host: {cls.HOST}")
        print(f"Server Port: {cls.PORT}")
        print(f"Gemini API Key: {'Set' if cls.GEMINI_API_KEY else 'Missing'}")
        print(f"Secret Key: {'Set' if cls.SECRET_KEY else 'Missing'}")
        
        print("=" * 60)
        
        if not cls.validate_config():
            print("WARNING: Configuration validation failed!")
            print("Please check your .env file and ensure all required variables are set.")
        else:
            print("Configuration validation passed!")
        
        print("=" * 60) 