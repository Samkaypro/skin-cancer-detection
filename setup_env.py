#!/usr/bin/env python3
"""
Environment Setup Script for Skin Cancer Detection Web Application

This script automates the setup of environment variables by:
1. Generating a secure secret key
2. Copying env.example to .env
3. Prompting for required values
4. Validating the configuration

Usage: python setup_env.py
"""

import os
import secrets
import string
from pathlib import Path


def generate_secret_key(length=32):
    """Generate a secure random secret key."""
    alphabet = string.ascii_letters + string.digits + string.punctuation
    return ''.join(secrets.choice(alphabet) for _ in range(length))


def copy_env_example():
    """Copy env.example to .env if it doesn't exist."""
    if os.path.exists('.env'):
        print("✓ .env file already exists")
        return True
    
    if not os.path.exists('env.example'):
        print("❌ env.example file not found!")
        print("Please ensure env.example exists in the current directory.")
        return False
    
    try:
        with open('env.example', 'r') as src, open('.env', 'w') as dst:
            dst.write(src.read())
        print("✓ Created .env file from env.example")
        return True
    except Exception as e:
        print(f"❌ Error copying env.example: {e}")
        return False


def update_env_file(key, value):
    """Update a specific key in the .env file."""
    try:
        with open('.env', 'r') as f:
            lines = f.readlines()
        
        with open('.env', 'w') as f:
            for line in lines:
                if line.startswith(f'{key}='):
                    f.write(f'{key}={value}\n')
                else:
                    f.write(line)
        return True
    except Exception as e:
        print(f"❌ Error updating .env file: {e}")
        return False


def get_user_input(prompt, default=None, required=True):
    """Get user input with validation."""
    while True:
        if default:
            user_input = input(f"{prompt} (default: {default}): ").strip()
            if not user_input:
                user_input = default
        else:
            user_input = input(f"{prompt}: ").strip()
        
        if required and not user_input:
            print("❌ This field is required!")
            continue
        
        return user_input


def main():
    """Main setup function."""
    print("=" * 60)
    print("SKIN CANCER DETECTION WEB APP - ENVIRONMENT SETUP")
    print("=" * 60)
    print()
    
    # Step 1: Copy env.example to .env
    if not copy_env_example():
        return
    
    # Step 2: Generate secret key
    secret_key = generate_secret_key()
    print(f"✓ Generated secure secret key: {secret_key[:16]}...")
    
    # Step 3: Get Gemini API key
    print("\n" + "=" * 40)
    print("REQUIRED CONFIGURATION")
    print("=" * 40)
    
    print("\n🔑 GEMINI AI API KEY")
    print("Get your API key from: https://makersuite.google.com/app/apikey")
    gemini_key = get_user_input("Enter your Gemini AI API key")
    
    # Step 4: Update .env file
    print("\n📝 Updating .env file...")
    
    if update_env_file('SECRET_KEY', secret_key):
        print("✓ Updated SECRET_KEY")
    
    if update_env_file('GEMINI_API_KEY', gemini_key):
        print("✓ Updated GEMINI_API_KEY")
    
    # Step 5: Optional configuration
    print("\n" + "=" * 40)
    print("OPTIONAL CONFIGURATION")
    print("=" * 40)
    
    flask_env = get_user_input("Flask environment", "development", required=False)
    flask_debug = get_user_input("Enable Flask debug mode (1=yes, 0=no)", "1", required=False)
    port = get_user_input("Server port", "8008", required=False)
    host = get_user_input("Server host", "0.0.0.0", required=False)
    
    # Update optional values
    update_env_file('FLASK_ENV', flask_env)
    update_env_file('FLASK_DEBUG', flask_debug)
    update_env_file('PORT', port)
    update_env_file('HOST', host)
    
    # Step 6: Validation
    print("\n" + "=" * 40)
    print("VALIDATION")
    print("=" * 40)
    
    # Check if required files exist
    if os.path.exists('.env'):
        print("✓ .env file created successfully")
    
    if os.path.exists('src/app.py'):
        print("✓ Application file found")
    
    if os.path.exists('models/model_best.pth'):
        print("✓ Model file found")
    else:
        print("⚠️  Model file not found at models/model_best.pth")
        print("   Make sure to download the model file before running the app")
    
    # Step 7: Next steps
    print("\n" + "=" * 40)
    print("NEXT STEPS")
    print("=" * 40)
    
    print("1. ✅ Environment variables configured")
    print("2. 🚀 Start the application:")
    print("   python src/app.py")
    print("3. 🌐 Open http://localhost:8008 in your browser")
    print("4. 📖 Check README.md for detailed usage instructions")
    
    print("\n" + "=" * 60)
    print("SETUP COMPLETE! 🎉")
    print("=" * 60)


if __name__ == "__main__":
    main() 