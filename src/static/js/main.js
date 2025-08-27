/**
 * Main JavaScript for Skin Cancer Detection Web Application
 * 
 * This file handles all client-side functionality including:
 * - File upload and drag-and-drop functionality
 * - Form validation and submission
 * - UI interactions and animations
 * - Error handling and user feedback
 * 
 * Author: AI Assistant
 * Version: 2.0
 */

// Wait for DOM to be fully loaded before initializing
document.addEventListener('DOMContentLoaded', function() {
    console.log('Initializing Skin Cancer Detection Web Application...');

    // Initialize all functionality
    setupFileUpload();
    setupHealthTips();
    setupFormValidation();
    
    console.log('Application initialized successfully');
});

/**
 * File Upload Functionality
 * 
 * Handles:
 * - Drag and drop file uploads
 * - File type validation
 * - Upload progress indication
 * - Error handling and user feedback
 */
function setupFileUpload() {
    console.log('Setting up file upload functionality...');
    
    // Get DOM elements
    const fileInput = document.getElementById('customFile');
    const fileDropZone = document.getElementById('file-drop-zone');
    const uploadForm = document.getElementById('upload-file');
    const submitButton = document.querySelector('.upload-form .btn-primary');
    
    if (!fileInput || !fileDropZone || !uploadForm) {
        console.error('Required file upload elements not found');
        return;
    }
    
        // File input change handler
        fileInput.addEventListener('change', function(e) {
        handleFileSelection(e.target.files[0]);
    });
    
    // Drag and drop event handlers
    fileDropZone.addEventListener('dragover', function(e) {
        e.preventDefault();
        fileDropZone.classList.add('drag-over');
    });
    
    fileDropZone.addEventListener('dragleave', function(e) {
        e.preventDefault();
        fileDropZone.classList.remove('drag-over');
    });
    
    fileDropZone.addEventListener('drop', function(e) {
        e.preventDefault();
        fileDropZone.classList.remove('drag-over');
        
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            handleFileSelection(files[0]);
        }
    });
    
    // Click to upload functionality
    fileDropZone.addEventListener('click', function() {
        fileInput.click();
    });
    
    // Form submission handler
    uploadForm.addEventListener('submit', function(e) {
        e.preventDefault();
        handleFormSubmission();
    });
    
    console.log('File upload functionality setup complete');
}

/**
 * Handle file selection from input or drag-and-drop
 * 
 * @param {File} file - The selected file object
 */
function handleFileSelection(file) {
    console.log('File selected:', file.name);
    
    if (!file) {
        showError('No file selected');
        return;
    }

    // Validate file type
    if (!file.type.startsWith('image/')) {
        showError('Please select an image file (JPEG, PNG, etc.)');
        return;
    }

    // Validate file size (max 16MB)
    const maxSize = 16 * 1024 * 1024; // 16MB in bytes
    if (file.size > maxSize) {
        showError('File size too large. Please select an image under 16MB.');
        return;
    }

    // Display file preview
    displayFilePreview(file);
    
    // Enable submit button
    const submitButton = document.querySelector('.upload-form .btn-primary');
    if (submitButton) {
        submitButton.disabled = false;
        submitButton.textContent = 'Analyze Image';
    }
}

/**
 * Display a preview of the selected image file
 * 
 * @param {File} file - The image file to preview
 */
function displayFilePreview(file) {
    console.log('Displaying file preview for:', file.name);
    
        const reader = new FileReader();
    const previewContainer = document.getElementById('file-preview');
    
        reader.onload = function(e) {
        if (previewContainer) {
            previewContainer.innerHTML = `
                <div class="file-preview-content">
                    <img src="${e.target.result}" alt="Preview" class="preview-image">
                    <div class="file-info">
                        <span class="file-name">${file.name}</span>
                        <span class="file-size">${formatFileSize(file.size)}</span>
                    </div>
                </div>
            `;
            previewContainer.style.display = 'block';
        }
    };
    
        reader.readAsDataURL(file);
}

/**
 * Format file size in human-readable format
 * 
 * @param {number} bytes - File size in bytes
 * @returns {string} Formatted file size
 */
function formatFileSize(bytes) {
    if (bytes === 0) return '0 Bytes';
    
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
}

/**
 * Handle form submission for image analysis
 */
function handleFormSubmission() {
    console.log('Handling form submission...');
    
    const fileInput = document.getElementById('customFile');
    const submitButton = document.querySelector('.upload-form .btn-primary');
    
    if (!fileInput.files[0]) {
        showError('Please select an image file first');
        return;
    }
    
    // Show loading state
    if (submitButton) {
        submitButton.disabled = true;
        submitButton.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Analyzing...';
    }
    
    // Submit the form
    const uploadForm = document.getElementById('upload-file');
    uploadForm.submit();
}

/**
 * Health Tips Functionality
 * 
 * Handles:
 * - Loading health tips from the server
 * - Displaying tips in the UI
 * - Error handling for tip loading
 */
function setupHealthTips() {
    console.log('Setting up health tips functionality...');
    
    const tipsContainer = document.getElementById('health-tips');
    if (!tipsContainer) {
        console.log('Health tips container not found');
        return;
    }
    
    // Load tips from server
    loadHealthTips();
}

/**
 * Load health tips from the server
 */
function loadHealthTips() {
    console.log('Loading health tips...');
    
    const tipsContainer = document.getElementById('health-tips');
    const loadingElement = document.querySelector('.tips-loading');
    
    if (loadingElement) {
        loadingElement.style.display = 'block';
    }
    
    fetch('/health-tips')
        .then(response => response.json())
        .then(data => {
            if (data.success && data.tips) {
                displayHealthTips(data.tips);
            } else {
                throw new Error(data.error || 'Failed to load health tips');
            }
        })
        .catch(error => {
            console.error('Error loading health tips:', error);
            showHealthTipsError();
        })
        .finally(() => {
            if (loadingElement) {
                loadingElement.style.display = 'none';
            }
        });
}

/**
 * Display health tips in the UI
 * 
 * @param {Array} tips - Array of health tip strings
 */
function displayHealthTips(tips) {
    console.log('Displaying health tips:', tips.length);
    
    const tipsContainer = document.getElementById('health-tips');
    if (!tipsContainer) return;
    
    const tipsHTML = tips.map((tip, index) => `
        <div class="tip-item" data-tip-index="${index}">
                    <div class="tip-icon">
                        <i class="fas fa-lightbulb"></i>
                    </div>
            <div class="tip-content">
                <p>${tip}</p>
                </div>
        </div>
    `).join('');
    
    tipsContainer.innerHTML = tipsHTML;
    tipsContainer.style.display = 'block';
}

/**
 * Show error message when health tips fail to load
 */
function showHealthTipsError() {
    const tipsContainer = document.getElementById('health-tips');
    if (!tipsContainer) return;
    
    tipsContainer.innerHTML = `
        <div class="tips-error">
            <i class="fas fa-exclamation-triangle"></i>
            <p>Unable to load health tips at this time.</p>
            <button onclick="loadHealthTips()" class="btn btn-secondary">
                <i class="fas fa-redo"></i> Try Again
            </button>
        </div>
    `;
    tipsContainer.style.display = 'block';
}

/**
 * Form Validation Setup
 * 
 * Handles:
 * - Input validation
 * - Error message display
 * - Form submission prevention for invalid data
 */
function setupFormValidation() {
    console.log('Setting up form validation...');
    
    const uploadForm = document.getElementById('upload-file');
    if (!uploadForm) return;
    
    // Add validation event listeners
    uploadForm.addEventListener('input', validateForm);
    uploadForm.addEventListener('change', validateForm);
}

/**
 * Validate the upload form
 */
function validateForm() {
    const fileInput = document.getElementById('customFile');
    const submitButton = document.querySelector('.upload-form .btn-primary');
    
    if (!fileInput || !submitButton) return;
    
    const isValid = fileInput.files.length > 0;
    submitButton.disabled = !isValid;
    
    if (isValid) {
        submitButton.textContent = 'Analyze Image';
    } else {
        submitButton.textContent = 'Select Image First';
    }
}

/**
 * Show error message to the user
 * 
 * @param {string} message - Error message to display
 */
function showError(message) {
    console.error('Error:', message);
    
    // Create error notification
    const errorDiv = document.createElement('div');
    errorDiv.className = 'error-notification';
    errorDiv.innerHTML = `
        <i class="fas fa-exclamation-circle"></i>
        <span>${message}</span>
        <button onclick="this.parentElement.remove()" class="error-close">
            <i class="fas fa-times"></i>
        </button>
    `;
    
    // Add to page
    document.body.appendChild(errorDiv);
    
    // Auto-remove after 5 seconds
    setTimeout(() => {
        if (errorDiv.parentElement) {
            errorDiv.remove();
        }
    }, 5000);
}

/**
 * Show success message to the user
 * 
 * @param {string} message - Success message to display
 */
function showSuccess(message) {
    console.log('Success:', message);
    
    // Create success notification
    const successDiv = document.createElement('div');
    successDiv.className = 'success-notification';
    successDiv.innerHTML = `
        <i class="fas fa-check-circle"></i>
        <span>${message}</span>
        <button onclick="this.parentElement.remove()" class="success-close">
            <i class="fas fa-times"></i>
        </button>
    `;
    
    // Add to page
    document.body.appendChild(successDiv);
    
    // Auto-remove after 5 seconds
    setTimeout(() => {
        if (successDiv.parentElement) {
            successDiv.remove();
        }
    }, 5000);
}

/**
 * Utility function to check if element exists in DOM
 * 
 * @param {string} selector - CSS selector for the element
 * @returns {boolean} True if element exists, false otherwise
 */
function elementExists(selector) {
    return document.querySelector(selector) !== null;
}

/**
 * Utility function to safely get DOM element
 * 
 * @param {string} selector - CSS selector for the element
 * @returns {Element|null} DOM element or null if not found
 */
function getElement(selector) {
    return document.querySelector(selector);
}

/**
 * Utility function to safely get multiple DOM elements
 * 
 * @param {string} selector - CSS selector for the elements
 * @returns {NodeList} NodeList of matching elements
 */
function getElements(selector) {
    return document.querySelectorAll(selector);
}

// Export functions for global access (if needed)
window.SkinCancerDetection = {
    showError,
    showSuccess,
    loadHealthTips,
    elementExists,
    getElement,
    getElements
};
