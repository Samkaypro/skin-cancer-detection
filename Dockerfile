FROM python:3.9-slim

RUN apt update && \
    apt install -y python3-dev gcc g++ build-essential

WORKDIR /app

# Install pytorch cpu version
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install -r requirements.txt

# Copy configuration and source files
COPY config.py src/
COPY models/ models/
COPY src/ src/

EXPOSE 8008

# Start the server
CMD ["python", "src/app.py", "serve"]