# Use the official Python 3.10 image
FROM python:3.10-slim

# Set the working directory
WORKDIR /app

# Copy the requirements file into the container
COPY requirements.txt .

# Install the required packages
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code
COPY . .

# Expose the port the app runs on (Render and HF Spaces both use 7860 or PORT env var usually)
# We will use 7860 for Hugging Face Spaces compatibility, and we can configure Render to use it too.
EXPOSE 7860

# Command to run the application
CMD ["uvicorn", "realtime_book_api:app", "--host", "0.0.0.0", "--port", "7860"]
