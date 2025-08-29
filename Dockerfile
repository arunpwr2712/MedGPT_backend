# Use an official Python base image
FROM python:3.11

# Upgrade pip and system packages to reduce vulnerabilities
RUN apt-get update && apt-get upgrade -y && pip install --upgrade pip

# Set the working directory inside the container
WORKDIR /app

# Copy all project files into the container
COPY . /app

# (Optional) Install system dependencies if needed
# RUN apt-get update && apt-get install -y build-essential

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy FAISS index files into the image
COPY medgpt_faiss_index/index.faiss /app/medgpt_faiss_index/index.faiss
COPY medgpt_faiss_index/index.pkl /app/medgpt_faiss_index/index.pkl

# Expose the port your app runs on (e.g., FastAPI default is 8000)
EXPOSE 8000

# Command to run your app (adjust as needed)
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]