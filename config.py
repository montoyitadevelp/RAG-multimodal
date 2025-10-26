"""Configuration settings for the application."""
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# API Keys
COHERE_API_KEY = os.getenv("COHERE_API_KEY")
GOOGLE_GEMINI_API_KEY = os.getenv("GOOGLE_GEMINI_API_KEY")

# Image settings
MAX_PIXELS = 1568 * 1568
IMG_FOLDER = "img"
MAX_IMG_SIZE = 800

# Model settings
COHERE_MODEL = os.getenv("COHERE_MODEL", "embed-v4.0")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash-exp")

# Storage
EMBEDDINGS_FILE = "embeddings.npz"
