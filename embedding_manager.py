"""Embedding generation and management using Cohere."""
import numpy as np
from pathlib import Path
from typing import List, Tuple
import cohere

import config
from image_processor import base64_from_image


class EmbeddingManager:
    """Manages embeddings for images."""
    
    def __init__(self):
        """Initialize Cohere client."""
        self.client = cohere.ClientV2(api_key=config.COHERE_API_KEY)
        self.model = config.COHERE_MODEL
        self.embeddings = None
        self.image_paths = []
    
    def generate_image_embedding(self, img_path: str) -> np.ndarray:
        """Generate embedding for a single image.
        
        Args:
            img_path: Path to the image
            
        Returns:
            Numpy array with the embedding
        """
        img_b64 = base64_from_image(img_path)
        
        api_input_document = {
            "content": [
                {"type": "image", "image": img_b64},
            ]
        }
        
        api_response = self.client.embed(
            model=self.model,
            input_type="search_document",
            embedding_types=["float"],
            inputs=[api_input_document],
        )
        
        return np.asarray(api_response.embeddings.float[0])
    
    def generate_text_embedding(self, text: str) -> np.ndarray:
        """Generate embedding for text query.
        
        Args:
            text: Text to embed
            
        Returns:
            Numpy array with the embedding
        """
        api_response = self.client.embed(
            model=self.model,
            input_type="search_query",
            embedding_types=["float"],
            texts=[text],
        )
        
        return np.asarray(api_response.embeddings.float[0])
    
    def process_images(self, image_paths: List[Path]) -> None:
        """Process multiple images and store their embeddings.
        
        Args:
            image_paths: List of image paths to process
        """
        print(f"Processing {len(image_paths)} images...")
        
        embeddings_list = []
        self.image_paths = []
        
        for img_path in image_paths:
            print(f"  Processing: {img_path.name}")
            embedding = self.generate_image_embedding(str(img_path))
            embeddings_list.append(embedding)
            self.image_paths.append(str(img_path))
        
        self.embeddings = np.vstack(embeddings_list)
        print(f"\nEmbeddings shape: {self.embeddings.shape}")
    
    def save_embeddings(self, filepath: str = None) -> None:
        """Save embeddings and image paths to disk.
        
        Args:
            filepath: Path to save the embeddings
        """
        if filepath is None:
            filepath = config.EMBEDDINGS_FILE
        
        np.savez(
            filepath,
            embeddings=self.embeddings,
            image_paths=np.array(self.image_paths)
        )
        print(f"Embeddings saved to: {filepath}")
    
    def load_embeddings(self, filepath: str = None) -> bool:
        """Load embeddings and image paths from disk.
        
        Args:
            filepath: Path to load the embeddings from
            
        Returns:
            True if loaded successfully, False otherwise
        """
        if filepath is None:
            filepath = config.EMBEDDINGS_FILE
        
        try:
            data = np.load(filepath, allow_pickle=True)
            self.embeddings = data['embeddings']
            self.image_paths = data['image_paths'].tolist()
            print(f"Loaded {len(self.image_paths)} embeddings from: {filepath}")
            print(f"Embeddings shape: {self.embeddings.shape}")
            return True
        except FileNotFoundError:
            print(f"No embeddings file found at: {filepath}")
            return False
    
    def search(self, query: str) -> Tuple[str, float]:
        """Search for the most relevant image for a query.
        
        Args:
            query: Text query to search for
            
        Returns:
            Tuple of (image_path, confidence_score)
        """
        if self.embeddings is None or len(self.image_paths) == 0:
            raise ValueError("No embeddings loaded. Run process_images first.")
        
        # Generate query embedding
        query_emb = self.generate_text_embedding(query)
        
        # Compute cosine similarities
        cos_sim_scores = np.dot(query_emb, self.embeddings.T)
        
        # Get the most relevant image
        top_idx = np.argmax(cos_sim_scores)
        confidence_score = float(cos_sim_scores[top_idx])
        
        return self.image_paths[top_idx], confidence_score
