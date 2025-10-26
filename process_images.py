"""Script to process images and generate embeddings once."""
import sys
from pathlib import Path

from image_processor import get_images_from_folder
from embedding_manager import EmbeddingManager
import config


def main():
    """Process all images in the img folder and save embeddings."""
    print("="*60)
    print("Processing Images and Generating Embeddings")
    print("="*60 + "\n")
    
    # Get all images from folder
    image_paths = get_images_from_folder(config.IMG_FOLDER)
    
    if not image_paths:
        print(f"No images found in '{config.IMG_FOLDER}' folder.")
        print("\nTo download sample images, you can:")
        print("1. Run the original multimodal.py script first")
        print("2. Or manually add images to the img/ folder")
        sys.exit(1)
    
    print(f"Found {len(image_paths)} images:")
    for img_path in image_paths:
        print(f"  - {img_path.name}")
    print()
    
    # Initialize embedding manager
    embedding_manager = EmbeddingManager()
    
    # Process all images
    embedding_manager.process_images(image_paths)
    
    # Save embeddings to disk
    embedding_manager.save_embeddings()
    
    print("\n" + "="*60)
    print("✅ Processing complete!")
    print("="*60)
    print("\nYou can now run 'python query.py' to ask questions.")


if __name__ == "__main__":
    main()
