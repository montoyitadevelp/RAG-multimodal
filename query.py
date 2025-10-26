"""Interactive query script for asking questions."""
import sys
from pathlib import Path

from embedding_manager import EmbeddingManager
from llm_service import LLMService
import config


def main():
    """Run interactive query loop."""
    print("="*60)
    print("RAG Multimodal - Question Answering System")
    print("="*60 + "\n")
    
    # Initialize managers
    embedding_manager = EmbeddingManager()
    llm_service = LLMService()
    
    # Load embeddings from disk
    if not embedding_manager.load_embeddings():
        print("\n❌ No embeddings found!")
        print("Please run 'python process_images.py' first to process images.")
        sys.exit(1)
    
    print("\n" + "="*60)
    print("Ready to answer questions!")
    print("Type 'quit' or 'exit' to stop.")
    print("="*60 + "\n")
    
    # Interactive loop
    while True:
        # Get question from user
        question = input("\n📝 Your question: ").strip()
        
        if question.lower() in ['quit', 'exit', 'q']:
            print("\n👋 Goodbye!")
            break
        
        if not question:
            continue
        
        try:
            # Search for relevant image
            print("\n🔍 Searching for relevant image...")
            img_path, confidence = embedding_manager.search(question)
            
            print(f"✅ Most relevant image: {Path(img_path).name}")
            print(f"   Confidence score: {confidence:.4f}")
            
            # Generate answer
            print("\n🤖 Generating answer...")
            answer = llm_service.answer_question(question, img_path)
            
            print("\n" + "="*60)
            print("💡 Answer:")
            print("="*60)
            print(answer)
            print("="*60)
            
        except Exception as e:
            print(f"\n❌ Error: {e}")
            continue


if __name__ == "__main__":
    main()
