"""Simple script to ask a single question (non-interactive)."""
import sys
from pathlib import Path

from embedding_manager import EmbeddingManager
from llm_service import LLMService


def ask_question(question: str):
    """Ask a single question and get an answer.
    
    Args:
        question: The question to ask
    """
    print("="*60)
    print("RAG Multimodal - Single Question")
    print("="*60 + "\n")
    
    # Initialize managers
    embedding_manager = EmbeddingManager()
    llm_service = LLMService()
    
    # Load embeddings
    if not embedding_manager.load_embeddings():
        print("\n❌ No embeddings found!")
        print("Please run 'python process_images.py' first.")
        sys.exit(1)
    
    # Search for relevant image
    print(f"\n📝 Question: {question}")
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


if __name__ == "__main__":
    if len(sys.argv) < 2:
        # Default question
        question = "What is the net profit for Nike?"
    else:
        # Question from command line
        question = " ".join(sys.argv[1:])
    
    ask_question(question)
