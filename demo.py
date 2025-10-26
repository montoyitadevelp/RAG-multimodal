"""Demo script showing the refactored system in action."""
from embedding_manager import EmbeddingManager
from llm_service import LLMService
from pathlib import Path


def demo():
    """Run a demo of the system."""
    print("="*70)
    print(" "*15 + "RAG MULTIMODAL - DEMO")
    print("="*70 + "\n")
    
    # Initialize
    print("📦 Initializing system...")
    embedding_manager = EmbeddingManager()
    llm_service = LLMService()
    
    # Load embeddings
    print("💾 Loading embeddings from disk...")
    if not embedding_manager.load_embeddings():
        print("❌ Please run 'python process_images.py' first!")
        return
    
    print(f"✅ Loaded {len(embedding_manager.image_paths)} images\n")
    
    # Sample questions
    questions = [
        "What is the net profit for Nike?",
        "What was Tesla's revenue growth?",
        "Show me Netflix's key metrics"
    ]
    
    for i, question in enumerate(questions, 1):
        print("="*70)
        print(f"Question {i}/{len(questions)}")
        print("="*70)
        print(f"\n📝 {question}\n")
        
        # Search
        img_path, confidence = embedding_manager.search(question)
        print(f"🔍 Most relevant: {Path(img_path).name} (confidence: {confidence:.4f})")
        
        # Answer
        print("🤖 Generating answer...\n")
        answer = llm_service.answer_question(question, img_path)
        
        print("💡 Answer:")
        print("-"*70)
        print(answer)
        print("-"*70 + "\n")
    
    print("="*70)
    print("✨ Demo completed successfully!")
    print("="*70)


if __name__ == "__main__":
    demo()
