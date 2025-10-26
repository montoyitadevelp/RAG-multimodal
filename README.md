# RAG Multimodal

A powerful **Multimodal RAG (Retrieval-Augmented Generation)** system using **Cohere Embed v4.0** for efficient multimodal embeddings and **Google Gemini** for intelligent vision-language responses.

![Cohere Embed v4.0 Performance](assets/Embed-4_blog_Average-DNCG-score.png)

## 🎯 What is Multimodal RAG?

**Multimodal RAG** extends traditional RAG systems to work with **multiple modalities** (text, images, etc.). Instead of only searching through text documents, you can:

- 📊 **Search through financial charts and reports** using natural language queries
- 🖼️ **Find relevant images** based on textual descriptions
- 💬 **Get contextual answers** by combining visual and textual information
- 🔍 **Retrieve information** from images that would be hard to extract with OCR alone

### Benefits of Multimodal RAG

✅ **Visual Understanding** - Extract insights from charts, graphs, and diagrams  
✅ **Reduced Hallucination** - LLM answers are grounded in actual image content  
✅ **Efficient Information Retrieval** - Find relevant visuals in large image databases  
✅ **Better Context** - Combine visual and textual information for richer responses  
✅ **Cost-Effective** - Process images once, query unlimited times  

## 🚀 Why Cohere Embed v4.0?

We use **Cohere's Embed v4.0** model for multimodal embeddings because:

### 1. **Cost-Effective** 💰
- **~10x cheaper** than competing multimodal embedding models
- Pay only once to process images, then query unlimited times for free
- Significantly lower cost per embedding compared to alternatives

### 2. **High Performance** 🏆
- State-of-the-art accuracy on multimodal retrieval benchmarks
- Excellent at understanding both images and text queries
- Superior performance on financial documents, charts, and reports

### 3. **Efficiency** ⚡
- Fast embedding generation
- Compact 1536-dimensional vectors
- Optimized for production use

### 4. **Versatile** 🎨
- Handles various image types: charts, diagrams, photos, documents
- Works seamlessly with text queries
- Single model for both text and image embeddings

### 5. **Production-Ready** 🔧
- Reliable API with high availability
- Excellent documentation and support
- Easy integration with existing workflows

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                  MULTIMODAL RAG PIPELINE                 │
└─────────────────────────────────────────────────────────┘

1️⃣  OFFLINE PROCESSING (Once)
    ┌──────────┐    ┌──────────────────┐    ┌──────────┐
    │  Images  │───▶│ Cohere Embed v4  │───▶│ embeddings│
    │  (img/)  │    │  (Multimodal)    │    │   .npz    │
    └──────────┘    └──────────────────┘    └──────────┘

2️⃣  QUERY TIME (Fast)
    ┌──────────┐    ┌──────────────────┐    ┌──────────┐
    │   Query  │───▶│ Cohere Embed v4  │───▶│ Cosine   │
    │  "What   │    │  (Text)          │    │Similarity│
    │is Nike's │    └──────────────────┘    └────┬─────┘
    │ profit?" │                                  │
    └──────────┘                                  ▼
                                           ┌──────────────┐
    ┌──────────┐    ┌──────────────────┐  │ Most Relevant│
    │  Answer  │◀───│ Google Gemini    │◀─│    Image     │
    │          │    │ (Vision-LLM)     │  └──────────────┘
    └──────────┘    └──────────────────┘
```

## 🚀 Quick Start

### 1. Configure Environment

Create a `.env` file:

```env
# API Keys
COHERE_API_KEY=your_cohere_api_key_here
GOOGLE_GEMINI_API_KEY=your_google_gemini_api_key_here

# Model Configuration (Optional)
COHERE_MODEL=embed-v4.0
GEMINI_MODEL=gemini-2.0-flash-exp
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Process Images (One Time)

```bash
python process_images.py
```

This script:
- Reads all images from `img/` folder
- Generates multimodal embeddings using Cohere Embed v4.0
- Saves embeddings to `embeddings.npz` for fast querying

**Output:**
```
============================================================
Processing Images and Generating Embeddings
============================================================

Found 6 images:
  - nike.png
  - tesla.png
  - netflix.png
  ...

Processing 6 images...
Embeddings shape: (6, 1536)
Embeddings saved to: embeddings.npz

✅ Processing complete!
============================================================
```

### 4. Ask Questions

#### Option A: Single Question

```bash
python ask.py "What is the net profit for Nike?"
```

#### Option B: Interactive Mode

```bash
python query.py
```

Interactive mode allows multiple questions in one session:
```
📝 Your question: What is Nike's profit?
✅ Most relevant image: nike.png
💡 Answer: For Nike's Q3 FY25, the net profit is $0.8 billion...

📝 Your question: What was Tesla's revenue growth?
✅ Most relevant image: tesla.png
💡 Answer: Tesla's revenue growth was 9% year-over-year...

📝 Your question: quit
👋 Goodbye!
```

#### Option C: Demo

```bash
python demo.py
```

Runs automated demo with sample questions.

## 📁 Project Structure

```
RAG-multimodal/
├── config.py              # Configuration (API keys, models)
├── image_processor.py     # Image processing utilities
├── embedding_manager.py   # Embedding generation & search (Cohere)
├── llm_service.py         # LLM service (Google Gemini)
├── process_images.py      # Process images once
├── ask.py                 # Single question script
├── query.py               # Interactive query mode
├── demo.py                # Automated demo
├── img/                   # Image storage
└── embeddings.npz         # Generated embeddings (gitignored)
```

## 🔧 How It Works

### Step 1: Offline Processing (One Time)
1. Images are loaded from the `img/` folder
2. Each image is converted to base64 and resized if needed
3. Cohere Embed v4.0 generates a 1536-dim embedding per image
4. Embeddings are saved to `embeddings.npz` for reuse

### Step 2: Query Processing (Fast)
1. User asks a question in natural language
2. Cohere Embed v4.0 generates an embedding for the query
3. Cosine similarity finds the most relevant image
4. Google Gemini analyzes the image and generates an answer

### Why This is Fast ⚡
- **Images processed once** - No re-processing on each query
- **Embeddings cached on disk** - Instant loading (~1 second)
- **Vector search** - Fast cosine similarity (~0.5 seconds)
- **Only LLM call per query** - Total response time: 3-6 seconds

## 💡 Use Cases

- 📊 **Financial Analysis** - Query earnings reports, charts, and statements
- 📈 **Business Intelligence** - Search through data visualizations
- 🏥 **Medical Imaging** - Find relevant medical images and reports
- �️ **E-commerce** - Visual product search and recommendations
- 📚 **Document Analysis** - Extract information from scanned documents
- 🎓 **Education** - Search through diagrams, infographics, and slides

## 🆚 Comparison: Traditional RAG vs Multimodal RAG

| Feature | Traditional RAG | Multimodal RAG |
|---------|----------------|----------------|
| Input Types | Text only | Text + Images |
| Use Cases | Documents, articles | Charts, diagrams, photos |
| Information Density | Limited to text | Visual + textual |
| Financial Reports | Text extraction only | Full chart understanding |
| Setup Complexity | Simple | Moderate |
| Accuracy on Visuals | Low | High |

## 📊 Performance Metrics

- **Embedding Generation**: ~5 seconds per image
- **Embedding Loading**: ~1 second
- **Search Time**: ~0.5 seconds
- **LLM Response**: ~2-5 seconds
- **Total Query Time**: ~3-6 seconds

## 🔑 API Keys

Get your API keys:
- **Cohere**: [https://dashboard.cohere.com/](https://dashboard.cohere.com/)
- **Google Gemini**: [https://ai.google.dev/](https://ai.google.dev/)

## 📚 Documentation

- **[GUIA_RAPIDA.md](GUIA_RAPIDA.md)** - Complete guide in Spanish
- **[README_REFACTORED.md](README_REFACTORED.md)** - Technical documentation

## 🛠️ Tech Stack

- **Cohere Embed v4.0** - Multimodal embeddings (most cost-effective)
- **Google Gemini** - Vision-language model
- **NumPy** - Vector operations and similarity search
- **Pillow (PIL)** - Image processing
- **Python-dotenv** - Environment management

## ⚙️ Advanced Configuration

You can override default models in `.env`:

```env
# Use different models
COHERE_MODEL=embed-v4.0
GEMINI_MODEL=gemini-2.0-flash-exp

# Image settings (optional)
MAX_PIXELS=2457344
IMG_FOLDER=img
```

## 🤝 Contributing

Feel free to:
- Add new image processing features
- Improve embedding strategies
- Add support for more LLM providers
- Enhance the search algorithm

## 📄 License

MIT License

---

**Built with ❤️ using Cohere Embed v4.0 and Google Gemini**

*Efficient, cost-effective, and powerful multimodal RAG for everyone.*
