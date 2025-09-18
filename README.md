RAG Chat — Render-ready
=======================

This project is prepared to deploy on Render (free tier).

Key points:
- Uses sentence-transformers (all-MiniLM-L6-v2) for embeddings and ChromaDB for vector storage.
- Generation prefers llama-cpp (GGUF) if you upload a GGUF model and set GGUF_PATH env var on Render.
- Otherwise falls back to a Hugging Face generation model (set MODEL_NAME env var).

Deploy on Render (quick):
1. Create a new Web Service on Render -> Connect to GitHub repo or upload this project.
2. In the service settings -> Environment -> Add variables:
   - DEBUG=1 (for testing)
   - GGUF_PATH=/opt/render/project/data/your_model.gguf  (optional)
   - MODEL_NAME=google/flan-t5-small (optional fallback)
3. Ensure buildCommand is `pip install -r requirements.txt` and start command is `gunicorn rag_django.wsgi:application --log-file -`
4. Deploy. First run may download models if not present.

Notes:
- If you want to use a GGUF file, upload it to the Render service's disk area (the render.yaml in this project reserves a 5GB disk at /opt/render/project/data).
- Using GGUF + llama-cpp avoids large HF downloads and gives better latency if the model fits in memory.
