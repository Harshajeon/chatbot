import os, uuid
from django.shortcuts import render
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from .models import Document
from .serializers import DocumentSerializer
from . import utils
_MODEL = None
_EMBEDDER = None
_CHROMA = None
def get_embedder():
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = utils.get_embedding_model()
    return _EMBEDDER
def get_chroma():
    global _CHROMA
    if _CHROMA is None:
        _CHROMA = utils.get_chroma_client_and_collection()
    return _CHROMA
def get_generation_model():
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    gguf = os.environ.get('GGUF_PATH')
    if gguf:
        try:
            from llama_cpp import Llama
            _MODEL = Llama(model_path=gguf)
            return _MODEL
        except Exception:
            _MODEL = None
    model_name = os.environ.get('MODEL_NAME', 'google/flan-t5-small')
    try:
        from transformers import pipeline
        _MODEL = pipeline('text2text-generation', model=model_name, tokenizer=model_name)
    except Exception:
        _MODEL = None
    return _MODEL
def index(request):
    return render(request, 'index.html', {})
class UploadView(APIView):
    def post(self, request, format=None):
        f = request.FILES.get('file')
        if not f:
            return Response({'error': 'No file uploaded'}, status=status.HTTP_400_BAD_REQUEST)
        doc = Document.objects.create(file=f, original_name=getattr(f, 'name', None))
        doc_path = doc.file.path
        text = utils.extract_text_from_file(doc_path)
        chunks = utils.chunk_text(text)
        if chunks:
            embedder = get_embedder()
            embeddings = utils.embed_texts(chunks, embedder=embedder)
            client, coll = get_chroma()
            ids = [str(uuid.uuid4()) for _ in chunks]
            metas = [{'doc_id': doc.id, 'source': doc.original_name or doc.file.name, 'chunk_index': i} for i in range(len(chunks))]
            coll.add(ids=ids, metadatas=metas, documents=chunks, embeddings=embeddings)
            client.persist()
        serializer = DocumentSerializer(doc)
        return Response(serializer.data)
class ChatView(APIView):
    def post(self, request, format=None):
        question = request.data.get('question')
        mode = request.data.get('mode', '').lower()
        if not question:
            return Response({'error': 'Missing question'}, status=status.HTTP_400_BAD_REQUEST)
        embedder = get_embedder()
        gen = get_generation_model()
        try:
            q_emb = embedder.encode([question], show_progress_bar=False, convert_to_numpy=True).tolist()[0]
        except Exception as e:
            return Response({'error': f'Embedding error: {e}'}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
        context = ''
        sources = []
        if mode != 'general':
            try:
                client, coll = get_chroma()
                result = coll.query(query_embeddings=[q_emb], n_results=3)
                docs = []
                metas = []
                for docs_list in result.get('documents', []):
                    docs.extend(docs_list)
                for metas_list in result.get('metadatas', []):
                    metas.extend(metas_list)
                if docs:
                    context = '\n\n---\n\n'.join(docs[:3])
                    sources = metas[:3]
            except Exception:
                context = ''
        answer = generate_answer(question, context, gen)
        return Response({'answer': answer, 'context': context, 'sources': sources})
def generate_answer(question, context, gen):
    if gen is None:
        return 'Model not available on server.'
    # llama-cpp
    try:
        from llama_cpp import Llama
        if isinstance(gen, Llama):
            prompt = f"Context:\n{context}\n\nQuestion: {question}\nAnswer:" if context else f"Question: {question}\nAnswer:"
            try:
                out = gen.create(prompt=prompt, max_tokens=256)
                return out.get('choices', [{}])[0].get('text','').strip()
            except Exception as e:
                return f'LLama-cpp generation failed: {e}'
    except Exception:
        pass
    # HF pipeline fallback
    try:
        out = gen(f"Use context if present.\nContext:\n{context}\nQuestion: {question}\nAnswer:", max_new_tokens=128, do_sample=False)
        if isinstance(out, list) and out:
            return out[0].get('generated_text') or out[0].get('text') or str(out[0])
        return str(out)
    except Exception as e:
        return f'Generation failed: {e}'
