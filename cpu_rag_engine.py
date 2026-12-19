"""CPU inference adapter for the existing LearnLLM RAG pipeline."""
import os
import json
import time
from threading import Lock
from urllib.request import Request, build_opener, ProxyHandler
from urllib.error import URLError

from rag_engine import (
    load_knowledge_base, load_embedding_model, build_rag_prompt,
    MAX_INPUT_CHARACTERS, MAX_CONTEXT_TOKENS, MAX_NEW_TOKENS,
)

# Communicate only with the local inference server, without a proxy.
BASE_URL = 'http://127.0.0.1:8080'
http = build_opener(ProxyHandler({}))


def local_request(path, payload=None, timeout=300):
    data = None if payload is None else json.dumps(payload).encode('utf-8')

    headers = {'Content-Type': 'application/json'}

    # Authenticate with the local inference server
    api_key = os.environ.get("LEARNLLM_API_KEY")

    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    request = Request(
        BASE_URL + path,
        data=data,
        headers=headers
    )

    with http.open(request, timeout=timeout) as response:
        return json.load(response)

class RAGEngine:
    def __init__(self):
        print('Initializing LearnLLM CPU mode...')
        if local_request('/health', timeout=5).get('status') != 'ok':
            raise RuntimeError('The local llama.cpp server is not ready.')
        self.chunks, self.index = load_knowledge_base()
        self.embedding_model = load_embedding_model(self.index)
        self.lock = Lock()
        print('LearnLLM CPU RAG engine is ready.')

    def generate(self, student_notes):
        start = time.perf_counter()
        student_notes = student_notes.strip()
        def error(status, message):
            return {'status': status, 'response': message, 'sources': []}
        if not student_notes:
            return error('invalid_input', 'Please enter your study notes.')
        if len(student_notes) > MAX_INPUT_CHARACTERS:
            return error('invalid_input', 'Please shorten your notes to 3000 characters.')
        with self.lock:
            rag = build_rag_prompt(student_notes, self.chunks, self.index, self.embedding_model)
            if not rag['knowledge_available']:
                return error('unsupported_topic', 'The local knowledge base does not contain sufficient information about this topic.')
            messages = [{'role': 'user', 'content': rag['prompt']}]
            try:
                # Use the inference server's own chat template and tokenizer.
                formatted = local_request('/apply-template', {'messages': messages})['prompt']
                tokens = local_request('/tokenize', {'content': formatted, 'add_special': False, 'parse_special': True})['tokens']
                if len(tokens) > MAX_CONTEXT_TOKENS:
                    return error('input_too_long', 'The combined notes and textbook references are too long. Please submit shorter notes.')
                result = local_request('/v1/chat/completions', {
                    'messages': messages, 'max_tokens': MAX_NEW_TOKENS,
                    'temperature': 0, 'repeat_penalty': 1.1, 'stream': False,
                })
            except (URLError, TimeoutError, ValueError, KeyError) as exc:
                print('CPU inference request failed:', exc)
                return error('inference_error', 'Local CPU inference failed. Check the llama.cpp server terminal and try again.')
        choice = result['choices'][0]
        response = (choice['message'].get('content') or '').strip()
        usage = result.get('usage', {})
        output_length = usage.get('completion_tokens', 0)
        limit = choice.get('finish_reason') == 'length' or output_length >= MAX_NEW_TOKENS
        sources = [{
            'source': p['source'], 'subject': p['subject'], 'pdf_page': p['pdf_page'],
            'similarity': round(p['score'], 4), 'url': p['url'], 'attribution': p['attribution'],
        } for p in rag['sources']]
        return {
            'status': 'empty_response' if not response else 'incomplete_response' if limit else 'success',
            'response': response, 'sources': sources,
            'input_tokens': usage.get('prompt_tokens', len(tokens)),
            'output_tokens': output_length, 'generation_limit_reached': limit,
            'processing_time': round(time.perf_counter() - start, 2),
        }
