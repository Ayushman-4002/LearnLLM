# Standard Python libraries
import re
import os
import gc
import json
import time
from pathlib import Path

# Enable offline mode before loading AI libraries
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# Machine learning libraries
import torch
import numpy as np
import faiss
import psutil

from sentence_transformers import SentenceTransformer
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)

# Project directories
PROJECT_DIR = Path(__file__).resolve().parent
KNOWLEDGE_DIR = PROJECT_DIR / "knowledge_base"
V2_DIR = KNOWLEDGE_DIR / "v2"

# Model configuration
MODEL_NAME = "Qwen/Qwen3-4B-Instruct-2507"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Hardware configuration
DEVICE = "cuda"
EMBEDDING_DEVICE = "cpu"

# Retrieval configuration
TOP_K = 2
MAX_PASSAGES = 8
MIN_SIMILARITY = 0.45

# Generation configuration
MAX_NEW_TOKENS = 4096

print("LearnLLM backend configuration initialized.")
print("CUDA available:", torch.cuda.is_available())
print("Project directory:", PROJECT_DIR)
print("Offline mode:", os.environ["HF_HUB_OFFLINE"])


# Load the local knowledge base and vector index
def load_knowledge_base():

    print("\nLoading local knowledge base...")

    chunks_path = V2_DIR / "educational_chunks_v2.jsonl"
    index_path = V2_DIR / "educational_index_v2.faiss"

    # Check that the required files exist
    if not chunks_path.exists():
        raise FileNotFoundError(chunks_path)

    if not index_path.exists():
        raise FileNotFoundError(index_path)

    # Load textbook passages
    with open(chunks_path, "r", encoding="utf-8") as file:
        chunks = [json.loads(line) for line in file]

    # Load the existing FAISS index
    index = faiss.read_index(str(index_path))

    # Verify that passages and vectors match
    if len(chunks) != index.ntotal:
        raise ValueError("Knowledge base and index size mismatch.")

    # Verify that passage IDs match their index positions
    if not all(chunk["chunk_id"] == i
               for i, chunk in enumerate(chunks)):
        raise ValueError("Knowledge base chunk ID mismatch.")

    print("Knowledge base loaded successfully.")
    print("Textbook passages:", len(chunks))
    print("Indexed vectors:", index.ntotal)
    print("Embedding dimensions:", index.d)

    return chunks, index

# Load the local embedding model
def load_embedding_model(index):

    print("\nLoading embedding model...")

    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL_NAME,
        device=EMBEDDING_DEVICE,
        local_files_only=True
    )

    # Verify that the model matches our vector index
    dimensions = embedding_model.get_embedding_dimension()

    if dimensions != index.d:
        raise ValueError("Embedding dimension mismatch.")

    print("Embedding model loaded successfully.")
    print("Embedding device:", embedding_model.device)
    print("Embedding dimensions:", dimensions)

    return embedding_model

# Create search queries from different note formats
def build_search_queries(student_notes):

    student_notes = student_notes.strip()

    if not student_notes:
        return []

    # Always search the complete input first
    queries = [student_notes]

    lines = [
        line.strip()
        for line in student_notes.splitlines()
        if line.strip()
    ]

    # Handle multiline student notes
    if len(lines) > 1:

        main_topic = lines[0]

        for line in lines[1:8]:

            queries.append(f"{main_topic}: {line}")

    # Handle paragraphs and conversational inputs
    else:

        sentences = re.split(
            r"(?<=[.!?;])\s+",
            student_notes
        )

        for sentence in sentences:

            sentence = sentence.strip()

            # Ignore very short sentence fragments
            if len(sentence.split()) >= 3:

                queries.append(sentence)

    # Remove duplicate queries
    queries = list(dict.fromkeys(queries))

    # Limit retrieval workload
    return queries[:8]


# Retrieve relevant passages from the local knowledge base
def retrieve_passages(
    student_notes,
    chunks,
    index,
    embedding_model,
    top_k=TOP_K,
    max_passages=MAX_PASSAGES,
    min_similarity=MIN_SIMILARITY
):

    student_notes = student_notes.strip()

    if not student_notes:
        return {
            "knowledge_available": False,
            "queries": [],
            "results": []
        }

    # Use the complete notes as the first search query
    # Generate adaptive search queries
    queries = build_search_queries(student_notes)


    # Convert queries into normalized vectors
    query_vectors = embedding_model.encode(
        queries,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_vectors = np.ascontiguousarray(
        query_vectors,
        dtype=np.float32
    )

    # Search the FAISS index
    scores, indices = index.search(query_vectors, top_k)

    unique_results = {}

    # Collect relevant passages across all queries
    for rank in range(top_k):

        for query_id, query in enumerate(queries):

            idx = int(indices[query_id][rank])
            score = float(scores[query_id][rank])

            if idx < 0 or score < min_similarity:
                continue

            # Update duplicate passages if the score improves
            if idx in unique_results:

                if score > unique_results[idx]["score"]:
                    unique_results[idx]["score"] = score
                    unique_results[idx]["matched_query"] = query

                continue

            if len(unique_results) >= max_passages:
                continue

            unique_results[idx] = {
                **chunks[idx],
                "score": score,
                "matched_query": query
            }

    results = list(unique_results.values())

    return {
        "knowledge_available": bool(results),
        "queries": queries,
        "results": results
    }


# Load the local language model
def load_language_model():

    print("\nLoading language model...")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required.")

    gc.collect()
    torch.cuda.empty_cache()

    # Configure 4-bit quantization
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True
    )

    # Load the tokenizer from local storage
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        local_files_only=True
    )

    # Load the language model onto the GPU
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=quantization_config,
        dtype=torch.bfloat16,
        device_map={"": DEVICE},
        local_files_only=True,
        low_cpu_mem_usage=True,
        use_kernels=False,
        attn_implementation="eager"
    )

    model.eval()

    free, total = torch.cuda.mem_get_info()

    print("Language model loaded successfully.")
    print("Model:", MODEL_NAME)
    print("Model device:", model.device)
    print("4-bit quantization:", model.is_loaded_in_4bit)

    print("GPU memory allocated:",
          round(torch.cuda.memory_allocated() / 1024**3, 2),
          "GB")

    print("Available VRAM:",
          round(free / 1024**3, 2), "GB")

    print("Available RAM:",
          round(psutil.virtual_memory().available / 1024**3, 2),
          "GB")

    return tokenizer, model

# Construct the RAG prompt using retrieved textbook passages
def build_rag_prompt(
    student_notes,
    chunks,
    index,
    embedding_model
):

    retrieval = retrieve_passages(
        student_notes,
        chunks,
        index,
        embedding_model
    )

    # Reject topics without relevant textbook material
    if not retrieval["knowledge_available"]:
        return {
            "knowledge_available": False,
            "prompt": None,
            "sources": []
        }

    # Combine retrieved passages into a reference
    context = "\n\n".join(
        passage["text"]
        for passage in retrieval["results"]
    )

    # Construct instructions for the language model
    prompt = f"""
Textbook reference:
{context}

Student input:
{student_notes}

Task:
Act as an accessible educational tutor.

Identify whether the student is requesting study notes,
a conceptual explanation, or a problem solution.

For study notes:
- Organize the material using clear headings.
- Explain every important concept in sufficient detail.
- Include definitions, formulas, units and relevant examples.
- Preserve all important topics from the student input.

For conceptual questions:
- Provide a direct answer.
- Explain the underlying concepts.
- Include examples when helpful.

For numerical and mathematical problems:
- Identify the given information.
- Identify what must be calculated.
- State the relevant formulas.
- Explain why the formulas apply.
- Substitute the given values.
- Show intermediate calculations.
- Solve every part of the problem.
- Provide the final answers with appropriate units.

Formatting requirements:
- Use clear Markdown headings and bullet points.
- Use simple, accessible language.
- Enclose mathematical expressions in LaTeX delimiters.
- Use dollar signs for inline equations.
- Use double dollar signs for standalone equations.
- Keep each mathematical expression on a single line.

Accuracy requirements:
- Use the textbook reference as the primary source.
- Correct scientifically incorrect statements.
- Do not invent facts, given values or references.
- Perform calculations using the provided information.
- State any necessary assumptions explicitly.
- If information is insufficient, explain what is missing.
- Do not introduce unrelated information.
- Do not claim that an answer is verified unless supported.

Provide a complete response rather than an abbreviated
summary. Adapt the response length to the complexity of
the student's request.

Do not stop before answering all parts of the question.


Additional response requirements:
- Avoid unnecessary introductions and repeated conclusions.
- Avoid emojis and decorative symbols.
- Prioritize answering every requested topic.
- Avoid repeating the same information in multiple sections.
- Check calculations, scientific statements and numerical totals
  for consistency before presenting the final answer.
- Use summary tables only when they add educational value.
- End the response only after addressing all requested parts.


"""

    return {
        "knowledge_available": True,
        "prompt": prompt,
        "sources": retrieval["results"]
    }







from threading import Lock

# Application limits
MAX_INPUT_CHARACTERS = 3000
MAX_CONTEXT_TOKENS = 3072

# Prevent simultaneous GPU generation requests
generation_lock = Lock()


# Generate study material using the local RAG pipeline
def generate_study_material(
    student_notes,
    chunks,
    index,
    embedding_model,
    tokenizer,
    model
):

    start_time = time.perf_counter()

    student_notes = student_notes.strip()

    # Validate the student's input
    if not student_notes:
        return {
            "status": "invalid_input",
            "response": "Please enter your study notes.",
            "sources": []
        }

    if len(student_notes) > MAX_INPUT_CHARACTERS:
        return {
            "status": "invalid_input",
            "response": "Please shorten your notes to 3000 characters.",
            "sources": []
        }

    # Retrieve relevant textbook material
    rag_input = build_rag_prompt(
        student_notes,
        chunks,
        index,
        embedding_model
    )

    if not rag_input["knowledge_available"]:
        return {
            "status": "unsupported_topic",
            "response": (
                "The local knowledge base does not contain "
                "sufficient information about this topic."
            ),
            "sources": []
        }

    # Format the prompt for Qwen3
    messages = [
        {
            "role": "user",
            "content": rag_input["prompt"]
        }
    ]

    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        formatted_prompt,
        return_tensors="pt",
        add_special_tokens=False
    )

    input_length = inputs["input_ids"].shape[1]

    # Avoid excessively large prompts
    if input_length > MAX_CONTEXT_TOKENS:
        return {
            "status": "input_too_long",
            "response": (
                "The combined notes and textbook references "
                "are too long. Please submit shorter notes."
            ),
            "sources": []
        }

    inputs = None
    outputs = None
    generated_tokens = None

    # Allow only one generation at a time
    with generation_lock:

        try:

            inputs = tokenizer(
                formatted_prompt,
                return_tensors="pt",
                add_special_tokens=False
            ).to(DEVICE)

            # Generate without calculating gradients
            with torch.inference_mode():

                outputs = model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    use_cache=True,
                    repetition_penalty=1.1
                )

            # Extract only the newly generated tokens
            generated_tokens = outputs[0][input_length:]

            output_length = len(generated_tokens)

            response = tokenizer.decode(
                generated_tokens,
                skip_special_tokens=True
            ).strip()

        except torch.cuda.OutOfMemoryError:

            return {
                "status": "memory_error",
                "response": (
                    "Insufficient GPU memory. Close unnecessary "
                    "applications and try again."
                ),
                "sources": []
            }

        finally:

            # Release temporary generation tensors
            del inputs
            del outputs
            del generated_tokens

            gc.collect()
            torch.cuda.empty_cache()

    # Preserve the retrieved textbook source information
    sources = [
        {
            "source": passage["source"],
            "subject": passage["subject"],
            "pdf_page": passage["pdf_page"],
            "similarity": round(passage["score"], 4),
            "url": passage["url"],
            "attribution": passage["attribution"]
        }
        for passage in rag_input["sources"]
    ]

    # Determine the generation status
    if not response:
        status = "empty_response"

    elif output_length >= MAX_NEW_TOKENS:
        status = "incomplete_response"

    else:
        status = "success"

    return {
        "status": status,
        "response": response,
        "sources": sources,
        "input_tokens": input_length,
        "output_tokens": output_length,
        "generation_limit_reached": (
            output_length >= MAX_NEW_TOKENS
        ),
        "processing_time": round(
            time.perf_counter() - start_time, 2
        )
    }


# Combine all backend components into one reusable engine
class RAGEngine:

    def __init__(self):

        print("\nInitializing LearnLLM RAG engine...")

        self.chunks, self.index = load_knowledge_base()

        self.embedding_model = load_embedding_model(
            self.index
        )

        self.tokenizer, self.model = load_language_model()

        print("\nLearnLLM RAG engine is ready.")


    # Generate a response using the loaded components
    def generate(self, student_notes):

        return generate_study_material(
            student_notes,
            self.chunks,
            self.index,
            self.embedding_model,
            self.tokenizer,
            self.model
        )


# Test the complete standalone backend
if __name__ == "__main__":

    engine = RAGEngine()

    test_notes = """newton laws
first object stays still unless force
second F = ma
more mass harder to accelerate
third action reaction
rocket example"""

    result = engine.generate(test_notes)

    print("\n" + "=" * 70)
    print("COMPLETE BACKEND TEST")
    print("=" * 70)

    print("\nGenerated response:")
    print(result["response"])

    print("\nStatus:", result["status"])
    print("Retrieved sources:", len(result["sources"]))
    print("Input tokens:", result.get("input_tokens"))
    print("Output tokens:", result.get("output_tokens"))
    print("Processing time:", result.get("processing_time"))

    free, total = torch.cuda.mem_get_info()

    print("\nGPU memory allocated:",
          round(torch.cuda.memory_allocated() / 1024**3, 2),
          "GB")

    print("Available VRAM:",
          round(free / 1024**3, 2), "GB")

    # Verify unsupported topic handling
    unsupported = engine.generate(
        "operating systems\nprocess scheduling\nkernel threads"
    )

    print("\nUNSUPPORTED TOPIC TEST")
    print(unsupported["response"])

    assert unsupported["status"] == "unsupported_topic"

    print("\nBackend tests completed.")