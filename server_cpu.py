# API and server libraries
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException

from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

# Import our completed AI backend
from cpu_rag_engine import RAGEngine, MAX_INPUT_CHARACTERS

import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("LearnLLM")

PROJECT_DIR = Path(__file__).resolve().parent

FRONTEND_PATH = PROJECT_DIR / "frontend" / "FrontEnd.html"

# Initialize the model when the server starts
@asynccontextmanager
async def lifespan(app: FastAPI):

    print("\nStarting LearnLLM server...")

    app.state.engine = RAGEngine()

    yield

    print("\nShutting down LearnLLM server...")

    del app.state.engine

# Create the FastAPI application
app = FastAPI(
    title="LearnLLM",
    description="Offline educational RAG application",
    version="1.0.0",
    lifespan=lifespan
)

# Serve locally stored frontend dependencies
app.mount(
    "/vendor",
    StaticFiles(directory=PROJECT_DIR / "frontend" / "vendor"),
    name="vendor"
)

# Define the expected frontend request
class GenerateRequest(BaseModel):

    prompt: str = Field(
        min_length=1,
        max_length=MAX_INPUT_CHARACTERS
    )

# Serve Joshua's frontend
@app.get("/")
def home():

    if not FRONTEND_PATH.exists():

        raise HTTPException(
            status_code=404,
            detail="Frontend HTML file not found."
        )

    return FileResponse(FRONTEND_PATH)

# Check whether the backend is running
@app.get("/health")
def health():

    return {
        "status": "ready",
        "application": "LearnLLM",
        "offline_mode": True
    }

# Receive student notes and return generated material
@app.post("/generate")
def generate(request: GenerateRequest):

    try:

        result = app.state.engine.generate(
            request.prompt
        )

        return result

    except Exception:

        logger.exception("Response generation failed.")

        raise HTTPException(
            status_code=500,
            detail="An internal generation error occurred."
        )