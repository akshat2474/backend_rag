import os
from contextlib import asynccontextmanager
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Import your custom RAG classes
from rag_handler import MacSafeRAG, OpenRouterClient

# --- Configuration ---
# Load environment variables from a .env file
load_dotenv()

# Path to your data and where the index will be saved
CSV_FILE_PATH = "filtered_150k.csv"
INDEX_SAVE_PATH = "./my_rag_index"
OPENROUTER_KEY = os.getenv("OPENROUTER_KEY")

# --- Application State ---
# This dictionary will hold our initialized RAG and OpenRouter clients
# so they are created only once when the app starts.
app_state = {}

# --- FastAPI Lifespan Manager ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manages the application's startup and shutdown events.
    This is where we'll load the model and index.
    """
    # --- Startup ---
    print("🚀 Starting RAG System...")
    
    rag = MacSafeRAG()
    
    # Check if the FAISS index already exists. If not, create it.
    # This is a one-time process.
    if os.path.exists(f"{INDEX_SAVE_PATH}/faiss.index"):
        print(f"✅ Found existing index at '{INDEX_SAVE_PATH}'. Loading...")
        rag.load_index(INDEX_SAVE_PATH)
    else:
        print(f"📊 Index not found. Processing '{CSV_FILE_PATH}'...")
        print("⏳ This might take 10-20 minutes but only happens once.")
        rag.process_safely(CSV_FILE_PATH, batch_size=500)
        rag.save_index(INDEX_SAVE_PATH)
        print("🎉 Processing complete! Index has been created and saved.")
        
    # Store the initialized clients in the app_state dictionary
    app_state["rag_client"] = rag
    app_state["openrouter_client"] = OpenRouterClient(api_key=OPENROUTER_KEY)
    
    print("\n🤖 RAG System is online and ready to accept queries.")
    yield
    # --- Shutdown ---
    app_state.clear()
    print("✅ RAG System has been shut down.")

# --- FastAPI App Initialization ---
app = FastAPI(lifespan=lifespan)

# --- Pydantic Models for Request/Response ---
class QueryRequest(BaseModel):
    question: str
    model: str = "meta-llama/llama-3.1-405b-instruct:free"

class QueryResponse(BaseModel):
    answer: str

# --- API Endpoint ---
@app.post("/query", response_model=QueryResponse)
async def handle_query(request: QueryRequest):
    """
    This endpoint receives a question, finds relevant context using the RAG system,
    and then generates a final answer using an LLM via OpenRouter.
    """
    rag_client = app_state.get("rag_client")
    openrouter_client = app_state.get("openrouter_client")

    if not rag_client or not openrouter_client:
        raise HTTPException(status_code=503, detail="The RAG system is not ready. Please try again later.")

    try:
        # 1. Query your local data to get context
        print(f"🔍 Searching for context related to: '{request.question}'")
        rag_result = rag_client.query(request.question, k=5)
        
        # 2. Use the context to generate an answer
        print(f"🧠 Generating answer with model: '{request.model}'...")
        final_answer = openrouter_client.query_with_context(
            question=request.question,
            context=rag_result['context'],
            results=rag_result['results'],
            model=request.model
        )
        
        print("💬 Answer generated successfully.")
        return QueryResponse(answer=final_answer)

    except Exception as e:
        print(f"🔥 An error occurred during the query: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# --- Main execution block to run the server ---
if __name__ == "__main__":
    import uvicorn
    # This will run the FastAPI server on your local machine, accessible on port 8000.
    uvicorn.run(app, host="0.0.0.0", port=8000)
