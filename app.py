import os
import torch
from typing import Dict, List, Optional, Tuple
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain.schema import Document
from langchain_community.document_loaders import WikipediaLoader
from langchain_community.tools.tavily_search import TavilySearchResults
import google.generativeai as genai

# -------------------- Load Embeddings + Chroma Vectorstore --------------------
def load_embedding_model(persist_dir: str = "Embed-all-Act/chroma_index"):
    """
    Loads the embedding model and Chroma vectorstore.
    This still runs locally on CPU (or GPU if available) - it's lightweight
    enough that it doesn't need quantization or a dedicated GPU like the
    old local Mistral setup did.

    Args:
        persist_dir (str): Directory to persist the Chroma index.
    Returns:
        tuple: Embedding model and Chroma vectorstore instance.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🔄 Loading embedding model on {device}...")

    try:
        embedding_model = HuggingFaceEmbeddings(
            model_name="BAAI/bge-base-en-v1.5",
            model_kwargs={"device": device}
        )

        vectorstore = Chroma(
            persist_directory=persist_dir,
            embedding_function=embedding_model
        )
        return embedding_model, vectorstore
    except Exception as e:
        raise RuntimeError(f"Failed to load embedding model or vectorstore: {e}")


# -------------------- Load Gemini Model --------------------
def load_gemini_model(model_name: str = "models/gemini-1.5-pro", api_key: Optional[str] = None):
    """
    Configures and returns a Gemini generative model handle.

    This replaces the old load_mistral_model(). Local Mistral-7B needed a
    GPU + 4-bit quantization (bitsandbytes) to run at all, which made the
    app impossible to demo on a normal laptop or deploy on free hosting.
    Gemini is just an API call, so this removes that hard requirement.

    Args:
        model_name (str): Gemini model identifier.
        api_key (Optional[str]): Gemini API key. Falls back to GEMINI_API_KEY
            or GEMAPI env vars if not passed explicitly.
    Returns:
        genai.GenerativeModel instance.
    """
    key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GEMAPI")
    if not key:
        raise RuntimeError(
            "No Gemini API key found. Set GEMINI_API_KEY in your .env file."
        )
    genai.configure(api_key=key)
    print(f"🔄 Using Gemini model: {model_name}")
    return genai.GenerativeModel(model_name)


# -------------------- Prompt Formatter --------------------
def format_prompt(question: str, context: str, additional_web_context: Optional[str] = None) -> str:
    """
    Creates a well-structured prompt for Gemini that returns nicely
    formatted Markdown. (No more [INST]...[/INST] wrapper - that was
    Mistral-specific instruction formatting and isn't needed for Gemini.)

    Args:
        question (str): User's question.
        context (str): Documentation context.
        additional_web_context (Optional[str]): Additional context from web search.
    Returns:
        str: Formatted prompt.
    """
    cleaned_context = context.strip()

    web_context_section = ""
    if additional_web_context:
        web_context_section = f"""
## Additional Information From Web Search:

{additional_web_context}
"""

    return f"""You are an expert technical assistant specializing in MATLAB, programming, and data analysis.

System Instructions:
1. Answer the user's question based primarily on the provided documentation context.
2. If the documentation context is insufficient, use any additional web search information provided.
3. Provide practical, step-by-step solutions.
4. Include relevant code examples when helpful.
5. If you're unsure or if information is missing, acknowledge the limitations in your answer.
6. Format your response in well-structured Markdown to make it easily readable on the web.
7. Focus on technical accuracy and precision.
8. Write MATLAB code only inside fenced ```matlab code blocks.
9. Do not include any other text inside the code block.
10. Ensure good formatting and readability, with good spacing.

## Documentation Context:

{cleaned_context}
{web_context_section}
## User Question:
{question}
"""


# -------------------- Query Database --------------------
def query_database(query: str, embedding_model, vectorstore, k: int = 5) -> List[Document]:
    """
    Queries the database for top-k similar documents.
    Args:
        query (str): User query.
        embedding_model: Embedding model instance.
        vectorstore: Chroma vectorstore instance.
        k (int): Number of top results to return.
    Returns:
        List[Document]: Top-k similar documents.
    """
    print("🔎 Embedding user query and searching database...")
    embedded_query = embedding_model.embed_query(query)
    docs = vectorstore.similarity_search_by_vector(embedded_query, k=k)
    print(f"✅ Found {len(docs)} relevant documents")
    return docs


# -------------------- Web Search Function --------------------
def search_web(query: str, tavily_api_key: Optional[str]) -> Dict[str, str]:
    """
    Performs a web search and Wikipedia search for additional context.

    FIX: previously this function existed but was never actually given a
    real API key by the caller (generate_response defaulted tavily_api_key
    to ""), so the Tavily branch silently no-op'd every time even with the
    UI toggle on. Now the key is threaded through from the environment.

    Args:
        query (str): User query.
        tavily_api_key (Optional[str]): Tavily API key.
    Returns:
        Dict[str, str]: Combined context from web and Wikipedia.
    """
    # Wikipedia Search (no key required)
    wiki_context = ""
    try:
        wiki_docs = WikipediaLoader(query=query, load_max_docs=2).load()
        if wiki_docs:
            wiki_context = "\n\n".join([
                f'From Wikipedia ({doc.metadata["source"]}):\n{doc.page_content}'
                for doc in wiki_docs
            ])
    except Exception as e:
        print(f"⚠ Wikipedia search error: {str(e)}")

    # Web Search via Tavily
    web_context = ""
    if not tavily_api_key:
        print("⚠ No Tavily API key provided, skipping Tavily web search")
    else:
        print("🌐 Performing Tavily web search for additional context...")
        try:
            tavily_search = TavilySearchResults(max_results=3, tavily_api_key=tavily_api_key)
            web_docs = tavily_search.invoke(query)
            if web_docs:
                web_context = "\n\n".join([
                    f'From {doc["url"]}:\n{doc["content"]}'
                    for doc in web_docs
                ])
        except Exception as e:
            print(f"⚠ Tavily search error: {str(e)}")

    combined_context = "\n\n".join(filter(None, [wiki_context, web_context]))
    return {"context": combined_context}


# -------------------- Main Function --------------------
def generate_response(
    user_query: str,
    embedding_model=None,
    vectorstore=None,
    gemini_model=None,
    tavily_api_key: Optional[str] = None,
    use_web_search: bool = False,
) -> Tuple[str, List[dict]]:
    """
    Generates a response to the user's query using RAG + Gemini.

    Args:
        user_query (str): User's question.
        embedding_model: Preloaded embedding model.
        vectorstore: Preloaded vectorstore.
        gemini_model: Preloaded Gemini GenerativeModel instance.
        tavily_api_key (Optional[str]): Tavily API key (reads env if not passed).
        use_web_search (bool): Whether to use web search.
    Returns:
        (str, list): Generated response text, and metadata about sources used.
    """
    if embedding_model is None or vectorstore is None:
        embedding_model, vectorstore = load_embedding_model()

    if gemini_model is None:
        gemini_model = load_gemini_model()

    if tavily_api_key is None:
        tavily_api_key = os.getenv("TAVILY_API_KEY")

    # Retrieval
    top_docs = query_database(user_query, embedding_model, vectorstore, k=5)
    combined_context = "\n".join(doc.page_content for doc in top_docs)

    # Optional web search
    web_context = ""
    if use_web_search:
        web_results = search_web(user_query, tavily_api_key)
        web_context = web_results["context"]

    # Build prompt + generate
    prompt = format_prompt(user_query, combined_context, web_context)
    print("🧠 Generating response with Gemini...")
    result = gemini_model.generate_content(prompt)
    response = result.text.strip()

    used_metadata = [doc.metadata for doc in top_docs]
    return response, used_metadata


# -------------------- Command Line Interface --------------------
if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()

    tavily_key = os.getenv("TAVILY_API_KEY")
    use_web = input("🌐 Use web search? (y/n): ").strip().lower().startswith("y")

    embedding_model, vectorstore = load_embedding_model()
    gemini_model = load_gemini_model()

    while True:
        user_input = input("\n📝 Your question (or type 'q' to quit): ")
        if user_input.strip().lower() in {"q", "quit", "exit"}:
            print("👋 Exiting. Have a great day!")
            break

        response, used_metadata = generate_response(
            user_query=user_input,
            embedding_model=embedding_model,
            vectorstore=vectorstore,
            gemini_model=gemini_model,
            tavily_api_key=tavily_key,
            use_web_search=use_web
        )
        print("\n🤖 Response:\n", response)
        print("\n📄 Used Metadata:", used_metadata)
