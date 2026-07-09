import os
from dotenv import load_dotenv
from tavily import TavilyClient

# Load environment variables (reads TAVILY_API_KEY from .env)
load_dotenv()

# Step 1 & 2: Initialize the Tavily Client
tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


def web_search_fallback(question: str) -> str:
    """Performs a web search using Tavily API and returns a single combined string of top web snippets."""
    # Step 2 & 3: Query Tavily and limit to top 3 results
    search_response = tavily_client.search(
        query=question,
        max_results=3,
        search_depth="advanced"
    )

    # Step 3: Extract text snippets from search results
    snippets = [result["content"] for result in search_response["results"]]

    # Step 4 & 5: Format and return single combined text block
    web_context = "\n\n".join(snippets)

    return web_context


# --- Simple Test ---
if __name__ == "__main__":
    test_query = "What is the capital of France?"
    result = web_search_fallback(test_query)
    print("--- Search Results Output ---")
    print(result)