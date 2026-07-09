import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
import time

# Import functions from your project modules
from storage import retrieve_vector_data
from grader import grading_ai
from web_search import web_search_fallback

# Load environment variables (.env)
load_dotenv()

# 1. Initialize Gemini for final answer generation
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.3  # Slight creativity for writing natural answers
)

# 2. Define the Final Answer Prompt using ChatPromptTemplate.from_messages
generation_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an expert AI assistant that provides accurate, clear, and concise answers "
        "based strictly on the provided context."
    ),
    (
        "human",
        "Context:\n{context}\n\nUser Question:\n{question}\n\nAnswer:"
    )
])

# Build the generation chain
generation_chain = generation_prompt | llm


# 3. Master Pipeline Function
def run_crag_pipeline(question: str):
    """
    Executes Corrective RAG:
    1. Grades local PDF chunks.
    2. Uses PDF context if True, else routes to Tavily Web Search.
    3. Generates final answer using Gemini.
    """
    print(f"\n--- Processing Question: '{question}' ---")
    
    # Run Phase 3: Grade local PDF documents
    is_relevant, pdf_context = grading_ai(question)
    
    # Router Decision Logic
    if is_relevant:
        print("[ROUTER] Local PDF context is RELEVANT. Using local vector database.")
        final_context = pdf_context
    else:
        print("[ROUTER] Local PDF context is IRRELEVANT. Fallback to Tavily Web Search!")
        # Run Phase 4: Web Search Fallback
        final_context = web_search_fallback(question)
    
    # Step 4: Generate final response
    response = generation_chain.invoke({
        "context": final_context,
        "question": question
    })
    
    return response.content


# --- Test the Complete System ---
if __name__ == "__main__":
    # Test 1: Question in your uploaded PDF
    q1 = "What is the policy for employee vacation days?"
    answer1 = run_crag_pipeline(q1)
    print("\n[FINAL ANSWER 1]:\n", answer1)
    
    print("\n" + "="*50 + "\n")
    
    # Test 2: Question NOT in your PDF (Triggers Web Search)
    q2 = "What was Tesla's total revenue in 2025?"
    time.sleep(10)
    answer2 = run_crag_pipeline(q2)
    print("\n[FINAL ANSWER 2]:\n", answer2)