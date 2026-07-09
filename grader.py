from storage import retrieve_vector_data
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel,Field
from langchain_core.prompts import ChatPromptTemplate

db=retrieve_vector_data()
load_dotenv()
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
)

class GradeDocuments(BaseModel):
    """Binary score for relevance check on retrieved documents."""
    binary_score: str = Field(
        description="Documents are relevant to the question, 'yes' or 'no'"
    )

structured_llm_grader = llm.with_structured_output(GradeDocuments)


grader_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a strict quality evaluator checking if a retrieved document snippet contains "
        "relevant information to help answer a user's question.\n\n"
        "RULES:\n"
        "1. Evaluate if the context contains facts, keywords, or semantic meaning related to the question.\n"
        "2. If it contains helpful information (even partially), grade it as 'yes'.\n"
        "3. If it is completely off-topic or unhelpful, grade it as 'no'.\n"
        "4. Do NOT answer the user's question. ONLY evaluate relevance."
    ),
    (
        "human",
        "Retrieved Context:\n{context}\n\nUser Question:\n{question}"
    )
])

grader_chain = grader_prompt | structured_llm_grader


def get_relevant_text(question):


    results = db.similarity_search(
        question,
        k=3
    )

    chunk_texts = [doc.page_content for doc in results]
    combined_text = "\n\n".join(chunk_texts)
    return combined_text

def grading_ai(question):

    relevent_text=get_relevant_text(question)

    response = grader_chain.invoke({
        "context": relevent_text,
        "question": question
    })

    is_relevant = response.binary_score.strip().lower() == "yes"

    return is_relevant,relevent_text

