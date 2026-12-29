
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field
from typing import List
from google.colab import userdata

# Retrieve API key
GEMINI_API_KEY = userdata.get("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found!")

# Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-3.6-flash",
    google_api_key=GEMINI_API_KEY,
    temperature=0
)

print("Gemini Planner LLM initialized successfully!")


# Structured Research Plan
class ResearchPlan(BaseModel):

    research_topic: str = Field(
        description="The main research topic"
    )

    research_goal: str = Field(
        description="The overall objective of the research"
    )

    research_questions: List[str] = Field(
        description="Specific questions to investigate"
    )

    success_criteria: List[str] = Field(
        description="What a complete research answer should cover"
    )


# Research Planner Agent
def planner_agent(user_query):

    planner_llm = llm.with_structured_output(ResearchPlan)

    prompt = f"""
    You are an expert research planning agent.

    Your task is to create a comprehensive research plan.

    USER RESEARCH REQUEST:
    {user_query}

    INSTRUCTIONS:

    1. Understand the user's research objective.
    2. Identify the major aspects of the topic.
    3. Break the topic into 4 to 6 specific
       and non-overlapping research questions.
    4. Include recent developments where relevant.
    5. Make questions specific enough to be
       investigated through web searches.
    6. Define clear success criteria.

    Avoid vague or repetitive questions.
    Return a structured research plan.
    """

    plan = planner_llm.invoke(prompt)

    return plan
