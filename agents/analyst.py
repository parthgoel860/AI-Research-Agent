from pydantic import BaseModel, Field
from typing import List
import json
from agents.planner import llm

class KeyInsight(BaseModel):
    insight: str = Field(
        description="An important insight derived from research"
    )

    explanation: str = Field(
        description="Detailed explanation of the insight"
    )

    supporting_source_ids: List[str] = Field(
        description="Source IDs supporting this insight"
    )


class AnalysisResult(BaseModel):
    executive_summary: str = Field(
        description="A concise executive summary of the research"
    )

    key_insights: List[KeyInsight] = Field(
        description="The most important insights from the research"
    )

    agreements: List[str] = Field(
        description="Conclusions commonly supported by multiple sources"
    )

    disagreements: List[str] = Field(
        description="Conflicting information or viewpoints across sources"
    )

    limitations: List[str] = Field(
        description="Limitations and gaps in the available research evidence"
    )

    conclusion: str = Field(
        description="Overall conclusion based on the available evidence"
    )


def analysis_agent(topic, research_results):

    if not research_results:
        raise ValueError("No research results provided for analysis.")

    analyst_llm = llm.with_structured_output(
        AnalysisResult
    )

    # Convert Pydantic results into JSON
    research_context = [
        result.model_dump()
        for result in research_results
    ]

    prompt = """
    You are a senior research analysis agent.

    Your task is to synthesize research findings
    into a comprehensive analysis.

    RESEARCH TOPIC:
    {topic}

    RESEARCH FINDINGS:
    {json.dumps(research_context, ensure_ascii=False)}

    INSTRUCTIONS:

    1. Analyze all the research findings.
    2. Identify the most important insights.
    3. Find common conclusions across sources.
    4. Identify conflicting information.
    5. Distinguish established facts from uncertainty.
    6. Identify limitations in the available evidence.
    7. Do not introduce unsupported facts.
    8. Attach source IDs to key insights.
    9. Avoid repetitive information.
    10. Produce a clear overall conclusion.

    Return a structured analysis.
    """

    # Generate structured analysis
    analysis = analyst_llm.invoke(prompt)

    # Validate source references
    valid_ids = {
        f"S{i}"
        for i in range(1, len(research_results) + 1)
    }

    for insight in analysis.key_insights:
        insight.supporting_source_ids = [
            sid
            for sid in insight.supporting_source_ids
            if sid in valid_ids
        ]

    return analysis


def display_analysis(final_analysis):

    print("\nEXECUTIVE SUMMARY")
    print("=" * 60)

    print(final_analysis.executive_summary)

    print("\nKEY INSIGHTS")
    print("=" * 60)

    for i, insight in enumerate(
        final_analysis.key_insights, 1
    ):

        print(f"\n{i}. {insight.insight}")
        print(insight.explanation)

        print(
            "Sources:",
            insight.supporting_source_ids
        )

    print("\nAGREEMENTS")
    print("=" * 60)

    for item in final_analysis.agreements:
        print("-", item)

    print("\nDISAGREEMENTS")
    print("=" * 60)

    for item in final_analysis.disagreements:
        print("-", item)

    print("\nLIMITATIONS")
    print("=" * 60)

    for item in final_analysis.limitations:
        print("-", item)

    print("\nCONCLUSION")
    print("=" * 60)

    print(final_analysis.conclusion)

class ResearchFinding(BaseModel):
    finding: str
    explanation: str
    source_ids: List[str]


class QuestionResearch(BaseModel):
    question: str
    findings: List[ResearchFinding]
    summary: str


def research_agent(question, sources):

    researcher_llm = llm.with_structured_output(
        QuestionResearch
    )

    research_context = []

    for i, source in enumerate(sources, 1):

        research_context.append({
            "source_id": f"S{i}",
            "title": source["title"],
            "url": source["url"],
            "content": source["content"][:5000]
        })

    prompt = """
    You are an expert research agent.

    Answer the research question using the
    provided research sources.

    RESEARCH QUESTION:
    {question}

    AVAILABLE SOURCES:
    {json.dumps(research_context, indent=2)}

    Instructions:
    1. Identify important findings.
    2. Explain each finding clearly.
    3. Support findings using source IDs.
    4. Do not invent information.
    5. Provide a concise summary.
    6. Only cite source IDs provided above.
    """

    result = researcher_llm.invoke(prompt)

    valid_ids = {
        item["source_id"]
        for item in research_context
    }

    for finding in result.findings:
        finding.source_ids = [
            sid for sid in finding.source_ids
            if sid in valid_ids
        ]

    return result
