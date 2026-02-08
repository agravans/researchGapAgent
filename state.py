"""
State Definition for the Research Gap Finding Agent.

This module defines the state schema that flows through the LangGraph agent.
The state captures the user's query, collected papers, analysis results, and 
the final identified research gaps.
"""

import operator
from typing import Annotated, Optional
from typing_extensions import TypedDict
from langchain_core.messages import AnyMessage
from pydantic import BaseModel, Field


class Citation(BaseModel):
    """Represents a cited paper with full bibliographic information."""
    id: str = Field(description="Paper ID from the source API")
    title: str = Field(description="Paper title")
    authors: list[str] = Field(default_factory=list, description="List of author names")
    year: Optional[int] = Field(default=None, description="Publication year")
    venue: Optional[str] = Field(default=None, description="Journal or conference name")
    citation_count: Optional[int] = Field(default=None, description="Number of citations")
    url: Optional[str] = Field(default=None, description="URL to the paper")
    abstract: Optional[str] = Field(default=None, description="Paper abstract")
    source_api: str = Field(default="unknown", description="API source (Semantic Scholar, OpenAlex, arXiv)")
    
    def to_citation_string(self) -> str:
        """Format as a citation string."""
        authors_str = ", ".join(self.authors[:3])
        if len(self.authors) > 3:
            authors_str += " et al."
        year_str = f"({self.year})" if self.year else "(n.d.)"
        venue_str = f". {self.venue}" if self.venue else ""
        return f"{authors_str} {year_str}. {self.title}{venue_str}."
    
    def to_reference_entry(self, index: int) -> str:
        """Format as a numbered reference entry."""
        authors_str = ", ".join(self.authors[:5])
        if len(self.authors) > 5:
            authors_str += " et al."
        year_str = f"({self.year})" if self.year else "(n.d.)"
        venue_str = f" *{self.venue}*." if self.venue else ""
        url_str = f" [{self.url}]({self.url})" if self.url else ""
        citations_str = f" [Cited by: {self.citation_count}]" if self.citation_count else ""
        return f"[{index}] {authors_str} {year_str}. **{self.title}**.{venue_str}{citations_str}{url_str}"


class ResearchGap(BaseModel):
    """Represents an identified research gap."""
    title: str = Field(description="Brief title of the research gap")
    description: str = Field(description="Detailed description of the gap")
    gap_type: str = Field(
        description="Type of gap: 'unanswered_question', 'methodological', 'understudied_area', 'contradiction', 'emerging_opportunity'"
    )
    supporting_evidence: list[str] = Field(
        default_factory=list,
        description="Paper titles/IDs that support this gap identification"
    )
    supporting_citations: list[int] = Field(
        default_factory=list,
        description="Reference indices for supporting papers"
    )
    potential_hypotheses: list[str] = Field(
        default_factory=list,
        description="Possible research hypotheses to address this gap"
    )
    difficulty_level: str = Field(
        default="medium",
        description="Estimated difficulty: 'low', 'medium', 'high'"
    )
    priority_score: float = Field(
        default=0.5,
        description="Priority score between 0 and 1"
    )


class PaperSummary(BaseModel):
    """Summary of a collected paper for analysis."""
    id: str
    title: str
    abstract: Optional[str] = None
    year: Optional[int] = None
    citation_count: Optional[int] = None
    key_findings: Optional[str] = None
    methodology: Optional[str] = None
    limitations: Optional[str] = None
    future_work: Optional[str] = None


class LiteratureReview(BaseModel):
    """Structured literature review section."""
    overview: str = Field(description="Overview of the research landscape")
    major_themes: list[str] = Field(default_factory=list, description="Major themes identified")
    key_methodologies: list[str] = Field(default_factory=list, description="Common methodologies used")
    temporal_trends: Optional[str] = Field(default=None, description="How research has evolved over time")
    influential_works: list[str] = Field(default_factory=list, description="Most influential papers")
    research_clusters: list[str] = Field(default_factory=list, description="Clusters of related research")


class FollowupQuestion(BaseModel):
    """A follow-up question from the user about the research analysis."""
    question: str = Field(description="The user's follow-up question")
    timestamp: Optional[str] = Field(default=None, description="When the question was asked")


class FollowupAnswer(BaseModel):
    """An answer to a follow-up question with citation support."""
    question: str = Field(description="The original question")
    answer: str = Field(description="The detailed answer")
    citations_used: list[int] = Field(
        default_factory=list,
        description="Reference indices for papers cited in the answer"
    )
    confidence: float = Field(
        default=0.8,
        description="Confidence score for the answer (0-1)"
    )
    related_gaps: list[str] = Field(
        default_factory=list,
        description="Titles of related research gaps"
    )


class RecommendedPaper(BaseModel):
    """A paper recommended for a specific research gap."""
    paper_id: str = Field(description="ID of the recommended paper")
    title: str = Field(description="Paper title")
    authors: list[str] = Field(default_factory=list, description="Authors")
    year: Optional[int] = Field(default=None, description="Publication year")
    url: Optional[str] = Field(default=None, description="Paper URL")
    relevance_score: float = Field(default=0.0, description="How relevant the paper is to the gap (0-1)")
    reason: str = Field(description="Why this paper is recommended for this gap")
    source_api: str = Field(default="unknown", description="API source")


class GapRecommendation(BaseModel):
    """Recommendations for a specific research gap."""
    gap_title: str = Field(description="Title of the research gap this recommendation is for")
    recommended_papers: list[RecommendedPaper] = Field(
        default_factory=list,
        description="Papers recommended to address this gap"
    )
    suggested_approaches: list[str] = Field(
        default_factory=list,
        description="Suggested methodological approaches to address the gap"
    )
    key_researchers: list[str] = Field(
        default_factory=list,
        description="Key researchers working in this area to follow"
    )
    related_datasets: list[str] = Field(
        default_factory=list,
        description="Datasets that could be useful for this research"
    )


class TopicAnalysis(BaseModel):
    """
    Analysis of the research topic to determine search strategy.
    
    This is generated by an intelligent agent that assesses the topic's
    complexity, scope, and interdisciplinary nature to determine the
    optimal number and types of search queries.
    """
    # Topic characteristics
    topic_complexity: str = Field(
        description="Complexity level: 'narrow' (specific technique), 'moderate' (subfield), 'broad' (entire field), 'interdisciplinary' (crosses fields)"
    )
    estimated_literature_size: str = Field(
        description="Expected literature volume: 'small' (<100 papers), 'medium' (100-1000), 'large' (1000-10000), 'vast' (>10000)"
    )
    field_maturity: str = Field(
        description="Field maturity: 'emerging' (<5 years), 'developing' (5-15 years), 'mature' (>15 years)"
    )
    interdisciplinary_score: float = Field(
        default=0.0,
        description="How interdisciplinary the topic is (0-1, where 1 is highly interdisciplinary)"
    )
    
    # Search strategy recommendations
    recommended_query_count: int = Field(
        description="Recommended number of search queries (3-15 based on complexity)"
    )
    recommended_papers_per_source: int = Field(
        description="Recommended papers to fetch per API source"
    )
    search_dimensions: list[str] = Field(
        default_factory=list,
        description="Dimensions to search across (e.g., 'theoretical', 'applied', 'methodological', 'historical')"
    )
    related_fields: list[str] = Field(
        default_factory=list,
        description="Related fields to include in search"
    )
    key_terms: list[str] = Field(
        default_factory=list,
        description="Key technical terms and synonyms for the topic"
    )
    
    # Analysis guidance
    focus_areas: list[str] = Field(
        default_factory=list,
        description="Specific areas to focus gap analysis on"
    )
    expected_gap_types: list[str] = Field(
        default_factory=list,
        description="Types of gaps likely to find based on topic characteristics"
    )


class AgentState(TypedDict):
    """
    The state schema for the Research Gap Finding Agent.
    
    Attributes:
        messages: Conversation history with the LLM
        user_query: The original research domain or question from user
        topic_analysis: Intelligent analysis of topic to determine search strategy
        search_queries: Generated search queries for different aspects
        collected_papers: Papers collected from various APIs
        citations: Structured citation objects for all papers
        paper_analyses: Detailed analysis of each paper
        literature_review: Structured literature review
        identified_gaps: List of identified research gaps
        final_report: The structured final output
        followup_questions: Questions asked by user after analysis
        followup_answers: Answers to follow-up questions with citations
        iteration_count: Number of search/analysis iterations
        error: Any error message if processing failed
    """
    # Conversation messages (accumulates)
    messages: Annotated[list[AnyMessage], operator.add]
    
    # Input from user
    user_query: str
    
    # Topic analysis (determines search strategy)
    topic_analysis: Optional[TopicAnalysis]
    
    # Search phase
    search_queries: list[str]
    
    # Paper collection phase
    collected_papers: list[dict]  # Raw paper data from APIs
    
    # Citations tracking
    citations: list[Citation]  # Structured citations
    
    # Analysis phase
    paper_analyses: list[PaperSummary]
    
    # Literature review
    literature_review: Optional[LiteratureReview]
    
    # Gap identification phase
    identified_gaps: list[ResearchGap]
    
    # Gap recommendations
    gap_recommendations: list[GapRecommendation]
    
    # Output
    final_report: Optional[str]
    
    # Follow-up Q&A
    followup_questions: list[FollowupQuestion]
    followup_answers: list[FollowupAnswer]
    
    # Control flow
    iteration_count: int
    max_iterations: int
    
    # Error handling
    error: Optional[str]


def create_initial_state(user_query: str, max_iterations: int = 3) -> AgentState:
    """
    Create the initial state for a new research gap finding session.
    
    Args:
        user_query: The research domain or question to analyze
        max_iterations: Maximum number of search/analysis cycles
        
    Returns:
        Initialized AgentState
    """
    return AgentState(
        messages=[],
        user_query=user_query,
        topic_analysis=None,
        search_queries=[],
        collected_papers=[],
        citations=[],
        paper_analyses=[],
        literature_review=None,
        identified_gaps=[],
        gap_recommendations=[],
        final_report=None,
        followup_questions=[],
        followup_answers=[],
        iteration_count=0,
        max_iterations=max_iterations,
        error=None,
    )
