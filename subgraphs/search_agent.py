"""
Search Agent Subgraph.

This subgraph handles all paper collection and initial processing:
1. Topic analysis - Determine search strategy
2. Query generation - Create diverse search queries  
3. Paper collection - Fetch papers from multiple APIs
4. Tool execution - Execute API calls

The subgraph can run independently and outputs collected papers
with structured citations.
"""

import os
import re
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph, START, END

from state import AgentState, Citation, TopicAnalysis


# =============================================================================
# MODEL CONFIGURATION
# =============================================================================

def get_search_model(with_tools: bool = True):
    """Get model configured for search operations."""
    model_name = os.getenv("MODEL_NAME", "gpt-4o")
    model = init_chat_model(model_name, temperature=0.3)
    
    if with_tools:
        from tools.api_tools import (
            search_semantic_scholar,
            search_openalex,
            search_arxiv,
        )
        tools = [search_semantic_scholar, search_openalex, search_arxiv]
        model = model.bind_tools(tools)
    
    return model


# =============================================================================
# PROMPTS
# =============================================================================

TOPIC_ANALYZER_PROMPT = """You are an expert research strategist who analyzes research topics to determine the optimal search and analysis strategy.

Analyze the given research topic and provide:
1. Topic complexity (narrow/moderate/broad/interdisciplinary)
2. Estimated literature size (small/medium/large/vast)
3. Field maturity (emerging/developing/mature)
4. Recommended query count (3-15)
5. Papers per source recommendation
6. Search dimensions to cover

Be thorough - this analysis will guide the entire research process."""


QUERY_GENERATOR_PROMPT = """You are a research query generation expert. Generate diverse search queries for finding academic papers.

Query types to include:
- Core/Foundational: Seminal papers and fundamental concepts
- State-of-the-Art: Recent advances and cutting-edge methods
- Review/Survey: Comprehensive reviews
- Methodological: Specific techniques and approaches
- Applications: Real-world use cases
- Challenges: Papers discussing problems
- Emerging: New directions and trends

Each query should be 3-10 words, optimized for academic search engines."""


# =============================================================================
# SUBGRAPH NODES
# =============================================================================

def analyze_topic(state: AgentState) -> dict:
    """Analyze topic to determine search strategy."""
    model = get_search_model(with_tools=False)
    
    messages = [
        SystemMessage(content=TOPIC_ANALYZER_PROMPT),
        HumanMessage(content=f"""Analyze this research topic:

**Research Topic:** {state['user_query']}

Provide comprehensive analysis with recommendations."""),
    ]
    
    response = model.invoke(messages)
    content = response.content.lower()
    
    # Parse complexity
    if 'interdisciplinary' in content:
        complexity = 'interdisciplinary'
        default_queries = 12
    elif 'broad' in content:
        complexity = 'broad'
        default_queries = 10
    elif 'narrow' in content:
        complexity = 'narrow'
        default_queries = 5
    else:
        complexity = 'moderate'
        default_queries = 7
    
    # Try to extract recommended query count
    query_pattern = re.search(r'(\d+)(?:\s*-\s*(\d+))?\s*quer', content)
    if query_pattern:
        recommended_queries = int(query_pattern.group(2) or query_pattern.group(1))
    else:
        recommended_queries = default_queries
    
    recommended_queries = max(3, min(15, recommended_queries))
    
    # Determine literature size
    if 'vast' in content or 'enormous' in content:
        lit_size = 'vast'
        papers_per_source = 35
    elif 'large' in content:
        lit_size = 'large'
        papers_per_source = 30
    elif 'small' in content:
        lit_size = 'small'
        papers_per_source = 20
    else:
        lit_size = 'medium'
        papers_per_source = 25
    
    # Determine maturity
    if 'emerging' in content or 'new field' in content:
        maturity = 'emerging'
    elif 'mature' in content or 'established' in content:
        maturity = 'mature'
    else:
        maturity = 'developing'
    
    topic_analysis = TopicAnalysis(
        topic_complexity=complexity,
        estimated_literature_size=lit_size,
        field_maturity=maturity,
        interdisciplinary_score=0.5 if complexity == 'interdisciplinary' else 0.3,
        recommended_query_count=recommended_queries,
        recommended_papers_per_source=papers_per_source,
        search_dimensions=['theoretical', 'applied', 'methodological'],
        related_fields=[],
        key_terms=[],
        focus_areas=[],
        expected_gap_types=['methodological', 'understudied_area', 'emerging_opportunity'],
    )
    
    return {
        "topic_analysis": topic_analysis,
        "messages": [AIMessage(content=f"Topic Analysis: {complexity}, {lit_size} literature, {recommended_queries} queries")],
    }


def generate_queries(state: AgentState) -> dict:
    """Generate diverse search queries based on topic analysis."""
    model = get_search_model(with_tools=False)
    
    topic_analysis = state.get('topic_analysis')
    query_count = topic_analysis.recommended_query_count if topic_analysis else 7
    
    messages = [
        SystemMessage(content=QUERY_GENERATOR_PROMPT),
        HumanMessage(content=f"""Research topic: {state['user_query']}

Generate EXACTLY {query_count} diverse search queries."""),
    ]
    
    response = model.invoke(messages)
    
    # Parse queries from response
    queries = []
    for line in response.content.split('\n'):
        line = line.strip()
        if line and (line[0].isdigit() or line.startswith('-')):
            query = line.lstrip('0123456789.-)*• ').strip()
            query = re.sub(r'\*+', '', query)
            query = re.sub(r'^[A-Za-z]+:\s*', '', query)
            if query and len(query) > 3:
                queries.append(query)
    
    if not queries:
        queries = [state['user_query']]
    
    return {
        "search_queries": queries,
        "messages": [AIMessage(content=f"Generated {len(queries)} search queries")],
    }


def collect_papers(state: AgentState) -> dict:
    """Collect papers from multiple APIs."""
    model = get_search_model(with_tools=True)
    
    topic_analysis = state.get('topic_analysis')
    papers_per_source = topic_analysis.recommended_papers_per_source if topic_analysis else 25
    
    queries = state['search_queries']
    
    search_instructions = f"""Search for academic papers using ALL 3 APIs:
- Semantic Scholar (best for CS, citations)
- arXiv (best for preprints, ML/AI/Physics/Life Sciences)
- OpenAlex (best for cross-disciplinary, open access)

Queries to use: {queries[:6]}
Papers per source: {papers_per_source}

Execute searches in parallel for speed."""
    
    messages = [
        SystemMessage(content="You are a research assistant that collects papers using search APIs. Use ALL 3 available APIs."),
        HumanMessage(content=search_instructions),
    ]
    
    response = model.invoke(messages)
    
    return {
        "messages": [response],
        "iteration_count": state['iteration_count'] + 1,
    }


def execute_tools(state: AgentState) -> dict:
    """Execute tool calls from the LLM response."""
    from tools.api_tools import (
        search_semantic_scholar,
        search_openalex,
        search_arxiv,
    )
    
    TOOLS_BY_NAME = {
        "search_semantic_scholar": search_semantic_scholar,
        "search_openalex": search_openalex,
        "search_arxiv": search_arxiv,
    }
    
    messages = state['messages']
    last_message = messages[-1]
    
    results = []
    collected = state.get('collected_papers', [])
    all_citations = list(state.get('citations', []))
    
    if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
        from langchain_core.messages import ToolMessage
        
        for tool_call in last_message.tool_calls:
            tool_name = tool_call['name']
            tool_args = tool_call['args']
            
            if tool_name in TOOLS_BY_NAME:
                tool = TOOLS_BY_NAME[tool_name]
                try:
                    result = tool.invoke(tool_args)
                    results.append({
                        "tool": tool_name,
                        "args": tool_args,
                        "result": result,
                    })
                    collected.append({
                        "source": tool_name,
                        "query": tool_args.get("query", ""),
                        "data": result,
                    })
                    
                    # Extract citations
                    source_name = tool_name.replace("search_", "").replace("_", " ").title()
                    new_citations = extract_citations(result, source_name)
                    all_citations.extend(new_citations)
                    
                except Exception as e:
                    results.append({"tool": tool_name, "error": str(e)})
        
        # Deduplicate
        all_citations = deduplicate_citations(all_citations)
        
        tool_messages = []
        for i, tool_call in enumerate(last_message.tool_calls):
            if i < len(results):
                content = results[i].get("result", results[i].get("error", "No result"))
                tool_messages.append(
                    ToolMessage(content=str(content), tool_call_id=tool_call['id'])
                )
        
        return {
            "messages": tool_messages,
            "collected_papers": collected,
            "citations": all_citations,
        }
    
    return {"messages": [], "collected_papers": collected, "citations": all_citations}


def extract_citations(raw_data: str, source: str) -> list[Citation]:
    """Extract structured citations from raw API results."""
    citations = []
    paper_blocks = re.split(r'---\n\*\*\d+\.', raw_data)
    
    for block in paper_blocks[1:]:
        try:
            title_match = re.search(r'^([^*]+)\*\*', block)
            title = title_match.group(1).strip() if title_match else "Unknown Title"
            
            authors_match = re.search(r'Authors?:\s*([^\n]+)', block)
            authors_str = authors_match.group(1).strip() if authors_match else ""
            authors = [a.strip() for a in authors_str.split(',') if a.strip()]
            
            year_match = re.search(r'Year:\s*(\d{4})', block)
            year = int(year_match.group(1)) if year_match else None
            
            venue_match = re.search(r'Venue:\s*([^\n]+)', block)
            venue = venue_match.group(1).strip() if venue_match else None
            
            cite_match = re.search(r'Citations?:\s*(\d+)', block)
            citation_count = int(cite_match.group(1)) if cite_match else None
            
            id_match = re.search(r'ID:\s*([^\n]+)', block)
            paper_id = id_match.group(1).strip() if id_match else ""
            
            abstract_match = re.search(r'Abstract:\s*([^\n]+(?:\n[^\n]+)*?)(?=\s*Source:|$)', block)
            abstract = abstract_match.group(1).strip() if abstract_match else None
            
            if title and title != "Unknown Title":
                citations.append(Citation(
                    id=paper_id,
                    title=title,
                    authors=authors[:10],
                    year=year,
                    venue=venue,
                    citation_count=citation_count,
                    url=None,
                    abstract=abstract,
                    source_api=source,
                ))
        except Exception:
            continue
    
    return citations


def deduplicate_citations(citations: list[Citation]) -> list[Citation]:
    """Remove duplicate citations based on title similarity."""
    seen_titles = set()
    unique = []
    
    for c in citations:
        normalized = c.title.lower().strip()
        normalized = re.sub(r'[^\w\s]', '', normalized)
        
        if normalized not in seen_titles:
            seen_titles.add(normalized)
            unique.append(c)
    
    return unique


# =============================================================================
# CONDITIONAL EDGES
# =============================================================================

def should_continue(state: AgentState) -> Literal["execute_tools", "done"]:
    """Determine if more tool calls needed."""
    messages = state['messages']
    if not messages:
        return "done"
    
    last_message = messages[-1]
    
    if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
        if state['iteration_count'] < state['max_iterations']:
            return "execute_tools"
    
    return "done"


# =============================================================================
# SUBGRAPH BUILDER
# =============================================================================

def build_search_subgraph() -> StateGraph:
    """
    Build the Search Agent subgraph.
    
    Structure:
    START → analyze_topic → generate_queries → collect_papers ⟷ execute_tools → END
    
    Returns:
        Compiled StateGraph for paper collection
    """
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("analyze_topic", analyze_topic)
    workflow.add_node("generate_queries", generate_queries)
    workflow.add_node("collect_papers", collect_papers)
    workflow.add_node("execute_tools", execute_tools)
    
    # Add edges
    workflow.add_edge(START, "analyze_topic")
    workflow.add_edge("analyze_topic", "generate_queries")
    workflow.add_edge("generate_queries", "collect_papers")
    
    workflow.add_conditional_edges(
        "collect_papers",
        should_continue,
        {"execute_tools": "execute_tools", "done": END}
    )
    
    workflow.add_conditional_edges(
        "execute_tools",
        should_continue,
        {"execute_tools": "collect_papers", "done": END}
    )
    
    return workflow.compile()
