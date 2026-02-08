"""
Subgraph modules for the Research Gap Finding Agent.

This package provides modular subgraphs that can be composed
to build the full agent workflow:

- SearchSubgraph: Handles paper collection from multiple APIs
- AnalysisSubgraph: Handles literature review and gap identification
- ReportSubgraph: Handles report generation and recommendations
- QualityFilterSubgraph: Filters papers by quality and relevance
- CitationNetworkSubgraph: Analyzes citation relationships
- ContextEvaluatorSubgraph: Validates and ranks research gaps
"""

from .search_agent import build_search_subgraph
from .analysis_agent import build_analysis_subgraph
from .report_agent import build_report_subgraph
from .quality_filter_agent import build_quality_filter_subgraph
from .citation_network_agent import build_citation_network_subgraph
from .context_evaluator_agent import build_context_evaluator_subgraph

__all__ = [
    "build_search_subgraph",
    "build_analysis_subgraph", 
    "build_report_subgraph",
    "build_quality_filter_subgraph",
    "build_citation_network_subgraph",
    "build_context_evaluator_subgraph",
]
