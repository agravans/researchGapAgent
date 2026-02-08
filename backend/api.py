"""
FastAPI Backend for Research Gap Finding Agent.

Provides REST API endpoints for:
- Running research gap analysis
- Streaming progress updates via SSE
- Managing search history
"""

import os
import sys
import json
import asyncio
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional, AsyncGenerator
from contextlib import asynccontextmanager
import uuid

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi import FastAPI, HTTPException, BackgroundTasks, Response, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from enum import Enum
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor
import threading

# Load environment variables
load_dotenv(Path(__file__).parent.parent / ".env")


# =============================================================================
# LOGGING CONFIGURATION
# =============================================================================

# Create logs directory
logs_dir = Path(__file__).parent.parent / "logs"
logs_dir.mkdir(exist_ok=True)

# Configure logging format
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Create formatters and handlers
formatter = logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT)

# Console handler (colored output)
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(formatter)
console_handler.setLevel(logging.INFO)

# File handler
file_handler = logging.FileHandler(logs_dir / "api.log")
file_handler.setFormatter(formatter)
file_handler.setLevel(logging.DEBUG)

# Create logger (avoid duplicate handlers on reload)
logger = logging.getLogger("research_gap_api")
logger.setLevel(logging.DEBUG)
if not logger.handlers:
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

# Also configure uvicorn and fastapi loggers
logging.getLogger("uvicorn").setLevel(logging.INFO)
logging.getLogger("uvicorn.access").setLevel(logging.INFO)

from agent import ResearchGapAgent, build_research_gap_agent, ask_followup
from state import create_initial_state, TopicAnalysis, Citation, FollowupAnswer


# =============================================================================
# DATA MODELS
# =============================================================================

class AnalysisRequest(BaseModel):
    """Request to start a new research gap analysis."""
    query: str = Field(..., min_length=3, description="Research topic or question")
    max_iterations: int = Field(default=3, ge=1, le=5, description="Maximum search iterations")


class FollowupRequest(BaseModel):
    """Request to ask a follow-up question about an analysis."""
    question: str = Field(..., min_length=3, description="Follow-up question about the analysis")


class FollowupResponse(BaseModel):
    """Response to a follow-up question."""
    question: str
    answer: str
    citations_used: list[int] = []
    confidence: float = 0.8
    related_gaps: list[str] = []
    timestamp: str = ""  # ISO timestamp of when the answer was generated
    turn_index: int = 0  # Position in the conversation (0-indexed)


class ExportFormat(str, Enum):
    """Available export formats."""
    BIBTEX = "bibtex"
    RIS = "ris"
    MARKDOWN = "markdown"
    DOCX = "docx"
    JSON = "json"


class CitationStyle(str, Enum):
    """Available citation formatting styles."""
    APA = "apa"
    MLA = "mla"
    CHICAGO = "chicago"
    HARVARD = "harvard"
    IEEE = "ieee"


class AnalysisResponse(BaseModel):
    """Response containing analysis results."""
    id: str
    query: str
    status: str
    topic_analysis: Optional[dict] = None
    search_queries: list[str] = []
    papers_count: int = 0
    gaps_count: int = 0
    report: Optional[str] = None
    citations: list[dict] = []
    created_at: str
    completed_at: Optional[str] = None
    error: Optional[str] = None


class HistoryItem(BaseModel):
    """A single item in search history."""
    id: str
    query: str
    status: str
    papers_count: int
    gaps_count: int
    created_at: str
    completed_at: Optional[str] = None


# =============================================================================
# IN-MEMORY STORAGE (for demo - use database in production)
# =============================================================================

analyses: dict[str, AnalysisResponse] = {}
analysis_progress: dict[str, list[dict]] = {}
analysis_states: dict[str, dict] = {}  # Store agent states for follow-up Q&A
followup_history: dict[str, list[FollowupResponse]] = {}  # Store Q&A history per analysis


# =============================================================================
# FASTAPI APP
# =============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    logger.info("=" * 60)
    logger.info("🚀 Research Gap API starting up...")
    logger.info(f"   Model: {os.getenv('MODEL_NAME', 'gpt-4o')}")
    logger.info(f"   OpenAI Key: {'✓ Set' if os.getenv('OPENAI_API_KEY') else '✗ Missing'}")
    logger.info(f"   Anthropic Key: {'✓ Set' if os.getenv('ANTHROPIC_API_KEY') else '✗ Missing'}")
    logger.info(f"   Log file: {logs_dir / 'api.log'}")
    logger.info("=" * 60)
    yield
    logger.info("👋 Research Gap API shutting down...")


app = FastAPI(
    title="Research Gap Finder API",
    description="AI-powered research gap analysis using LangGraph",
    version="2.0.0",
    lifespan=lifespan,
)

# CORS middleware for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request logging middleware
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log all incoming requests and their responses."""
    start_time = datetime.now()
    
    # Log request
    logger.info(f"➡️  {request.method} {request.url.path}")
    
    # Process request
    response = await call_next(request)
    
    # Calculate duration
    duration = (datetime.now() - start_time).total_seconds() * 1000
    
    # Log response
    status_emoji = "✅" if response.status_code < 400 else "❌"
    logger.info(f"{status_emoji} {request.method} {request.url.path} - {response.status_code} ({duration:.0f}ms)")
    
    return response


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def citation_to_dict(citation: Citation) -> dict:
    """Convert Citation object to dictionary."""
    return {
        "id": citation.id,
        "title": citation.title,
        "authors": citation.authors,
        "year": citation.year,
        "venue": citation.venue,
        "citation_count": citation.citation_count,
        "url": citation.url,
        "abstract": citation.abstract,
        "source_api": citation.source_api,
    }


def topic_analysis_to_dict(ta: TopicAnalysis) -> dict:
    """Convert TopicAnalysis object to dictionary."""
    return {
        "topic_complexity": ta.topic_complexity,
        "estimated_literature_size": ta.estimated_literature_size,
        "field_maturity": ta.field_maturity,
        "interdisciplinary_score": ta.interdisciplinary_score,
        "recommended_query_count": ta.recommended_query_count,
        "recommended_papers_per_source": ta.recommended_papers_per_source,
        "search_dimensions": ta.search_dimensions,
        "related_fields": ta.related_fields,
        "key_terms": ta.key_terms,
        "focus_areas": ta.focus_areas,
        "expected_gap_types": ta.expected_gap_types,
    }


# =============================================================================
# EXPORT HELPER FUNCTIONS
# =============================================================================

def format_citation_apa(citation: dict) -> str:
    """Format citation in APA style."""
    authors = citation.get("authors", [])
    if len(authors) == 0:
        author_str = "Unknown"
    elif len(authors) == 1:
        author_str = authors[0]
    elif len(authors) == 2:
        author_str = f"{authors[0]} & {authors[1]}"
    else:
        author_str = f"{authors[0]} et al."
    
    year = citation.get("year", "n.d.")
    title = citation.get("title", "Untitled")
    venue = citation.get("venue", "")
    
    if venue:
        return f"{author_str} ({year}). {title}. *{venue}*."
    return f"{author_str} ({year}). {title}."


def format_citation_mla(citation: dict) -> str:
    """Format citation in MLA style."""
    authors = citation.get("authors", [])
    if len(authors) == 0:
        author_str = "Unknown"
    elif len(authors) == 1:
        # Last name, First name format
        parts = authors[0].split()
        if len(parts) >= 2:
            author_str = f"{parts[-1]}, {' '.join(parts[:-1])}"
        else:
            author_str = authors[0]
    else:
        parts = authors[0].split()
        if len(parts) >= 2:
            author_str = f"{parts[-1]}, {' '.join(parts[:-1])}, et al."
        else:
            author_str = f"{authors[0]}, et al."
    
    title = citation.get("title", "Untitled")
    venue = citation.get("venue", "")
    year = citation.get("year", "n.d.")
    
    if venue:
        return f'{author_str}. "{title}." *{venue}*, {year}.'
    return f'{author_str}. "{title}." {year}.'


def format_citation_chicago(citation: dict) -> str:
    """Format citation in Chicago style."""
    authors = citation.get("authors", [])
    if len(authors) == 0:
        author_str = "Unknown"
    elif len(authors) == 1:
        author_str = authors[0]
    elif len(authors) <= 3:
        author_str = ", ".join(authors[:-1]) + ", and " + authors[-1]
    else:
        author_str = f"{authors[0]} et al."
    
    title = citation.get("title", "Untitled")
    venue = citation.get("venue", "")
    year = citation.get("year", "n.d.")
    
    if venue:
        return f'{author_str}. "{title}." {venue} ({year}).'
    return f'{author_str}. "{title}." {year}.'


def format_citation_harvard(citation: dict) -> str:
    """Format citation in Harvard style."""
    authors = citation.get("authors", [])
    if len(authors) == 0:
        author_str = "Unknown"
    elif len(authors) == 1:
        parts = authors[0].split()
        author_str = parts[-1] if parts else authors[0]
    elif len(authors) == 2:
        parts1 = authors[0].split()
        parts2 = authors[1].split()
        author_str = f"{parts1[-1] if parts1 else authors[0]} and {parts2[-1] if parts2 else authors[1]}"
    else:
        parts = authors[0].split()
        author_str = f"{parts[-1] if parts else authors[0]} et al."
    
    year = citation.get("year", "n.d.")
    title = citation.get("title", "Untitled")
    venue = citation.get("venue", "")
    
    if venue:
        return f"{author_str} ({year}) '{title}', *{venue}*."
    return f"{author_str} ({year}) '{title}'."


def format_citation_ieee(citation: dict, index: int) -> str:
    """Format citation in IEEE style."""
    authors = citation.get("authors", [])
    if len(authors) == 0:
        author_str = "Unknown"
    elif len(authors) <= 3:
        formatted = []
        for author in authors:
            parts = author.split()
            if len(parts) >= 2:
                initials = "".join(p[0] + "." for p in parts[:-1])
                formatted.append(f"{initials} {parts[-1]}")
            else:
                formatted.append(author)
        author_str = ", ".join(formatted)
    else:
        parts = authors[0].split()
        if len(parts) >= 2:
            initials = "".join(p[0] + "." for p in parts[:-1])
            author_str = f"{initials} {parts[-1]} et al."
        else:
            author_str = f"{authors[0]} et al."
    
    title = citation.get("title", "Untitled")
    venue = citation.get("venue", "")
    year = citation.get("year", "n.d.")
    
    if venue:
        return f'[{index}] {author_str}, "{title}," *{venue}*, {year}.'
    return f'[{index}] {author_str}, "{title}," {year}.'


def format_citation(citation: dict, style: CitationStyle, index: int = 1) -> str:
    """Format a citation in the specified style."""
    if style == CitationStyle.APA:
        return format_citation_apa(citation)
    elif style == CitationStyle.MLA:
        return format_citation_mla(citation)
    elif style == CitationStyle.CHICAGO:
        return format_citation_chicago(citation)
    elif style == CitationStyle.HARVARD:
        return format_citation_harvard(citation)
    elif style == CitationStyle.IEEE:
        return format_citation_ieee(citation, index)
    return format_citation_apa(citation)


def generate_bibtex(citations: list[dict]) -> str:
    """Generate BibTeX format for all citations."""
    entries = []
    for i, citation in enumerate(citations):
        # Generate a unique key
        authors = citation.get("authors", ["unknown"])
        first_author = authors[0].split()[-1] if authors else "unknown"
        year = citation.get("year", "")
        key = f"{first_author.lower()}{year}_{i+1}"
        
        # Build BibTeX entry
        entry_type = "article"  # Default to article
        
        entry_lines = [f"@{entry_type}{{{key},"]
        entry_lines.append(f'  title = {{{citation.get("title", "Untitled")}}},')
        
        if authors:
            author_str = " and ".join(authors)
            entry_lines.append(f'  author = {{{author_str}}},')
        
        if year:
            entry_lines.append(f'  year = {{{year}}},')
        
        if citation.get("venue"):
            entry_lines.append(f'  journal = {{{citation.get("venue")}}},')
        
        if citation.get("url"):
            entry_lines.append(f'  url = {{{citation.get("url")}}},')
        
        if citation.get("abstract"):
            # Escape special characters in abstract
            abstract = citation.get("abstract", "").replace("{", "\\{").replace("}", "\\}")
            entry_lines.append(f'  abstract = {{{abstract}}},')
        
        entry_lines.append("}")
        entries.append("\n".join(entry_lines))
    
    return "\n\n".join(entries)


def generate_ris(citations: list[dict]) -> str:
    """Generate RIS format for all citations."""
    entries = []
    for citation in citations:
        entry_lines = ["TY  - JOUR"]  # Default to journal article
        
        entry_lines.append(f"TI  - {citation.get('title', 'Untitled')}")
        
        for author in citation.get("authors", []):
            entry_lines.append(f"AU  - {author}")
        
        if citation.get("year"):
            entry_lines.append(f"PY  - {citation.get('year')}")
        
        if citation.get("venue"):
            entry_lines.append(f"JO  - {citation.get('venue')}")
        
        if citation.get("abstract"):
            entry_lines.append(f"AB  - {citation.get('abstract')}")
        
        if citation.get("url"):
            entry_lines.append(f"UR  - {citation.get('url')}")
        
        if citation.get("source_api"):
            entry_lines.append(f"DB  - {citation.get('source_api')}")
        
        entry_lines.append("ER  - ")
        entries.append("\n".join(entry_lines))
    
    return "\n\n".join(entries)


def generate_docx_content(analysis: AnalysisResponse, style: CitationStyle) -> bytes:
    """Generate DOCX file content for an analysis."""
    try:
        from docx import Document
        from docx.shared import Pt, Inches
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        import io
        
        doc = Document()
        
        # Title
        title = doc.add_heading("Research Gap Analysis Report", 0)
        title.alignment = WD_ALIGN_PARAGRAPH.CENTER
        
        # Query
        doc.add_heading("Research Topic", level=1)
        doc.add_paragraph(analysis.query)
        
        # Topic Analysis
        if analysis.topic_analysis:
            doc.add_heading("Topic Analysis", level=1)
            ta = analysis.topic_analysis
            doc.add_paragraph(f"Complexity: {ta.get('topic_complexity', 'N/A')}")
            doc.add_paragraph(f"Literature Size: {ta.get('estimated_literature_size', 'N/A')}")
            doc.add_paragraph(f"Field Maturity: {ta.get('field_maturity', 'N/A')}")
        
        # Report Content
        if analysis.report:
            doc.add_heading("Analysis Report", level=1)
            # Split by paragraphs and add to document
            for paragraph in analysis.report.split("\n\n"):
                # Skip markdown headers and convert to plain text
                clean_para = paragraph.strip()
                if clean_para.startswith("#"):
                    # Convert markdown headers to headings
                    level = clean_para.count("#", 0, 6)
                    text = clean_para.lstrip("#").strip()
                    doc.add_heading(text, level=min(level, 4))
                elif clean_para:
                    doc.add_paragraph(clean_para)
        
        # References
        if analysis.citations:
            doc.add_heading("References", level=1)
            for i, citation in enumerate(analysis.citations, 1):
                formatted = format_citation(citation, style, i)
                para = doc.add_paragraph()
                para.add_run(formatted).font.size = Pt(10)
        
        # Save to bytes
        buffer = io.BytesIO()
        doc.save(buffer)
        buffer.seek(0)
        return buffer.read()
        
    except ImportError:
        # Fallback if python-docx is not installed
        raise HTTPException(
            status_code=500, 
            detail="DOCX export requires python-docx. Install with: pip install python-docx"
        )


def run_analysis_sync(analysis_id: str, query: str, max_iterations: int):
    """
    Synchronous version of run_analysis that can be run in a thread.
    This prevents blocking the async event loop.
    """
    logger.info("=" * 60)
    logger.info(f"🔬 STARTING NEW ANALYSIS")
    logger.info(f"   ID: {analysis_id}")
    logger.info(f"   Query: {query}")
    logger.info(f"   Max iterations: {max_iterations}")
    logger.info("=" * 60)
    
    start_time = datetime.now()
    
    try:
        # Initialize progress
        analysis_progress[analysis_id] = []
        
        # Update status
        analyses[analysis_id].status = "running"
        logger.info(f"[{analysis_id[:8]}] Status changed to: running")
        
        # Track what stages we've already notified about
        notified_stages = set()
        
        # Build agent and initial state
        logger.info(f"[{analysis_id[:8]}] Building LangGraph agent...")
        graph = build_research_gap_agent()
        initial_state = create_initial_state(
            user_query=query,
            max_iterations=max_iterations,
        )
        logger.info(f"[{analysis_id[:8]}] Agent built successfully")
        
        # Run the graph with streaming
        final_state = None
        logger.info(f"[{analysis_id[:8]}] Starting graph execution...")
        for event in graph.stream(initial_state, stream_mode="values"):
            final_state = event
            
            # Track topic analysis
            if event.get('topic_analysis') and 'topic_analysis' not in notified_stages:
                ta = event['topic_analysis']
                analyses[analysis_id].topic_analysis = topic_analysis_to_dict(ta)
                
                logger.info(f"[{analysis_id[:8]}] 📊 TOPIC ANALYSIS COMPLETE")
                logger.info(f"   ├─ Complexity: {ta.topic_complexity}")
                logger.info(f"   ├─ Literature size: {ta.estimated_literature_size}")
                logger.info(f"   ├─ Field maturity: {ta.field_maturity}")
                logger.info(f"   ├─ Interdisciplinary: {ta.interdisciplinary_score:.2f}")
                logger.info(f"   ├─ Recommended queries: {ta.recommended_query_count}")
                logger.info(f"   └─ Papers per source: {ta.recommended_papers_per_source}")
                
                # Detailed topic analysis output
                analysis_data = [
                    f"Complexity: {ta.topic_complexity}",
                    f"Literature size: {ta.estimated_literature_size}",
                    f"Field maturity: {ta.field_maturity}",
                    f"Interdisciplinary score: {ta.interdisciplinary_score:.2f}",
                    f"Recommended queries: {ta.recommended_query_count}",
                    f"Papers per source: {ta.recommended_papers_per_source}",
                ]
                if ta.search_dimensions:
                    analysis_data.append(f"Dimensions: {', '.join(ta.search_dimensions)}")
                if ta.key_terms:
                    analysis_data.append(f"Key terms: {', '.join(ta.key_terms[:5])}")
                if ta.related_fields:
                    analysis_data.append(f"Related fields: {', '.join(ta.related_fields[:3])}")
                
                analysis_progress[analysis_id].append({
                    "timestamp": datetime.now().isoformat(),
                    "type": "progress",
                    "stage": "topic_analysis",
                    "message": f"Topic analyzed: {ta.topic_complexity} complexity, recommending {ta.recommended_query_count} search queries",
                    "data": analysis_data,
                })
                notified_stages.add('topic_analysis')
            
            # Track search queries
            if event.get('search_queries') and 'search_queries' not in notified_stages:
                queries = event['search_queries']
                analyses[analysis_id].search_queries = queries
                
                logger.info(f"[{analysis_id[:8]}] 🔍 SEARCH QUERIES GENERATED: {len(queries)}")
                for i, q in enumerate(queries[:5], 1):
                    logger.info(f"   {i}. {q}")
                if len(queries) > 5:
                    logger.info(f"   ... and {len(queries) - 5} more queries")
                
                analysis_progress[analysis_id].append({
                    "timestamp": datetime.now().isoformat(),
                    "type": "progress",
                    "stage": "search_queries",
                    "message": f"Generated {len(queries)} diverse search queries to maximize coverage",
                    "data": queries,  # Show all generated queries
                })
                notified_stages.add('search_queries')
            
            # Track paper collection
            if event.get('citations'):
                citations = event['citations']
                analyses[analysis_id].papers_count = len(citations)
                analyses[analysis_id].citations = [citation_to_dict(c) for c in citations]
                
                # Only send collecting update once (not on every citation update)
                if 'collecting' not in notified_stages:
                    # Group papers by source
                    source_counts = {}
                    for c in citations:
                        source = c.source_api
                        source_counts[source] = source_counts.get(source, 0) + 1
                    
                    logger.info(f"[{analysis_id[:8]}] 📚 PAPERS COLLECTED: {len(citations)} total")
                    for src, cnt in source_counts.items():
                        logger.info(f"   ├─ {src}: {cnt} papers")
                    
                    # Format paper titles for display
                    paper_titles = [
                        f"[{c.source_api}] {c.title[:80]}{'...' if len(c.title) > 80 else ''}" 
                        for c in citations[:15]  # Show up to 15 papers
                    ]
                    if len(citations) > 15:
                        paper_titles.append(f"... and {len(citations) - 15} more papers")
                    
                    source_summary = ", ".join([f"{src}: {cnt}" for src, cnt in source_counts.items()])
                    
                    analysis_progress[analysis_id].append({
                        "timestamp": datetime.now().isoformat(),
                        "type": "progress",
                        "stage": "collecting",
                        "message": f"Collected {len(citations)} papers from scholarly APIs ({source_summary})",
                        "data": paper_titles,
                    })
                    notified_stages.add('collecting')
            
            # Track literature review
            if event.get('literature_review') and 'literature_review' not in notified_stages:
                logger.info(f"[{analysis_id[:8]}] 📖 LITERATURE REVIEW COMPLETE")
                lit_review = event['literature_review']
                
                # Extract key themes if available
                review_summary = []
                if hasattr(lit_review, 'main_themes') and lit_review.main_themes:
                    review_summary.extend([f"Theme: {theme}" for theme in lit_review.main_themes[:5]])
                if hasattr(lit_review, 'key_findings') and lit_review.key_findings:
                    review_summary.extend([f"Finding: {finding[:100]}..." for finding in lit_review.key_findings[:3]])
                if hasattr(lit_review, 'methodological_trends') and lit_review.methodological_trends:
                    review_summary.extend([f"Method trend: {trend}" for trend in lit_review.methodological_trends[:3]])
                
                if not review_summary:
                    review_summary = ["Literature synthesis completed", "Key themes extracted", "Methodological trends analyzed"]
                
                analysis_progress[analysis_id].append({
                    "timestamp": datetime.now().isoformat(),
                    "type": "progress",
                    "stage": "literature_review",
                    "message": "Synthesized literature review from collected papers",
                    "data": review_summary,
                })
                notified_stages.add('literature_review')
            
            # Track gap identification
            if event.get('identified_gaps') and 'gaps' not in notified_stages:
                gaps = event['identified_gaps']
                analyses[analysis_id].gaps_count = len(gaps)
                
                logger.info(f"[{analysis_id[:8]}] 🎯 RESEARCH GAPS IDENTIFIED: {len(gaps)}")
                for i, gap in enumerate(gaps[:5], 1):
                    logger.info(f"   {i}. [{gap.gap_type}] {gap.title[:50]}...")
                if len(gaps) > 5:
                    logger.info(f"   ... and {len(gaps) - 5} more gaps")
                
                # Format gap types for display
                gap_summaries = []
                for gap in gaps[:10]:  # Show up to 10 gaps
                    gap_type = gap.gap_type.replace('_', ' ').title()
                    gap_title = gap.title[:60] + '...' if len(gap.title) > 60 else gap.title
                    confidence = f"({gap.confidence_score:.0%})" if hasattr(gap, 'confidence_score') and gap.confidence_score else ""
                    gap_summaries.append(f"[{gap_type}] {gap_title} {confidence}")
                
                if len(gaps) > 10:
                    gap_summaries.append(f"... and {len(gaps) - 10} more gaps identified")
                
                analysis_progress[analysis_id].append({
                    "timestamp": datetime.now().isoformat(),
                    "type": "progress",
                    "stage": "gaps",
                    "message": f"Identified {len(gaps)} research gaps across multiple categories",
                    "data": gap_summaries,
                })
                notified_stages.add('gaps')
            
            # Track report generation
            if event.get('final_report') and 'complete' not in notified_stages:
                analyses[analysis_id].report = event['final_report']
                
                # Estimate report stats
                report = event['final_report']
                word_count = len(report.split())
                section_count = report.count('##')
                
                logger.info(f"[{analysis_id[:8]}] 📝 REPORT GENERATED")
                logger.info(f"   ├─ Words: ~{word_count:,}")
                logger.info(f"   ├─ Sections: {section_count}")
                logger.info(f"   ├─ Papers: {analyses[analysis_id].papers_count}")
                logger.info(f"   └─ Gaps: {analyses[analysis_id].gaps_count}")
                
                analysis_progress[analysis_id].append({
                    "timestamp": datetime.now().isoformat(),
                    "type": "progress",
                    "stage": "complete",
                    "message": f"Generated comprehensive research report (~{word_count:,} words, {section_count} sections)",
                    "data": [
                        f"Report length: ~{word_count:,} words",
                        f"Sections: {section_count}",
                        f"Papers analyzed: {analyses[analysis_id].papers_count}",
                        f"Gaps identified: {analyses[analysis_id].gaps_count}",
                        "Analysis complete - view report tab",
                    ],
                })
                notified_stages.add('complete')
        
        # Mark as complete
        analyses[analysis_id].status = "completed"
        analyses[analysis_id].completed_at = datetime.now().isoformat()
        
        # Store the final state for follow-up Q&A
        if final_state:
            analysis_states[analysis_id] = final_state
        
        # Calculate total duration
        duration = (datetime.now() - start_time).total_seconds()
        
        logger.info("=" * 60)
        logger.info(f"✅ ANALYSIS COMPLETE")
        logger.info(f"   ID: {analysis_id}")
        logger.info(f"   Duration: {duration:.1f}s")
        logger.info(f"   Papers: {analyses[analysis_id].papers_count}")
        logger.info(f"   Gaps: {analyses[analysis_id].gaps_count}")
        logger.info("=" * 60)
        
        # Save report to file
        output_dir = Path(__file__).parent.parent / "outputs"
        output_dir.mkdir(exist_ok=True)
        safe_query = "".join(c if c.isalnum() or c in (' ', '-', '_') else '_' for c in query)[:50]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = output_dir / f"research_gaps_{safe_query}_{timestamp}.md"
        
        if analyses[analysis_id].report:
            with open(filepath, 'w') as f:
                f.write(f"# Research Gap Analysis\n\n")
                f.write(f"**Query:** {query}\n\n")
                f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                f.write("---\n\n")
                f.write(analyses[analysis_id].report)
            logger.info(f"[{analysis_id[:8]}] Report saved to: {filepath}")
        
    except Exception as e:
        duration = (datetime.now() - start_time).total_seconds()
        logger.error("=" * 60)
        logger.error(f"❌ ANALYSIS FAILED")
        logger.error(f"   ID: {analysis_id}")
        logger.error(f"   Duration: {duration:.1f}s")
        logger.error(f"   Error: {str(e)}")
        logger.error("=" * 60)
        import traceback
        logger.error(traceback.format_exc())
        
        analyses[analysis_id].status = "failed"
        analyses[analysis_id].error = str(e)
        analysis_progress[analysis_id].append({
            "timestamp": datetime.now().isoformat(),
            "type": "error",
            "stage": "error",
            "message": f"Analysis failed: {str(e)}",
            "data": [str(e)],
        })


# Create a thread pool executor for running blocking operations
executor = ThreadPoolExecutor(max_workers=4)


async def run_analysis(analysis_id: str, query: str, max_iterations: int):
    """
    Async wrapper that runs the synchronous analysis in a thread pool.
    This prevents blocking the FastAPI event loop while the analysis runs.
    """
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(
        executor,
        run_analysis_sync,
        analysis_id,
        query,
        max_iterations
    )


# =============================================================================
# API ENDPOINTS
# =============================================================================

@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "status": "ok",
        "service": "Research Gap Finder API",
        "version": "2.0.0",
    }


@app.get("/api/health")
async def health_check():
    """Detailed health check."""
    openai_key = bool(os.getenv("OPENAI_API_KEY"))
    anthropic_key = bool(os.getenv("ANTHROPIC_API_KEY"))
    
    return {
        "status": "healthy" if (openai_key or anthropic_key) else "degraded",
        "api_keys": {
            "openai": openai_key,
            "anthropic": anthropic_key,
        },
        "model": os.getenv("MODEL_NAME", "gpt-4o"),
    }


@app.get("/api/logs")
async def get_logs(lines: int = 100, level: str = "all"):
    """
    Get recent backend logs.
    
    Args:
        lines: Number of log lines to return (default 100, max 1000)
        level: Filter by log level (all, info, warning, error, debug)
    """
    lines = min(lines, 1000)
    log_file = logs_dir / "api.log"
    
    logs = []
    if log_file.exists():
        try:
            with open(log_file, 'r') as f:
                all_lines = f.readlines()
                recent_lines = all_lines[-lines:] if len(all_lines) > lines else all_lines
                
                for line in recent_lines:
                    line = line.strip()
                    if not line:
                        continue
                    
                    # Parse log level
                    log_level = "info"
                    if "| ERROR" in line or "❌" in line:
                        log_level = "error"
                    elif "| WARNING" in line or "⚠️" in line:
                        log_level = "warning"
                    elif "| DEBUG" in line:
                        log_level = "debug"
                    
                    # Filter by level
                    if level != "all" and log_level != level:
                        continue
                    
                    logs.append({
                        "message": line,
                        "level": log_level,
                    })
        except Exception as e:
            logger.error(f"Error reading logs: {e}")
    
    return {
        "logs": logs,
        "total": len(logs),
        "file": str(log_file),
    }


@app.get("/api/logs/stream")
async def stream_logs():
    """Stream logs in real-time via Server-Sent Events."""
    log_file = logs_dir / "api.log"
    
    async def event_generator() -> AsyncGenerator[str, None]:
        last_position = 0
        if log_file.exists():
            last_position = log_file.stat().st_size
        
        while True:
            if log_file.exists():
                current_size = log_file.stat().st_size
                if current_size > last_position:
                    with open(log_file, 'r') as f:
                        f.seek(last_position)
                        new_lines = f.readlines()
                        for line in new_lines:
                            line = line.strip()
                            if line:
                                yield f"data: {json.dumps({'message': line})}\n\n"
                        last_position = f.tell()
            
            await asyncio.sleep(0.5)
    
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )


@app.post("/api/analyze", response_model=AnalysisResponse)
async def start_analysis(request: AnalysisRequest, background_tasks: BackgroundTasks):
    """Start a new research gap analysis."""
    # Create analysis record
    analysis_id = str(uuid.uuid4())
    
    logger.info(f"📥 New analysis request received")
    logger.info(f"   ID: {analysis_id}")
    logger.info(f"   Query: {request.query[:100]}{'...' if len(request.query) > 100 else ''}")
    logger.info(f"   Max iterations: {request.max_iterations}")
    
    analysis = AnalysisResponse(
        id=analysis_id,
        query=request.query,
        status="pending",
        created_at=datetime.now().isoformat(),
    )
    analyses[analysis_id] = analysis
    
    # Start background task
    background_tasks.add_task(run_analysis, analysis_id, request.query, request.max_iterations)
    
    return analysis


@app.get("/api/analyze/{analysis_id}", response_model=AnalysisResponse)
async def get_analysis(analysis_id: str):
    """Get analysis status and results."""
    if analysis_id not in analyses:
        raise HTTPException(status_code=404, detail="Analysis not found")
    return analyses[analysis_id]


@app.get("/api/analyze/{analysis_id}/stream")
async def stream_progress(analysis_id: str):
    """Stream analysis progress via Server-Sent Events."""
    if analysis_id not in analyses:
        raise HTTPException(status_code=404, detail="Analysis not found")
    
    async def event_generator() -> AsyncGenerator[str, None]:
        last_index = 0
        
        while True:
            # Check for new progress updates
            if analysis_id in analysis_progress:
                progress = analysis_progress[analysis_id]
                
                # Send any new updates
                while last_index < len(progress):
                    update = progress[last_index]
                    yield f"data: {json.dumps(update)}\n\n"
                    last_index += 1
            
            # Check if analysis is complete
            if analysis_id in analyses:
                status = analyses[analysis_id].status
                if status in ["completed", "failed"]:
                    yield f"data: {json.dumps({'type': 'done', 'status': status})}\n\n"
                    break
            
            await asyncio.sleep(0.5)
    
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )


@app.get("/api/history", response_model=list[HistoryItem])
async def get_history():
    """Get search history."""
    history = []
    for analysis in analyses.values():
        history.append(HistoryItem(
            id=analysis.id,
            query=analysis.query,
            status=analysis.status,
            papers_count=analysis.papers_count,
            gaps_count=analysis.gaps_count,
            created_at=analysis.created_at,
            completed_at=analysis.completed_at,
        ))
    
    # Sort by created_at descending
    history.sort(key=lambda x: x.created_at, reverse=True)
    return history


@app.delete("/api/history/{analysis_id}")
async def delete_history_item(analysis_id: str):
    """Delete a history item."""
    if analysis_id not in analyses:
        raise HTTPException(status_code=404, detail="Analysis not found")
    
    del analyses[analysis_id]
    if analysis_id in analysis_progress:
        del analysis_progress[analysis_id]
    
    return {"status": "deleted"}


@app.delete("/api/history")
async def clear_history():
    """Clear all history."""
    analyses.clear()
    analysis_progress.clear()
    analysis_states.clear()
    followup_history.clear()
    return {"status": "cleared"}


@app.post("/api/analyze/{analysis_id}/followup", response_model=FollowupResponse)
async def ask_followup_question(analysis_id: str, request: FollowupRequest):
    """Ask a follow-up question about a completed analysis."""
    if analysis_id not in analyses:
        raise HTTPException(status_code=404, detail="Analysis not found")
    
    if analyses[analysis_id].status != "completed":
        raise HTTPException(status_code=400, detail="Analysis is not yet complete")
    
    if analysis_id not in analysis_states:
        raise HTTPException(status_code=400, detail="Analysis state not available for follow-up questions")
    
    try:
        # Get the stored state
        state = analysis_states[analysis_id]
        
        # Use the ask_followup function to get an answer
        result = ask_followup(state, request.question)
        
        # Get the answer from the result
        answers = result.get('followup_answers', [])
        if not answers:
            raise HTTPException(status_code=500, detail="Failed to generate answer")
        
        latest_answer = answers[-1]
        
        # Store in history first to get the turn index
        if analysis_id not in followup_history:
            followup_history[analysis_id] = []
        
        turn_index = len(followup_history[analysis_id])
        
        # Create response with timestamp and turn index
        response = FollowupResponse(
            question=latest_answer.question,
            answer=latest_answer.answer,
            citations_used=latest_answer.citations_used,
            confidence=latest_answer.confidence,
            related_gaps=latest_answer.related_gaps,
            timestamp=datetime.now().isoformat(),
            turn_index=turn_index,
        )
        
        followup_history[analysis_id].append(response)
        
        # Update the stored state with the new Q&A
        analysis_states[analysis_id] = {**state, **result}
        
        return response
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing question: {str(e)}")


@app.get("/api/analyze/{analysis_id}/followup", response_model=list[FollowupResponse])
async def get_followup_history(analysis_id: str):
    """Get the follow-up Q&A history for an analysis."""
    if analysis_id not in analyses:
        raise HTTPException(status_code=404, detail="Analysis not found")
    
    return followup_history.get(analysis_id, [])


# Conversation state snapshots for time travel
conversation_snapshots: dict[str, list[dict]] = {}


@app.post("/api/analyze/{analysis_id}/followup/revert/{turn_index}")
async def revert_conversation(analysis_id: str, turn_index: int):
    """
    Revert the conversation to a specific turn index (time travel).
    
    This allows users to go back to a previous state and ask different questions.
    """
    if analysis_id not in analyses:
        raise HTTPException(status_code=404, detail="Analysis not found")
    
    history = followup_history.get(analysis_id, [])
    
    if turn_index < 0 or turn_index >= len(history):
        raise HTTPException(status_code=400, detail="Invalid turn index")
    
    # Store the full history as a snapshot before reverting
    if analysis_id not in conversation_snapshots:
        conversation_snapshots[analysis_id] = []
    
    # Save current state as a snapshot
    conversation_snapshots[analysis_id].append({
        "timestamp": datetime.now().isoformat(),
        "history": list(history),
        "reverted_to": turn_index,
    })
    
    # Revert to the specified turn
    followup_history[analysis_id] = history[:turn_index + 1]
    
    # Also update the analysis state to remove future Q&A context
    if analysis_id in analysis_states:
        state = analysis_states[analysis_id]
        # Trim the followup_answers in the state
        current_answers = list(state.get('followup_answers', []))
        current_questions = list(state.get('followup_questions', []))
        
        analysis_states[analysis_id] = {
            **state,
            'followup_answers': current_answers[:turn_index + 1],
            'followup_questions': current_questions[:turn_index + 1],
        }
    
    return {
        "status": "reverted",
        "turn_index": turn_index,
        "remaining_turns": len(followup_history[analysis_id]),
    }


@app.get("/api/analyze/{analysis_id}/conversation/snapshots")
async def get_conversation_snapshots(analysis_id: str):
    """Get all saved conversation snapshots (previous states before reverts)."""
    if analysis_id not in analyses:
        raise HTTPException(status_code=404, detail="Analysis not found")
    
    return conversation_snapshots.get(analysis_id, [])


@app.post("/api/analyze/{analysis_id}/conversation/restore/{snapshot_index}")
async def restore_from_snapshot(analysis_id: str, snapshot_index: int):
    """Restore conversation from a saved snapshot."""
    if analysis_id not in analyses:
        raise HTTPException(status_code=404, detail="Analysis not found")
    
    snapshots = conversation_snapshots.get(analysis_id, [])
    
    if snapshot_index < 0 or snapshot_index >= len(snapshots):
        raise HTTPException(status_code=400, detail="Invalid snapshot index")
    
    snapshot = snapshots[snapshot_index]
    
    # Restore the history from the snapshot
    followup_history[analysis_id] = snapshot["history"]
    
    # Also restore the state
    if analysis_id in analysis_states:
        state = analysis_states[analysis_id]
        analysis_states[analysis_id] = {
            **state,
            'followup_answers': [
                FollowupAnswer(
                    question=h.question,
                    answer=h.answer,
                    citations_used=h.citations_used,
                    confidence=h.confidence,
                    related_gaps=h.related_gaps,
                )
                for h in snapshot["history"]
            ],
        }
    
    return {
        "status": "restored",
        "snapshot_index": snapshot_index,
        "restored_turns": len(snapshot["history"]),
    }


@app.get("/api/analyze/{analysis_id}/export")
async def export_analysis(
    analysis_id: str, 
    format: ExportFormat = ExportFormat.BIBTEX,
    style: CitationStyle = CitationStyle.APA,
):
    """
    Export analysis results in various formats.
    
    - **bibtex**: BibTeX format for citation managers
    - **ris**: RIS format for reference managers
    - **markdown**: Full report in Markdown format
    - **docx**: Microsoft Word document with formatted citations
    - **json**: Raw JSON data of the analysis
    """
    if analysis_id not in analyses:
        raise HTTPException(status_code=404, detail="Analysis not found")
    
    analysis = analyses[analysis_id]
    
    if analysis.status != "completed":
        raise HTTPException(status_code=400, detail="Analysis is not yet complete")
    
    # Safe filename base
    safe_query = "".join(c if c.isalnum() or c in (' ', '-', '_') else '_' for c in analysis.query)[:40]
    timestamp = datetime.now().strftime("%Y%m%d")
    
    if format == ExportFormat.BIBTEX:
        content = generate_bibtex(analysis.citations)
        filename = f"research_gaps_{safe_query}_{timestamp}.bib"
        return Response(
            content=content,
            media_type="application/x-bibtex",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'}
        )
    
    elif format == ExportFormat.RIS:
        content = generate_ris(analysis.citations)
        filename = f"research_gaps_{safe_query}_{timestamp}.ris"
        return Response(
            content=content,
            media_type="application/x-research-info-systems",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'}
        )
    
    elif format == ExportFormat.MARKDOWN:
        # Build formatted markdown with styled references
        content_parts = [
            f"# Research Gap Analysis: {analysis.query}\n",
            f"*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}*\n",
            f"*Papers Analyzed: {analysis.papers_count} | Gaps Identified: {analysis.gaps_count}*\n",
            "---\n",
        ]
        
        if analysis.report:
            content_parts.append(analysis.report)
        
        content_parts.append("\n\n---\n\n## References\n\n")
        for i, citation in enumerate(analysis.citations, 1):
            formatted = format_citation(citation, style, i)
            url = citation.get("url", "")
            if url:
                content_parts.append(f"{i}. {formatted} [Link]({url})\n")
            else:
                content_parts.append(f"{i}. {formatted}\n")
        
        content = "\n".join(content_parts)
        filename = f"research_gaps_{safe_query}_{timestamp}.md"
        return Response(
            content=content,
            media_type="text/markdown",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'}
        )
    
    elif format == ExportFormat.DOCX:
        content = generate_docx_content(analysis, style)
        filename = f"research_gaps_{safe_query}_{timestamp}.docx"
        return Response(
            content=content,
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'}
        )
    
    elif format == ExportFormat.JSON:
        # Export full analysis data as JSON
        data = {
            "id": analysis.id,
            "query": analysis.query,
            "topic_analysis": analysis.topic_analysis,
            "search_queries": analysis.search_queries,
            "papers_count": analysis.papers_count,
            "gaps_count": analysis.gaps_count,
            "report": analysis.report,
            "citations": analysis.citations,
            "created_at": analysis.created_at,
            "completed_at": analysis.completed_at,
            "citation_style": style.value,
            "formatted_citations": [
                format_citation(c, style, i) for i, c in enumerate(analysis.citations, 1)
            ]
        }
        filename = f"research_gaps_{safe_query}_{timestamp}.json"
        return Response(
            content=json.dumps(data, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'}
        )


@app.get("/api/export/formats")
async def get_export_formats():
    """Get available export formats and citation styles."""
    return {
        "formats": [
            {"id": "bibtex", "name": "BibTeX", "extension": ".bib", "description": "For LaTeX and citation managers"},
            {"id": "ris", "name": "RIS", "extension": ".ris", "description": "For Zotero, Mendeley, EndNote"},
            {"id": "markdown", "name": "Markdown", "extension": ".md", "description": "Formatted text with references"},
            {"id": "docx", "name": "Word Document", "extension": ".docx", "description": "Microsoft Word format"},
            {"id": "json", "name": "JSON", "extension": ".json", "description": "Raw data export"},
        ],
        "styles": [
            {"id": "apa", "name": "APA 7th Edition", "description": "American Psychological Association"},
            {"id": "mla", "name": "MLA 9th Edition", "description": "Modern Language Association"},
            {"id": "chicago", "name": "Chicago", "description": "Chicago Manual of Style"},
            {"id": "harvard", "name": "Harvard", "description": "Author-date system"},
            {"id": "ieee", "name": "IEEE", "description": "Numbered citation style"},
        ]
    }


# =============================================================================
# ADVANCED EXPORT ENDPOINTS
# =============================================================================

@app.get("/api/analyze/{analysis_id}/export/citation-network")
async def export_citation_network(analysis_id: str):
    """
    Export citation network data for visualization.
    
    Returns a graph structure with nodes (papers) and edges (citation relationships).
    Useful for creating network visualizations with D3.js, vis.js, or similar libraries.
    """
    if analysis_id not in analyses:
        raise HTTPException(status_code=404, detail="Analysis not found")
    
    analysis = analyses[analysis_id]
    
    if analysis.status != "completed":
        raise HTTPException(status_code=400, detail="Analysis is not yet complete")
    
    # Build network data
    nodes = []
    edges = []
    
    for i, citation in enumerate(analysis.citations):
        # Create node for each paper
        node = {
            "id": citation.get("id", f"paper_{i}"),
            "label": citation.get("title", "Untitled")[:50] + "...",
            "title": citation.get("title", "Untitled"),
            "year": citation.get("year"),
            "citations": citation.get("citation_count", 0),
            "source": citation.get("source_api", "Unknown"),
            "group": citation.get("source_api", "Unknown"),  # For coloring by source
            "size": min(30, max(10, (citation.get("citation_count") or 0) // 10 + 10)),  # Size by citations
        }
        nodes.append(node)
    
    # Build edges based on year proximity and shared keywords (simplified approach)
    # In a full implementation, this would use actual citation data
    for i, n1 in enumerate(nodes):
        for j, n2 in enumerate(nodes[i+1:], i+1):
            # Connect papers from same year or adjacent years
            if n1.get("year") and n2.get("year"):
                year_diff = abs((n1.get("year") or 0) - (n2.get("year") or 0))
                if year_diff <= 2:
                    edges.append({
                        "source": n1["id"],
                        "target": n2["id"],
                        "weight": 1 / (year_diff + 1),
                        "type": "temporal",
                    })
    
    network_data = {
        "nodes": nodes,
        "edges": edges,
        "metadata": {
            "total_papers": len(nodes),
            "total_connections": len(edges),
            "sources": list(set(n["source"] for n in nodes)),
            "year_range": {
                "min": min((n["year"] for n in nodes if n["year"]), default=None),
                "max": max((n["year"] for n in nodes if n["year"]), default=None),
            },
        },
    }
    
    return network_data


@app.get("/api/analyze/{analysis_id}/export/research-timeline")
async def export_research_timeline(analysis_id: str):
    """
    Export research timeline data for visualization.
    
    Returns papers organized by year with milestone markers.
    Useful for creating timeline visualizations.
    """
    if analysis_id not in analyses:
        raise HTTPException(status_code=404, detail="Analysis not found")
    
    analysis = analyses[analysis_id]
    
    if analysis.status != "completed":
        raise HTTPException(status_code=400, detail="Analysis is not yet complete")
    
    # Group papers by year
    papers_by_year = {}
    for i, citation in enumerate(analysis.citations):
        year = citation.get("year")
        if year:
            if year not in papers_by_year:
                papers_by_year[year] = []
            papers_by_year[year].append({
                "id": citation.get("id", f"paper_{i}"),
                "title": citation.get("title", "Untitled"),
                "authors": citation.get("authors", [])[:3],
                "citations": citation.get("citation_count", 0),
                "source": citation.get("source_api", "Unknown"),
                "abstract": (citation.get("abstract") or "")[:200],
            })
    
    # Sort years and identify milestones (most cited paper per period)
    sorted_years = sorted(papers_by_year.keys())
    milestones = []
    
    if sorted_years:
        # Divide into eras
        year_range = sorted_years[-1] - sorted_years[0] + 1
        if year_range > 10:
            era_size = year_range // 3
        else:
            era_size = max(2, year_range // 2)
        
        current_era_start = sorted_years[0]
        while current_era_start <= sorted_years[-1]:
            era_end = min(current_era_start + era_size - 1, sorted_years[-1])
            era_papers = []
            for y in range(current_era_start, era_end + 1):
                era_papers.extend(papers_by_year.get(y, []))
            
            if era_papers:
                # Find most cited paper in this era
                most_cited = max(era_papers, key=lambda p: p.get("citations") or 0)
                milestones.append({
                    "era": f"{current_era_start}-{era_end}",
                    "milestone_paper": most_cited["title"],
                    "paper_count": len(era_papers),
                })
            
            current_era_start = era_end + 1
    
    timeline_data = {
        "query": analysis.query,
        "years": sorted_years,
        "papers_by_year": papers_by_year,
        "milestones": milestones,
        "summary": {
            "total_papers": len(analysis.citations),
            "year_range": {
                "start": sorted_years[0] if sorted_years else None,
                "end": sorted_years[-1] if sorted_years else None,
            },
            "papers_with_year": sum(len(p) for p in papers_by_year.values()),
            "most_prolific_year": max(papers_by_year.keys(), key=lambda y: len(papers_by_year[y])) if papers_by_year else None,
        },
    }
    
    return timeline_data


@app.get("/api/analyze/{analysis_id}/export/comparison-table")
async def export_comparison_table(analysis_id: str, max_papers: int = 20):
    """
    Export a comparison table of papers for visualization.
    
    Returns structured data for creating comparison tables.
    """
    if analysis_id not in analyses:
        raise HTTPException(status_code=404, detail="Analysis not found")
    
    analysis = analyses[analysis_id]
    
    if analysis.status != "completed":
        raise HTTPException(status_code=400, detail="Analysis is not yet complete")
    
    # Select top papers by citation count
    sorted_citations = sorted(
        analysis.citations,
        key=lambda c: c.get("citation_count") or 0,
        reverse=True
    )[:max_papers]
    
    # Build comparison table data
    table_data = {
        "columns": [
            {"key": "title", "label": "Title", "sortable": True},
            {"key": "year", "label": "Year", "sortable": True},
            {"key": "authors", "label": "Authors", "sortable": False},
            {"key": "citations", "label": "Citations", "sortable": True},
            {"key": "source", "label": "Source", "sortable": True},
            {"key": "venue", "label": "Venue", "sortable": True},
        ],
        "rows": [
            {
                "id": c.get("id", f"paper_{i}"),
                "title": c.get("title", "Untitled"),
                "year": c.get("year"),
                "authors": ", ".join(c.get("authors", [])[:3]) + ("..." if len(c.get("authors", [])) > 3 else ""),
                "citations": c.get("citation_count", 0),
                "source": c.get("source_api", "Unknown"),
                "venue": c.get("venue", "N/A"),
                "abstract": c.get("abstract", ""),
                "url": c.get("url", ""),
            }
            for i, c in enumerate(sorted_citations)
        ],
        "metadata": {
            "total_papers": len(analysis.citations),
            "displayed_papers": len(sorted_citations),
            "sort_by": "citations",
            "sort_order": "descending",
        },
    }
    
    return table_data


@app.get("/api/analyze/{analysis_id}/export/gaps-visualization")
async def export_gaps_visualization(analysis_id: str):
    """
    Export research gaps data for visualization.
    
    Returns structured gap data suitable for charts, treemaps, or priority matrices.
    """
    if analysis_id not in analyses:
        raise HTTPException(status_code=404, detail="Analysis not found")
    
    if analysis_id not in analysis_states:
        raise HTTPException(status_code=400, detail="Analysis state not available")
    
    analysis = analyses[analysis_id]
    state = analysis_states[analysis_id]
    
    if analysis.status != "completed":
        raise HTTPException(status_code=400, detail="Analysis is not yet complete")
    
    gaps = state.get("identified_gaps", [])
    
    # Structure gaps for visualization
    gaps_data = {
        "gaps": [
            {
                "id": f"gap_{i}",
                "title": gap.title,
                "type": gap.gap_type,
                "description": gap.description[:300] + "..." if len(gap.description) > 300 else gap.description,
                "priority": gap.priority_score,
                "difficulty": gap.difficulty_level,
                "evidence_count": len(gap.supporting_evidence),
                "hypotheses_count": len(gap.potential_hypotheses),
            }
            for i, gap in enumerate(gaps)
        ],
        "by_type": {},
        "by_difficulty": {},
        "by_priority": {
            "high": [],
            "medium": [],
            "low": [],
        },
        "summary": {
            "total_gaps": len(gaps),
            "avg_priority": sum(g.priority_score for g in gaps) / len(gaps) if gaps else 0,
        },
    }
    
    # Group by type
    for gap in gaps:
        gap_type = gap.gap_type
        if gap_type not in gaps_data["by_type"]:
            gaps_data["by_type"][gap_type] = []
        gaps_data["by_type"][gap_type].append(gap.title)
    
    # Group by difficulty
    for gap in gaps:
        difficulty = gap.difficulty_level
        if difficulty not in gaps_data["by_difficulty"]:
            gaps_data["by_difficulty"][difficulty] = []
        gaps_data["by_difficulty"][difficulty].append(gap.title)
    
    # Group by priority
    for gap in gaps:
        if gap.priority_score >= 0.7:
            gaps_data["by_priority"]["high"].append(gap.title)
        elif gap.priority_score >= 0.4:
            gaps_data["by_priority"]["medium"].append(gap.title)
        else:
            gaps_data["by_priority"]["low"].append(gap.title)
    
    return gaps_data


# =============================================================================
# RUN SERVER
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
