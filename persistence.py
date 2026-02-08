"""
State Persistence Module for Research Gap Agent.

This module provides SQLite-based persistence for agent state,
enabling workflow resumption and history tracking.

Features:
- Save/restore complete agent state
- Track analysis history
- Enable workflow resumption
- Query past analyses
"""

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional
from contextlib import contextmanager

from state import (
    AgentState, Citation, ResearchGap, TopicAnalysis, 
    LiteratureReview, GapRecommendation, FollowupQuestion,
    FollowupAnswer, create_initial_state
)


# =============================================================================
# DATABASE CONFIGURATION
# =============================================================================

DEFAULT_DB_PATH = Path(__file__).parent / "data" / "research_gaps.db"


def get_db_path() -> Path:
    """Get the database file path, creating directory if needed."""
    db_path = DEFAULT_DB_PATH
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return db_path


@contextmanager
def get_db_connection(db_path: Optional[Path] = None):
    """Context manager for database connections."""
    path = db_path or get_db_path()
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# =============================================================================
# DATABASE SCHEMA
# =============================================================================

SCHEMA = """
-- Analysis sessions
CREATE TABLE IF NOT EXISTS analyses (
    id TEXT PRIMARY KEY,
    user_query TEXT NOT NULL,
    status TEXT DEFAULT 'pending',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    completed_at TIMESTAMP,
    error TEXT
);

-- Topic analysis results
CREATE TABLE IF NOT EXISTS topic_analyses (
    analysis_id TEXT PRIMARY KEY REFERENCES analyses(id),
    topic_complexity TEXT,
    estimated_literature_size TEXT,
    field_maturity TEXT,
    interdisciplinary_score REAL,
    recommended_query_count INTEGER,
    recommended_papers_per_source INTEGER,
    search_dimensions TEXT,  -- JSON array
    related_fields TEXT,     -- JSON array
    key_terms TEXT,          -- JSON array
    focus_areas TEXT,        -- JSON array
    expected_gap_types TEXT  -- JSON array
);

-- Search queries
CREATE TABLE IF NOT EXISTS search_queries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id TEXT REFERENCES analyses(id),
    query TEXT NOT NULL,
    query_index INTEGER
);

-- Collected papers/citations
CREATE TABLE IF NOT EXISTS citations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id TEXT REFERENCES analyses(id),
    paper_id TEXT,
    title TEXT NOT NULL,
    authors TEXT,  -- JSON array
    year INTEGER,
    venue TEXT,
    citation_count INTEGER,
    url TEXT,
    abstract TEXT,
    source_api TEXT
);

-- Identified research gaps
CREATE TABLE IF NOT EXISTS research_gaps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id TEXT REFERENCES analyses(id),
    title TEXT NOT NULL,
    description TEXT,
    gap_type TEXT,
    supporting_evidence TEXT,  -- JSON array
    supporting_citations TEXT, -- JSON array of indices
    potential_hypotheses TEXT, -- JSON array
    difficulty_level TEXT,
    priority_score REAL
);

-- Gap recommendations
CREATE TABLE IF NOT EXISTS gap_recommendations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id TEXT REFERENCES analyses(id),
    gap_title TEXT,
    recommended_papers TEXT,    -- JSON array
    suggested_approaches TEXT,  -- JSON array
    key_researchers TEXT,       -- JSON array
    related_datasets TEXT       -- JSON array
);

-- Literature reviews
CREATE TABLE IF NOT EXISTS literature_reviews (
    analysis_id TEXT PRIMARY KEY REFERENCES analyses(id),
    overview TEXT,
    major_themes TEXT,        -- JSON array
    key_methodologies TEXT,   -- JSON array
    temporal_trends TEXT,
    influential_works TEXT,   -- JSON array
    research_clusters TEXT    -- JSON array
);

-- Final reports
CREATE TABLE IF NOT EXISTS reports (
    analysis_id TEXT PRIMARY KEY REFERENCES analyses(id),
    content TEXT,
    generated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Follow-up Q&A
CREATE TABLE IF NOT EXISTS followup_qa (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id TEXT REFERENCES analyses(id),
    question TEXT NOT NULL,
    answer TEXT,
    citations_used TEXT,  -- JSON array
    confidence REAL,
    related_gaps TEXT,    -- JSON array
    asked_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Workflow checkpoints
CREATE TABLE IF NOT EXISTS checkpoints (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id TEXT REFERENCES analyses(id),
    checkpoint_type TEXT,
    checkpoint_data TEXT,  -- JSON
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    resolved_at TIMESTAMP,
    resolution_data TEXT   -- JSON
);

-- Create indices
CREATE INDEX IF NOT EXISTS idx_citations_analysis ON citations(analysis_id);
CREATE INDEX IF NOT EXISTS idx_gaps_analysis ON research_gaps(analysis_id);
CREATE INDEX IF NOT EXISTS idx_queries_analysis ON search_queries(analysis_id);
"""


def init_database(db_path: Optional[Path] = None):
    """Initialize the database schema."""
    with get_db_connection(db_path) as conn:
        conn.executescript(SCHEMA)


# =============================================================================
# STATE PERSISTENCE CLASS
# =============================================================================

class StatePersistence:
    """
    Handles saving and loading agent state to/from SQLite.
    
    Usage:
        persistence = StatePersistence()
        
        # Save state
        persistence.save_state("analysis_123", agent_state)
        
        # Load state
        state = persistence.load_state("analysis_123")
        
        # Resume workflow
        if state:
            agent.resume(state)
    """
    
    def __init__(self, db_path: Optional[Path] = None):
        """Initialize persistence with optional custom database path."""
        self.db_path = db_path or get_db_path()
        init_database(self.db_path)
    
    def save_state(self, analysis_id: str, state: AgentState) -> bool:
        """
        Save complete agent state to database.
        
        Args:
            analysis_id: Unique identifier for the analysis
            state: Current agent state to save
            
        Returns:
            True if successful, False otherwise
        """
        try:
            with get_db_connection(self.db_path) as conn:
                # Save/update main analysis record
                conn.execute("""
                    INSERT OR REPLACE INTO analyses (id, user_query, status, updated_at)
                    VALUES (?, ?, ?, ?)
                """, (
                    analysis_id,
                    state.get('user_query', ''),
                    'running' if not state.get('final_report') else 'completed',
                    datetime.now().isoformat()
                ))
                
                # Save topic analysis
                ta = state.get('topic_analysis')
                if ta:
                    conn.execute("""
                        INSERT OR REPLACE INTO topic_analyses 
                        (analysis_id, topic_complexity, estimated_literature_size,
                         field_maturity, interdisciplinary_score, recommended_query_count,
                         recommended_papers_per_source, search_dimensions, related_fields,
                         key_terms, focus_areas, expected_gap_types)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        analysis_id,
                        ta.topic_complexity,
                        ta.estimated_literature_size,
                        ta.field_maturity,
                        ta.interdisciplinary_score,
                        ta.recommended_query_count,
                        ta.recommended_papers_per_source,
                        json.dumps(ta.search_dimensions),
                        json.dumps(ta.related_fields),
                        json.dumps(ta.key_terms),
                        json.dumps(ta.focus_areas),
                        json.dumps(ta.expected_gap_types),
                    ))
                
                # Save search queries
                conn.execute("DELETE FROM search_queries WHERE analysis_id = ?", (analysis_id,))
                for i, query in enumerate(state.get('search_queries', [])):
                    conn.execute("""
                        INSERT INTO search_queries (analysis_id, query, query_index)
                        VALUES (?, ?, ?)
                    """, (analysis_id, query, i))
                
                # Save citations
                conn.execute("DELETE FROM citations WHERE analysis_id = ?", (analysis_id,))
                for citation in state.get('citations', []):
                    conn.execute("""
                        INSERT INTO citations 
                        (analysis_id, paper_id, title, authors, year, venue,
                         citation_count, url, abstract, source_api)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        analysis_id,
                        citation.id,
                        citation.title,
                        json.dumps(citation.authors),
                        citation.year,
                        citation.venue,
                        citation.citation_count,
                        citation.url,
                        citation.abstract,
                        citation.source_api,
                    ))
                
                # Save research gaps
                conn.execute("DELETE FROM research_gaps WHERE analysis_id = ?", (analysis_id,))
                for gap in state.get('identified_gaps', []):
                    conn.execute("""
                        INSERT INTO research_gaps
                        (analysis_id, title, description, gap_type, supporting_evidence,
                         supporting_citations, potential_hypotheses, difficulty_level, priority_score)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        analysis_id,
                        gap.title,
                        gap.description,
                        gap.gap_type,
                        json.dumps(gap.supporting_evidence),
                        json.dumps(gap.supporting_citations),
                        json.dumps(gap.potential_hypotheses),
                        gap.difficulty_level,
                        gap.priority_score,
                    ))
                
                # Save literature review
                lr = state.get('literature_review')
                if lr:
                    conn.execute("""
                        INSERT OR REPLACE INTO literature_reviews
                        (analysis_id, overview, major_themes, key_methodologies,
                         temporal_trends, influential_works, research_clusters)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                    """, (
                        analysis_id,
                        lr.overview,
                        json.dumps(lr.major_themes),
                        json.dumps(lr.key_methodologies),
                        lr.temporal_trends,
                        json.dumps(lr.influential_works),
                        json.dumps(lr.research_clusters),
                    ))
                
                # Save final report
                report = state.get('final_report')
                if report:
                    conn.execute("""
                        INSERT OR REPLACE INTO reports (analysis_id, content)
                        VALUES (?, ?)
                    """, (analysis_id, report))
                
                return True
                
        except Exception as e:
            print(f"Error saving state: {e}")
            return False
    
    def load_state(self, analysis_id: str) -> Optional[AgentState]:
        """
        Load agent state from database.
        
        Args:
            analysis_id: Unique identifier for the analysis
            
        Returns:
            AgentState if found, None otherwise
        """
        try:
            with get_db_connection(self.db_path) as conn:
                # Load main analysis record
                row = conn.execute(
                    "SELECT * FROM analyses WHERE id = ?", (analysis_id,)
                ).fetchone()
                
                if not row:
                    return None
                
                # Start with initial state
                state = create_initial_state(row['user_query'])
                
                # Load topic analysis
                ta_row = conn.execute(
                    "SELECT * FROM topic_analyses WHERE analysis_id = ?", (analysis_id,)
                ).fetchone()
                
                if ta_row:
                    state['topic_analysis'] = TopicAnalysis(
                        topic_complexity=ta_row['topic_complexity'],
                        estimated_literature_size=ta_row['estimated_literature_size'],
                        field_maturity=ta_row['field_maturity'],
                        interdisciplinary_score=ta_row['interdisciplinary_score'],
                        recommended_query_count=ta_row['recommended_query_count'],
                        recommended_papers_per_source=ta_row['recommended_papers_per_source'],
                        search_dimensions=json.loads(ta_row['search_dimensions'] or '[]'),
                        related_fields=json.loads(ta_row['related_fields'] or '[]'),
                        key_terms=json.loads(ta_row['key_terms'] or '[]'),
                        focus_areas=json.loads(ta_row['focus_areas'] or '[]'),
                        expected_gap_types=json.loads(ta_row['expected_gap_types'] or '[]'),
                    )
                
                # Load search queries
                query_rows = conn.execute(
                    "SELECT query FROM search_queries WHERE analysis_id = ? ORDER BY query_index",
                    (analysis_id,)
                ).fetchall()
                state['search_queries'] = [r['query'] for r in query_rows]
                
                # Load citations
                citation_rows = conn.execute(
                    "SELECT * FROM citations WHERE analysis_id = ?", (analysis_id,)
                ).fetchall()
                state['citations'] = [
                    Citation(
                        id=r['paper_id'],
                        title=r['title'],
                        authors=json.loads(r['authors'] or '[]'),
                        year=r['year'],
                        venue=r['venue'],
                        citation_count=r['citation_count'],
                        url=r['url'],
                        abstract=r['abstract'],
                        source_api=r['source_api'],
                    )
                    for r in citation_rows
                ]
                
                # Load research gaps
                gap_rows = conn.execute(
                    "SELECT * FROM research_gaps WHERE analysis_id = ?", (analysis_id,)
                ).fetchall()
                state['identified_gaps'] = [
                    ResearchGap(
                        title=r['title'],
                        description=r['description'],
                        gap_type=r['gap_type'],
                        supporting_evidence=json.loads(r['supporting_evidence'] or '[]'),
                        supporting_citations=json.loads(r['supporting_citations'] or '[]'),
                        potential_hypotheses=json.loads(r['potential_hypotheses'] or '[]'),
                        difficulty_level=r['difficulty_level'],
                        priority_score=r['priority_score'],
                    )
                    for r in gap_rows
                ]
                
                # Load literature review
                lr_row = conn.execute(
                    "SELECT * FROM literature_reviews WHERE analysis_id = ?", (analysis_id,)
                ).fetchone()
                if lr_row:
                    state['literature_review'] = LiteratureReview(
                        overview=lr_row['overview'],
                        major_themes=json.loads(lr_row['major_themes'] or '[]'),
                        key_methodologies=json.loads(lr_row['key_methodologies'] or '[]'),
                        temporal_trends=lr_row['temporal_trends'],
                        influential_works=json.loads(lr_row['influential_works'] or '[]'),
                        research_clusters=json.loads(lr_row['research_clusters'] or '[]'),
                    )
                
                # Load final report
                report_row = conn.execute(
                    "SELECT content FROM reports WHERE analysis_id = ?", (analysis_id,)
                ).fetchone()
                if report_row:
                    state['final_report'] = report_row['content']
                
                return state
                
        except Exception as e:
            print(f"Error loading state: {e}")
            return None
    
    def list_analyses(self, limit: int = 50) -> list[dict]:
        """List recent analyses."""
        with get_db_connection(self.db_path) as conn:
            rows = conn.execute("""
                SELECT id, user_query, status, created_at, completed_at
                FROM analyses
                ORDER BY created_at DESC
                LIMIT ?
            """, (limit,)).fetchall()
            
            return [dict(r) for r in rows]
    
    def delete_analysis(self, analysis_id: str) -> bool:
        """Delete an analysis and all related data."""
        try:
            with get_db_connection(self.db_path) as conn:
                tables = [
                    'followup_qa', 'checkpoints', 'reports', 'literature_reviews',
                    'gap_recommendations', 'research_gaps', 'citations',
                    'search_queries', 'topic_analyses', 'analyses'
                ]
                for table in tables:
                    conn.execute(f"DELETE FROM {table} WHERE analysis_id = ?", (analysis_id,))
                return True
        except Exception as e:
            print(f"Error deleting analysis: {e}")
            return False
    
    def save_checkpoint(self, analysis_id: str, checkpoint_type: str, data: dict) -> int:
        """Save a workflow checkpoint."""
        with get_db_connection(self.db_path) as conn:
            cursor = conn.execute("""
                INSERT INTO checkpoints (analysis_id, checkpoint_type, checkpoint_data)
                VALUES (?, ?, ?)
            """, (analysis_id, checkpoint_type, json.dumps(data)))
            return cursor.lastrowid
    
    def resolve_checkpoint(self, checkpoint_id: int, resolution_data: dict) -> bool:
        """Mark a checkpoint as resolved."""
        with get_db_connection(self.db_path) as conn:
            conn.execute("""
                UPDATE checkpoints
                SET resolved_at = ?, resolution_data = ?
                WHERE id = ?
            """, (datetime.now().isoformat(), json.dumps(resolution_data), checkpoint_id))
            return True


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

_default_persistence: Optional[StatePersistence] = None


def get_persistence() -> StatePersistence:
    """Get the default persistence instance."""
    global _default_persistence
    if _default_persistence is None:
        _default_persistence = StatePersistence()
    return _default_persistence


def save_state(analysis_id: str, state: AgentState) -> bool:
    """Save state using default persistence."""
    return get_persistence().save_state(analysis_id, state)


def load_state(analysis_id: str) -> Optional[AgentState]:
    """Load state using default persistence."""
    return get_persistence().load_state(analysis_id)


def list_analyses(limit: int = 50) -> list[dict]:
    """List analyses using default persistence."""
    return get_persistence().list_analyses(limit)
