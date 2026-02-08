export interface TopicAnalysis {
  topic_complexity: string;
  estimated_literature_size: string;
  field_maturity: string;
  interdisciplinary_score: number;
  recommended_query_count: number;
  recommended_papers_per_source: number;
  search_dimensions: string[];
  related_fields: string[];
  key_terms: string[];
  focus_areas: string[];
  expected_gap_types: string[];
}

export interface Citation {
  id: string;
  title: string;
  authors: string[];
  year: number | null;
  venue: string | null;
  citation_count: number | null;
  url: string | null;
  abstract: string | null;
  source_api: string;
}

export interface Analysis {
  id: string;
  query: string;
  status: 'pending' | 'running' | 'completed' | 'failed';
  topic_analysis: TopicAnalysis | null;
  search_queries: string[];
  papers_count: number;
  gaps_count: number;
  report: string | null;
  citations: Citation[];
  created_at: string;
  completed_at: string | null;
  error: string | null;
}

export interface HistoryItem {
  id: string;
  query: string;
  status: string;
  papers_count: number;
  gaps_count: number;
  created_at: string;
  completed_at: string | null;
}

export interface ProgressUpdate {
  timestamp: string;
  type: 'progress' | 'error' | 'done';
  stage?: string;
  message?: string;
  data?: any;
  status?: string;
}

export interface FollowupResponse {
  question: string;
  answer: string;
  citations_used: number[];
  confidence: number;
  related_gaps: string[];
  timestamp?: string;
  turn_index?: number;
}

export interface ConversationSnapshot {
  timestamp: string;
  history: FollowupResponse[];
  reverted_to: number;
}

export type ExportFormat = 'bibtex' | 'ris' | 'markdown' | 'docx' | 'json';
export type CitationStyle = 'apa' | 'mla' | 'chicago' | 'harvard' | 'ieee';

export interface ExportFormatInfo {
  id: ExportFormat;
  name: string;
  extension: string;
  description: string;
}

export interface CitationStyleInfo {
  id: CitationStyle;
  name: string;
  description: string;
}

export interface ExportOptions {
  formats: ExportFormatInfo[];
  styles: CitationStyleInfo[];
}

export interface LogEntry {
  message: string;
  level: 'info' | 'warning' | 'error' | 'debug';
}

export interface LogsResponse {
  logs: LogEntry[];
  total: number;
  file: string;
}
