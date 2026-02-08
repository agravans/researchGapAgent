import { useState, useEffect, useRef } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import {
  Search,
  Plus,
  Trash2,
  FileText,
  Clock,
  BookOpen,
  Beaker,
  ChevronRight,
  ChevronDown,
  Loader2,
  AlertCircle,
  CheckCircle2,
  X,
  Menu,
  Download,
  ExternalLink,
  Database,
  Brain,
  Target,
  List,
  Users,
  Calendar,
  Quote,
  MessageCircle,
  Send,
  Sparkles,
  FileDown,
  FileCode,
  FileJson,
  Terminal,
  RefreshCw,
} from 'lucide-react';
import { Analysis, HistoryItem, ProgressUpdate, Citation, FollowupResponse, ExportFormat, CitationStyle, ExportOptions, LogEntry } from './types';
import * as api from './api';
import { ModeToggle, UnifiedReportView } from './components';

function App() {
  // State
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [currentAnalysis, setCurrentAnalysis] = useState<Analysis | null>(null);
  const [query, setQuery] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [progress, setProgress] = useState<ProgressUpdate[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<'report' | 'references' | 'progress' | 'logs'>('report');
  
  // Mode state (Perplexity-style toggle)
  const [mode, setMode] = useState<'research' | 'ask'>('research');
  
  // Q&A state
  const [qaHistory, setQaHistory] = useState<FollowupResponse[]>([]);
  const [qaQuestion, setQaQuestion] = useState('');
  const [qaLoading, setQaLoading] = useState(false);
  
  // Export state
  const [showExportMenu, setShowExportMenu] = useState(false);
  const [exportStyle, setExportStyle] = useState<CitationStyle>('apa');
  const [exportLoading, setExportLoading] = useState(false);
  const [exportOptions, setExportOptions] = useState<ExportOptions | null>(null);
  
  // Logs state
  const [logs, setLogs] = useState<LogEntry[]>([]);
  const [logsLoading, setLogsLoading] = useState(false);
  const [logFilter, setLogFilter] = useState<string>('all');
  const [autoRefreshLogs, setAutoRefreshLogs] = useState(false);
  
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const qaInputRef = useRef<HTMLTextAreaElement>(null);
  const exportMenuRef = useRef<HTMLDivElement>(null);
  const logsEndRef = useRef<HTMLDivElement>(null);
  const cleanupRef = useRef<(() => void) | null>(null);

  // Load history and export options on mount
  useEffect(() => {
    loadHistory();
    loadExportOptions();
  }, []);

  // Close export menu on click outside
  useEffect(() => {
    const handleClickOutside = (event: MouseEvent) => {
      if (exportMenuRef.current && !exportMenuRef.current.contains(event.target as Node)) {
        setShowExportMenu(false);
      }
    };
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  // Auto-refresh logs
  useEffect(() => {
    if (!autoRefreshLogs || activeTab !== 'logs') return;
    
    const interval = setInterval(() => {
      loadLogs();
    }, 3000); // Refresh every 3 seconds
    
    return () => clearInterval(interval);
  }, [autoRefreshLogs, activeTab, logFilter]);

  const loadExportOptions = async () => {
    try {
      const options = await api.getExportOptions();
      setExportOptions(options);
    } catch (e) {
      console.error('Failed to load export options:', e);
    }
  };

  const loadHistory = async () => {
    try {
      const items = await api.getHistory();
      setHistory(items);
    } catch (e) {
      console.error('Failed to load history:', e);
    }
  };

  // Load logs
  const loadLogs = async () => {
    setLogsLoading(true);
    try {
      const response = await api.getLogs(200, logFilter);
      setLogs(response.logs);
      // Scroll to bottom
      setTimeout(() => {
        logsEndRef.current?.scrollIntoView({ behavior: 'smooth' });
      }, 100);
    } catch (e) {
      console.error('Failed to load logs:', e);
    } finally {
      setLogsLoading(false);
    }
  };

  // Handle new analysis
  const handleSubmit = async (e?: React.FormEvent) => {
    e?.preventDefault();
    if (!query.trim() || isLoading) return;

    setIsLoading(true);
    setError(null);
    setProgress([]);
    setActiveTab('progress');

    try {
      // Start analysis
      const analysis = await api.startAnalysis(query.trim());
      setCurrentAnalysis(analysis);
      setQuery('');

      // Stream progress
      cleanupRef.current = api.streamProgress(
        analysis.id,
        (update: ProgressUpdate) => {
          setProgress((prev) => [...prev, update]);
        },
        async () => {
          // Fetch final results
          const final = await api.getAnalysis(analysis.id);
          setCurrentAnalysis(final);
          setIsLoading(false);
          setActiveTab('report');
          setMode('ask'); // Auto-switch to Ask mode after completion
          loadHistory();
        },
        (err) => {
          setError(err);
          setIsLoading(false);
        }
      );
    } catch (e: any) {
      setError(e.message);
      setIsLoading(false);
    }
  };

  // Load a previous analysis
  const loadAnalysis = async (id: string) => {
    try {
      const analysis = await api.getAnalysis(id);
      setCurrentAnalysis(analysis);
      setProgress([]);
      setActiveTab('report');
      
      // Load Q&A history
      if (analysis.status === 'completed') {
        try {
          const qa = await api.getFollowupHistory(id);
          setQaHistory(qa);
        } catch {
          setQaHistory([]);
        }
      } else {
        setQaHistory([]);
      }
    } catch (e: any) {
      setError(e.message);
    }
  };

  // Delete history item
  const handleDelete = async (id: string, e: React.MouseEvent) => {
    e.stopPropagation();
    try {
      await api.deleteHistoryItem(id);
      setHistory((prev) => prev.filter((item) => item.id !== id));
      if (currentAnalysis?.id === id) {
        setCurrentAnalysis(null);
      }
    } catch (e) {
      console.error('Failed to delete:', e);
    }
  };

  // New chat
  const handleNewChat = () => {
    setCurrentAnalysis(null);
    setProgress([]);
    setError(null);
    setQuery('');
    setQaHistory([]);
    setQaQuestion('');
    inputRef.current?.focus();
  };

  // Ask follow-up question
  const handleAskQuestion = async (e?: React.FormEvent) => {
    e?.preventDefault();
    if (!qaQuestion.trim() || !currentAnalysis?.id || qaLoading) return;

    setQaLoading(true);
    setError(null);

    try {
      const response = await api.askFollowup(currentAnalysis.id, qaQuestion.trim());
      setQaHistory((prev) => [...prev, response]);
      setQaQuestion('');
    } catch (e: any) {
      setError(e.message || 'Failed to get answer');
    } finally {
      setQaLoading(false);
    }
  };

  // Export analysis
  const handleExport = async (format: ExportFormat) => {
    if (!currentAnalysis?.id) return;
    
    setExportLoading(true);
    setError(null);
    
    try {
      await api.exportAnalysis(currentAnalysis.id, format, exportStyle);
      setShowExportMenu(false);
    } catch (e: any) {
      setError(e.message || 'Export failed');
    } finally {
      setExportLoading(false);
    }
  };

  // Get icon for export format
  const getFormatIcon = (format: string) => {
    switch (format) {
      case 'bibtex':
      case 'ris':
        return <FileCode className="w-4 h-4" />;
      case 'json':
        return <FileJson className="w-4 h-4" />;
      case 'docx':
        return <FileText className="w-4 h-4" />;
      default:
        return <FileDown className="w-4 h-4" />;
    }
  };

  // Download report
  const handleDownload = () => {
    if (!currentAnalysis?.report) return;
    const blob = new Blob([currentAnalysis.report], { type: 'text/markdown' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `research-gaps-${currentAnalysis.query.slice(0, 30)}.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  // Format date
  const formatDate = (dateStr: string) => {
    const date = new Date(dateStr);
    const now = new Date();
    const diffMs = now.getTime() - date.getTime();
    const diffMins = Math.floor(diffMs / 60000);
    const diffHours = Math.floor(diffMs / 3600000);
    const diffDays = Math.floor(diffMs / 86400000);

    if (diffMins < 1) return 'Just now';
    if (diffMins < 60) return `${diffMins}m ago`;
    if (diffHours < 24) return `${diffHours}h ago`;
    if (diffDays < 7) return `${diffDays}d ago`;
    return date.toLocaleDateString();
  };

  // Get stage icon and color
  const getStageInfo = (stage?: string) => {
    switch (stage) {
      case 'topic_analysis':
        return { 
          icon: <Brain className="w-5 h-5" />, 
          color: 'text-purple-400', 
          bgColor: 'bg-purple-500/10',
          title: 'Analyzing Topic'
        };
      case 'search_queries':
        return { 
          icon: <List className="w-5 h-5" />, 
          color: 'text-blue-400', 
          bgColor: 'bg-blue-500/10',
          title: 'Generating Search Queries'
        };
      case 'collecting':
        return { 
          icon: <Database className="w-5 h-5" />, 
          color: 'text-yellow-400', 
          bgColor: 'bg-yellow-500/10',
          title: 'Collecting Papers'
        };
      case 'literature_review':
        return { 
          icon: <BookOpen className="w-5 h-5" />, 
          color: 'text-cyan-400', 
          bgColor: 'bg-cyan-500/10',
          title: 'Literature Review'
        };
      case 'gaps':
        return { 
          icon: <Target className="w-5 h-5" />, 
          color: 'text-orange-400', 
          bgColor: 'bg-orange-500/10',
          title: 'Identifying Gaps'
        };
      case 'complete':
        return { 
          icon: <CheckCircle2 className="w-5 h-5" />, 
          color: 'text-accent', 
          bgColor: 'bg-accent/10',
          title: 'Complete'
        };
      default:
        return { 
          icon: <Clock className="w-5 h-5" />, 
          color: 'text-gray-400', 
          bgColor: 'bg-gray-500/10',
          title: 'Processing'
        };
    }
  };

  // Generate paper URL based on source
  const getPaperUrl = (citation: Citation): string | null => {
    if (citation.url) return citation.url;
    
    // Try to construct URL based on source and ID
    if (citation.source_api === 'Semantic Scholar' && citation.id) {
      return `https://www.semanticscholar.org/paper/${citation.id}`;
    }
    if (citation.source_api === 'Arxiv' && citation.id) {
      return `https://arxiv.org/abs/${citation.id}`;
    }
    if (citation.source_api === 'OpenAlex' && citation.id) {
      // OpenAlex IDs are URLs
      if (citation.id.startsWith('http')) return citation.id;
      return `https://openalex.org/${citation.id}`;
    }
    
    // Fallback: search on Google Scholar
    return `https://scholar.google.com/scholar?q=${encodeURIComponent(citation.title)}`;
  };

  return (
    <div className="flex h-screen bg-main-bg">
      {/* Sidebar */}
      <aside
        className={`${
          sidebarOpen ? 'w-64' : 'w-0'
        } bg-sidebar flex flex-col transition-all duration-300 overflow-hidden`}
      >
        {/* New Chat Button */}
        <div className="p-3">
          <button
            onClick={handleNewChat}
            className="w-full flex items-center gap-3 px-3 py-3 rounded-lg border border-border-color hover:bg-sidebar-hover transition-colors text-sm"
          >
            <Plus className="w-4 h-4" />
            <span>New Search</span>
          </button>
        </div>

        {/* History */}
        <div className="flex-1 overflow-y-auto px-2">
          <div className="text-xs text-gray-500 px-3 py-2 font-medium">Recent Searches</div>
          {history.length === 0 ? (
            <div className="text-gray-500 text-sm px-3 py-4 text-center">
              No search history yet
            </div>
          ) : (
            <div className="space-y-1">
              {history.map((item) => (
                <div
                  key={item.id}
                  onClick={() => loadAnalysis(item.id)}
                  className={`group flex items-center gap-2 px-3 py-2 rounded-lg cursor-pointer hover:bg-sidebar-hover transition-colors ${
                    currentAnalysis?.id === item.id ? 'bg-sidebar-hover' : ''
                  }`}
                >
                  <FileText className="w-4 h-4 text-gray-500 flex-shrink-0" />
                  <div className="flex-1 min-w-0">
                    <div className="text-sm truncate">{item.query}</div>
                    <div className="text-xs text-gray-500 flex items-center gap-2">
                      <span>{formatDate(item.created_at)}</span>
                      {item.status === 'completed' && (
                        <span className="text-accent">{item.papers_count} papers</span>
                      )}
                      {item.status === 'running' && (
                        <span className="text-yellow-500">Running...</span>
                      )}
                      {item.status === 'failed' && (
                        <span className="text-red-500">Failed</span>
                      )}
                    </div>
                  </div>
                  <button
                    onClick={(e) => handleDelete(item.id, e)}
                    className="opacity-0 group-hover:opacity-100 p-1 hover:text-red-500 transition-opacity"
                  >
                    <Trash2 className="w-4 h-4" />
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="p-3 border-t border-border-color">
          <div className="text-xs text-gray-500 text-center">
            Research Gap Finder v2.0
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 flex flex-col min-w-0">
        {/* Header */}
        <header className="flex items-center gap-4 px-4 py-3 border-b border-border-color">
          <button
            onClick={() => setSidebarOpen(!sidebarOpen)}
            className="p-2 hover:bg-input-bg rounded-lg transition-colors"
          >
            <Menu className="w-5 h-5" />
          </button>
          <h1 className="text-lg font-semibold">Research Gap Finder</h1>
          
          {/* Mode Toggle - Perplexity Style */}
          {currentAnalysis && (
            <div className="ml-4">
              <ModeToggle
                mode={mode}
                onModeChange={setMode}
                disabled={isLoading}
                analysisComplete={currentAnalysis.status === 'completed'}
              />
            </div>
          )}
          
          {currentAnalysis && (
            <div className="flex items-center gap-3 ml-auto">
              {currentAnalysis.status === 'completed' && (
                <>
                  {/* Citation Style Selector */}
                  <select
                    value={exportStyle}
                    onChange={(e) => setExportStyle(e.target.value as CitationStyle)}
                    className="px-3 py-1.5 bg-input-bg border border-border-color rounded-lg text-sm focus:outline-none focus:border-accent"
                  >
                    {exportOptions?.styles.map((style) => (
                      <option key={style.id} value={style.id}>
                        {style.name}
                      </option>
                    )) || (
                      <>
                        <option value="apa">APA</option>
                        <option value="mla">MLA</option>
                        <option value="chicago">Chicago</option>
                        <option value="harvard">Harvard</option>
                        <option value="ieee">IEEE</option>
                      </>
                    )}
                  </select>

                  {/* Export Dropdown */}
                  <div className="relative" ref={exportMenuRef}>
                    <button
                      onClick={() => setShowExportMenu(!showExportMenu)}
                      disabled={exportLoading}
                      className="flex items-center gap-2 px-3 py-1.5 bg-accent hover:bg-accent-hover disabled:bg-gray-600 rounded-lg text-sm transition-colors"
                    >
                      {exportLoading ? (
                        <Loader2 className="w-4 h-4 animate-spin" />
                      ) : (
                        <Download className="w-4 h-4" />
                      )}
                      Export
                      <ChevronDown className={`w-4 h-4 transition-transform ${showExportMenu ? 'rotate-180' : ''}`} />
                    </button>

                    {showExportMenu && (
                      <div className="absolute right-0 mt-2 w-64 bg-sidebar border border-border-color rounded-lg shadow-lg py-2 z-50">
                        <div className="px-3 py-1 text-xs text-gray-500 uppercase tracking-wide">
                          Export Format
                        </div>
                        {(exportOptions?.formats || [
                          { id: 'markdown', name: 'Markdown', extension: '.md', description: 'Formatted text' },
                          { id: 'docx', name: 'Word Document', extension: '.docx', description: 'Microsoft Word' },
                          { id: 'bibtex', name: 'BibTeX', extension: '.bib', description: 'For LaTeX' },
                          { id: 'ris', name: 'RIS', extension: '.ris', description: 'For Zotero/Mendeley' },
                          { id: 'json', name: 'JSON', extension: '.json', description: 'Raw data' },
                        ]).map((format: any) => (
                          <button
                            key={format.id}
                            onClick={() => handleExport(format.id as ExportFormat)}
                            className="w-full flex items-center gap-3 px-3 py-2 hover:bg-sidebar-hover transition-colors text-left"
                          >
                            {getFormatIcon(format.id)}
                            <div className="flex-1">
                              <div className="text-sm font-medium">{format.name}</div>
                              <div className="text-xs text-gray-500">{format.description}</div>
                            </div>
                            <span className="text-xs text-gray-500 bg-input-bg px-1.5 py-0.5 rounded">
                              {format.extension}
                            </span>
                          </button>
                        ))}
                        <div className="border-t border-border-color mt-2 pt-2 px-3">
                          <div className="text-xs text-gray-500">
                            Using {exportStyle.toUpperCase()} citation style
                          </div>
                        </div>
                      </div>
                    )}
                  </div>
                </>
              )}
            </div>
          )}
        </header>

        {/* Content Area */}
        <div className="flex-1 overflow-y-auto">
          {!currentAnalysis && !isLoading ? (
            /* Welcome Screen */
            <div className="h-full flex flex-col items-center justify-center p-8">
              <div className="max-w-2xl w-full text-center">
                <Beaker className="w-16 h-16 text-accent mx-auto mb-6" />
                <h2 className="text-3xl font-bold mb-4">Find Research Gaps</h2>
                <p className="text-gray-400 mb-8">
                  Enter a research topic or question to discover under-explored areas,
                  methodological gaps, and emerging opportunities in academic literature.
                </p>

                {/* Example queries */}
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3 mb-8">
                  {[
                    'Machine learning for drug discovery',
                    'Transformer models in scientific text mining',
                    'Federated learning privacy preservation',
                    'Quantum computing algorithms for optimization',
                  ].map((example) => (
                    <button
                      key={example}
                      onClick={() => setQuery(example)}
                      className="flex items-center gap-2 px-4 py-3 bg-input-bg hover:bg-border-color rounded-xl text-sm text-left transition-colors"
                    >
                      <ChevronRight className="w-4 h-4 text-accent flex-shrink-0" />
                      <span>{example}</span>
                    </button>
                  ))}
                </div>
              </div>
            </div>
          ) : (
            /* Results Area */
            <div className="max-w-4xl mx-auto p-6">
              {/* Query Display */}
              {currentAnalysis && (
                <div className="mb-6">
                  <div className="text-sm text-gray-500 mb-1">Research Topic</div>
                  <h2 className="text-xl font-semibold">{currentAnalysis.query}</h2>
                  {currentAnalysis.topic_analysis && (
                    <div className="flex gap-3 mt-2 text-sm">
                      <span className="px-2 py-1 bg-input-bg rounded">
                        {currentAnalysis.topic_analysis.topic_complexity}
                      </span>
                      <span className="px-2 py-1 bg-input-bg rounded">
                        {currentAnalysis.topic_analysis.recommended_query_count} queries
                      </span>
                      <span className="px-2 py-1 bg-input-bg rounded">
                        {currentAnalysis.papers_count} papers
                      </span>
                    </div>
                  )}
                </div>
              )}

              {/* Tabs - streamlined without separate Q&A tab */}
              <div className="flex gap-1 mb-4 border-b border-border-color">
                {['report', 'references', 'progress', 'logs'].map((tab) => (
                  <button
                    key={tab}
                    onClick={() => {
                      setActiveTab(tab as any);
                      if (tab === 'logs') loadLogs();
                    }}
                    className={`px-4 py-2 text-sm font-medium capitalize transition-colors flex items-center gap-2 ${
                      activeTab === tab
                        ? 'text-accent border-b-2 border-accent'
                        : 'text-gray-400 hover:text-white'
                    }`}
                  >
                    {tab === 'logs' && <Terminal className="w-4 h-4" />}
                    {tab === 'report' && mode === 'ask' && qaHistory.length > 0 && (
                      <span className="ml-1 text-xs bg-accent/20 text-accent px-1.5 py-0.5 rounded-full">
                        {qaHistory.length} Q&A
                      </span>
                    )}
                    {tab === 'logs' ? 'Backend Logs' : tab}
                  </button>
                ))}
              </div>

              {/* Tab Content */}
              {activeTab === 'progress' && (
                <div className="space-y-4">
                  {isLoading && progress.length === 0 && (
                    <div className="flex items-center gap-3 p-4 bg-input-bg rounded-lg">
                      <Loader2 className="w-6 h-6 animate-spin text-accent" />
                      <div>
                        <div className="font-medium">Starting Analysis</div>
                        <div className="text-sm text-gray-400">Initializing research gap finder...</div>
                      </div>
                    </div>
                  )}
                  
                  {progress.map((update, i) => {
                    const stageInfo = getStageInfo(update.stage);
                    return (
                      <div
                        key={i}
                        className={`p-4 rounded-lg border border-border-color ${stageInfo.bgColor}`}
                      >
                        {/* Stage Header */}
                        <div className="flex items-center gap-3 mb-2">
                          <div className={stageInfo.color}>
                            {stageInfo.icon}
                          </div>
                          <div className="flex-1">
                            <div className={`font-medium ${stageInfo.color}`}>
                              {stageInfo.title}
                            </div>
                            <div className="text-sm text-gray-300">{update.message}</div>
                          </div>
                          <span className="text-xs text-gray-500 bg-black/20 px-2 py-1 rounded">
                            {new Date(update.timestamp).toLocaleTimeString()}
                          </span>
                        </div>
                        
                        {/* Topic Analysis - Enhanced Visual Display */}
                        {update.stage === 'topic_analysis' && currentAnalysis?.topic_analysis && (
                          <div className="mt-4 pl-8 space-y-4">
                            {/* Key Metrics Grid */}
                            <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                              <div className="bg-black/30 rounded-lg p-3 border border-purple-500/20">
                                <div className="text-xs text-gray-400 mb-1 flex items-center gap-1">
                                  <Brain className="w-3 h-3" /> Complexity
                                </div>
                                <div className="text-sm font-semibold capitalize text-purple-300">
                                  {currentAnalysis.topic_analysis.topic_complexity}
                                </div>
                              </div>
                              <div className="bg-black/30 rounded-lg p-3 border border-blue-500/20">
                                <div className="text-xs text-gray-400 mb-1 flex items-center gap-1">
                                  <Database className="w-3 h-3" /> Literature Size
                                </div>
                                <div className="text-sm font-semibold capitalize text-blue-300">
                                  {currentAnalysis.topic_analysis.estimated_literature_size}
                                </div>
                              </div>
                              <div className="bg-black/30 rounded-lg p-3 border border-green-500/20">
                                <div className="text-xs text-gray-400 mb-1 flex items-center gap-1">
                                  <List className="w-3 h-3" /> Queries
                                </div>
                                <div className="text-sm font-semibold text-green-300">
                                  {currentAnalysis.topic_analysis.recommended_query_count} planned
                                </div>
                              </div>
                              <div className="bg-black/30 rounded-lg p-3 border border-yellow-500/20">
                                <div className="text-xs text-gray-400 mb-1 flex items-center gap-1">
                                  <FileText className="w-3 h-3" /> Papers/Source
                                </div>
                                <div className="text-sm font-semibold text-yellow-300">
                                  ~{currentAnalysis.topic_analysis.recommended_papers_per_source} each
                                </div>
                              </div>
                            </div>
                            
                            {/* Additional Details */}
                            {update.data && Array.isArray(update.data) && update.data.length > 0 && (
                              <div className="bg-black/20 rounded-lg p-3">
                                <div className="text-xs text-gray-400 mb-2 uppercase tracking-wide">Analysis Details</div>
                                <div className="flex flex-wrap gap-2">
                                  {update.data.map((item: string, j: number) => (
                                    <span 
                                      key={j}
                                      className="px-2 py-1 bg-purple-500/10 text-purple-300 rounded-full text-xs"
                                    >
                                      {item}
                                    </span>
                                  ))}
                                </div>
                              </div>
                            )}
                          </div>
                        )}

                        {/* Search Queries - Show actual queries */}
                        {update.stage === 'search_queries' && update.data && Array.isArray(update.data) && (
                          <div className="mt-4 pl-8">
                            <div className="text-xs text-gray-400 mb-2 uppercase tracking-wide flex items-center gap-2">
                              <Search className="w-3 h-3" />
                              Generated Search Queries ({update.data.length})
                            </div>
                            <div className="bg-black/20 rounded-lg p-3 space-y-2 max-h-64 overflow-y-auto">
                              {update.data.map((query: string, j: number) => (
                                <div 
                                  key={j}
                                  className="flex items-start gap-3 p-2 bg-blue-500/5 rounded-lg border border-blue-500/10 hover:border-blue-500/30 transition-colors"
                                >
                                  <span className="bg-blue-500/20 text-blue-300 font-mono text-xs px-2 py-0.5 rounded flex-shrink-0">
                                    Q{j + 1}
                                  </span>
                                  <span className="text-sm text-gray-200">{query}</span>
                                </div>
                              ))}
                            </div>
                          </div>
                        )}

                        {/* Paper Collection - Visual breakdown by source */}
                        {update.stage === 'collecting' && update.data && Array.isArray(update.data) && (
                          <div className="mt-4 pl-8 space-y-3">
                            {/* Source Breakdown */}
                            {(() => {
                              const sourcePattern = /\[([^\]]+)\]/;
                              const sourceCounts: Record<string, number> = {};
                              update.data.forEach((item: string) => {
                                const match = item.match(sourcePattern);
                                if (match) {
                                  const source = match[1];
                                  sourceCounts[source] = (sourceCounts[source] || 0) + 1;
                                }
                              });
                              const totalPapers = Object.values(sourceCounts).reduce((a, b) => a + b, 0) || update.data.length;
                              
                              return (
                                <>
                                  <div className="flex flex-wrap gap-3">
                                    {Object.entries(sourceCounts).map(([source, count]) => (
                                      <div 
                                        key={source}
                                        className="flex items-center gap-2 bg-black/30 rounded-lg px-3 py-2 border border-yellow-500/20"
                                      >
                                        <Database className="w-4 h-4 text-yellow-400" />
                                        <span className="text-sm text-gray-300">{source}</span>
                                        <span className="bg-yellow-500/20 text-yellow-300 font-semibold px-2 py-0.5 rounded text-xs">
                                          {count} papers
                                        </span>
                                      </div>
                                    ))}
                                  </div>
                                  
                                  {/* Progress Bar */}
                                  <div className="bg-black/20 rounded-lg p-3">
                                    <div className="flex justify-between text-xs text-gray-400 mb-2">
                                      <span>Collection Progress</span>
                                      <span className="text-yellow-300">{totalPapers} papers collected</span>
                                    </div>
                                    <div className="flex h-2 rounded-full overflow-hidden bg-black/40">
                                      {Object.entries(sourceCounts).map(([source, count], idx) => {
                                        const colors = ['bg-blue-500', 'bg-green-500', 'bg-purple-500', 'bg-orange-500'];
                                        const width = (count / totalPapers) * 100;
                                        return (
                                          <div 
                                            key={source}
                                            className={`${colors[idx % colors.length]} transition-all duration-500`}
                                            style={{ width: `${width}%` }}
                                            title={`${source}: ${count} papers`}
                                          />
                                        );
                                      })}
                                    </div>
                                    <div className="flex gap-4 mt-2 text-xs">
                                      {Object.entries(sourceCounts).map(([source, count], idx) => {
                                        const colors = ['text-blue-400', 'text-green-400', 'text-purple-400', 'text-orange-400'];
                                        return (
                                          <span key={source} className={colors[idx % colors.length]}>
                                            ● {source}: {Math.round((count / totalPapers) * 100)}%
                                          </span>
                                        );
                                      })}
                                    </div>
                                  </div>
                                </>
                              );
                            })()}
                          </div>
                        )}

                        {/* Literature Review Summary */}
                        {update.stage === 'literature_review' && update.data && Array.isArray(update.data) && update.data.length > 0 && (
                          <div className="mt-4 pl-8">
                            <div className="text-xs text-gray-400 mb-2 uppercase tracking-wide flex items-center gap-2">
                              <BookOpen className="w-3 h-3" />
                              Literature Review Insights
                            </div>
                            <div className="bg-black/20 rounded-lg p-3 space-y-2">
                              {update.data.map((item: string, j: number) => (
                                <div 
                                  key={j}
                                  className="flex items-start gap-2 text-sm"
                                >
                                  <CheckCircle2 className="w-4 h-4 text-cyan-400 mt-0.5 flex-shrink-0" />
                                  <span className="text-gray-300">{item}</span>
                                </div>
                              ))}
                            </div>
                          </div>
                        )}

                        {/* Gap Identification - Enhanced display */}
                        {update.stage === 'gaps' && update.data && Array.isArray(update.data) && (
                          <div className="mt-4 pl-8">
                            <div className="text-xs text-gray-400 mb-2 uppercase tracking-wide flex items-center gap-2">
                              <Target className="w-3 h-3" />
                              Identified Research Gaps
                            </div>
                            <div className="space-y-2 max-h-64 overflow-y-auto">
                              {update.data.map((gap: string, j: number) => {
                                // Parse gap type from the format "[Type] Title (confidence)"
                                const typeMatch = gap.match(/^\[([^\]]+)\]/);
                                const gapType = typeMatch ? typeMatch[1] : 'Gap';
                                const gapContent = typeMatch ? gap.slice(typeMatch[0].length).trim() : gap;
                                
                                const typeColors: Record<string, string> = {
                                  'Methodological': 'bg-purple-500/20 text-purple-300 border-purple-500/30',
                                  'Empirical': 'bg-blue-500/20 text-blue-300 border-blue-500/30',
                                  'Theoretical': 'bg-green-500/20 text-green-300 border-green-500/30',
                                  'Application': 'bg-orange-500/20 text-orange-300 border-orange-500/30',
                                  'Integration': 'bg-cyan-500/20 text-cyan-300 border-cyan-500/30',
                                };
                                const colorClass = typeColors[gapType] || 'bg-gray-500/20 text-gray-300 border-gray-500/30';
                                
                                return (
                                  <div 
                                    key={j}
                                    className={`p-3 rounded-lg border ${colorClass.split(' ')[2]} bg-black/20`}
                                  >
                                    <div className="flex items-start gap-2">
                                      <span className={`px-2 py-0.5 rounded text-xs font-medium ${colorClass.split(' ').slice(0, 2).join(' ')}`}>
                                        {gapType}
                                      </span>
                                      <span className="text-sm text-gray-200 flex-1">{gapContent}</span>
                                    </div>
                                  </div>
                                );
                              })}
                            </div>
                          </div>
                        )}

                        {/* Completion Summary */}
                        {update.stage === 'complete' && update.data && Array.isArray(update.data) && (
                          <div className="mt-4 pl-8">
                            <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                              {update.data.slice(0, 4).map((item: string, j: number) => {
                                const [label, value] = item.split(':').map(s => s.trim());
                                const icons = [FileText, List, BookOpen, Target];
                                const Icon = icons[j] || FileText;
                                return (
                                  <div key={j} className="bg-accent/10 rounded-lg p-3 border border-accent/20">
                                    <div className="flex items-center gap-2 text-xs text-gray-400 mb-1">
                                      <Icon className="w-3 h-3" />
                                      {label}
                                    </div>
                                    <div className="text-sm font-semibold text-accent">{value}</div>
                                  </div>
                                );
                              })}
                            </div>
                          </div>
                        )}

                        {/* Generic Output for other stages */}
                        {!['topic_analysis', 'search_queries', 'collecting', 'literature_review', 'gaps', 'complete'].includes(update.stage || '') && 
                         update.data && Array.isArray(update.data) && update.data.length > 0 && (
                          <div className="mt-3 pl-8">
                            <div className="text-xs text-gray-400 mb-2 uppercase tracking-wide">
                              Output ({update.data.length} items)
                            </div>
                            <div className="bg-black/20 rounded-lg p-3 space-y-1.5 max-h-48 overflow-y-auto">
                              {update.data.map((item: string, j: number) => (
                                <div 
                                  key={j} 
                                  className="flex items-start gap-2 text-sm text-gray-300"
                                >
                                  <span className="text-accent font-mono text-xs mt-0.5">{j + 1}.</span>
                                  <span className="flex-1">{item}</span>
                                </div>
                              ))}
                            </div>
                          </div>
                        )}
                      </div>
                    );
                  })}
                  
                  {isLoading && progress.length > 0 && (
                    <div className="flex items-center justify-center gap-3 p-4 border border-dashed border-accent/30 rounded-lg">
                      <Loader2 className="w-5 h-5 animate-spin text-accent" />
                      <span className="text-accent font-medium">Processing next stage...</span>
                    </div>
                  )}
                </div>
              )}

              {activeTab === 'report' && currentAnalysis?.report && (
                <>
                  {/* Unified View with Q&A when analysis is complete and in ask mode */}
                  {currentAnalysis.status === 'completed' && mode === 'ask' ? (
                    <UnifiedReportView
                      analysis={currentAnalysis}
                      qaHistory={qaHistory}
                      onAskQuestion={async (q) => {
                        setQaLoading(true);
                        setError(null);
                        try {
                          const response = await api.askFollowup(currentAnalysis.id, q);
                          setQaHistory((prev) => [...prev, response]);
                        } catch (e: any) {
                          setError(e.message || 'Failed to get answer');
                        } finally {
                          setQaLoading(false);
                        }
                      }}
                      isAskLoading={qaLoading}
                    />
                  ) : (
                    /* Standard report view when in research mode */
                    <div className="markdown-content prose prose-invert max-w-none">
                      <ReactMarkdown remarkPlugins={[remarkGfm]}>{currentAnalysis.report}</ReactMarkdown>
                    </div>
                  )}
                </>
              )}

              {activeTab === 'report' && !currentAnalysis?.report && !isLoading && (
                <div className="text-center text-gray-500 py-12">
                  No report available yet
                </div>
              )}

              {activeTab === 'references' && currentAnalysis?.citations && (
                <div className="space-y-4">
                  {/* References Header */}
                  <div className="flex items-center justify-between pb-3 border-b border-border-color">
                    <div>
                      <div className="text-lg font-semibold">{currentAnalysis.citations.length} Papers Analyzed</div>
                      <div className="text-sm text-gray-400">Click any paper to view it in a new tab</div>
                    </div>
                    <div className="flex gap-2 text-xs">
                      {['Semantic Scholar', 'Arxiv', 'OpenAlex'].map((source) => {
                        const count = currentAnalysis.citations.filter(c => 
                          c.source_api.toLowerCase().includes(source.toLowerCase())
                        ).length;
                        if (count === 0) return null;
                        return (
                          <span key={source} className="px-2 py-1 bg-input-bg rounded-full">
                            {source}: {count}
                          </span>
                        );
                      })}
                    </div>
                  </div>
                  
                  {/* Citation List */}
                  {currentAnalysis.citations.map((citation, i) => {
                    const paperUrl = getPaperUrl(citation);
                    return (
                      <a
                        key={citation.id || i}
                        href={paperUrl || '#'}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="block p-4 bg-input-bg rounded-lg hover:bg-border-color transition-all hover:scale-[1.01] cursor-pointer group border border-transparent hover:border-accent/30"
                      >
                        {/* Title Row */}
                        <div className="flex items-start gap-3">
                          <span className="text-accent font-mono text-sm font-bold mt-0.5">
                            [{i + 1}]
                          </span>
                          <div className="flex-1">
                            <div className="font-medium text-white group-hover:text-accent transition-colors flex items-center gap-2">
                              {citation.title}
                              <ExternalLink className="w-4 h-4 opacity-0 group-hover:opacity-100 transition-opacity flex-shrink-0" />
                            </div>
                            
                            {/* Authors */}
                            <div className="flex items-center gap-2 mt-2 text-sm text-gray-400">
                              <Users className="w-4 h-4 flex-shrink-0" />
                              <span>
                                {citation.authors.slice(0, 4).join(', ')}
                                {citation.authors.length > 4 && ` +${citation.authors.length - 4} more`}
                              </span>
                            </div>
                            
                            {/* Metadata Row */}
                            <div className="flex flex-wrap items-center gap-4 mt-2 text-xs">
                              {citation.year && (
                                <span className="flex items-center gap-1 text-gray-400">
                                  <Calendar className="w-3.5 h-3.5" />
                                  {citation.year}
                                </span>
                              )}
                              {citation.venue && (
                                <span className="flex items-center gap-1 text-gray-400">
                                  <BookOpen className="w-3.5 h-3.5" />
                                  {citation.venue}
                                </span>
                              )}
                              {citation.citation_count !== null && citation.citation_count > 0 && (
                                <span className="flex items-center gap-1 text-yellow-400">
                                  <Quote className="w-3.5 h-3.5" />
                                  {citation.citation_count.toLocaleString()} citations
                                </span>
                              )}
                              <span className={`px-2 py-0.5 rounded-full text-xs ${
                                citation.source_api.includes('Semantic') ? 'bg-blue-500/20 text-blue-400' :
                                citation.source_api.includes('Arxiv') || citation.source_api.includes('arXiv') ? 'bg-red-500/20 text-red-400' :
                                'bg-green-500/20 text-green-400'
                              }`}>
                                {citation.source_api}
                              </span>
                            </div>
                            
                            {/* Abstract Preview */}
                            {citation.abstract && (
                              <div className="mt-3 text-sm text-gray-500 line-clamp-2">
                                {citation.abstract}
                              </div>
                            )}
                          </div>
                        </div>
                      </a>
                    );
                  })}
                </div>
              )}

              {/* Q&A is now integrated into the unified report view */}

              {/* Logs Tab */}
              {activeTab === 'logs' && (
                <div className="space-y-4">
                  {/* Logs Controls */}
                  <div className="flex items-center gap-4 p-3 bg-input-bg rounded-lg border border-border-color">
                    <div className="flex items-center gap-2">
                      <label className="text-sm text-gray-400">Level:</label>
                      <select
                        value={logFilter}
                        onChange={(e) => {
                          setLogFilter(e.target.value);
                          setTimeout(() => loadLogs(), 100);
                        }}
                        className="bg-black border border-border-color rounded px-2 py-1 text-sm focus:outline-none focus:border-accent"
                      >
                        <option value="all">All</option>
                        <option value="debug">Debug</option>
                        <option value="info">Info</option>
                        <option value="warning">Warning</option>
                        <option value="error">Error</option>
                      </select>
                    </div>
                    
                    <div className="flex items-center gap-2">
                      <input
                        type="checkbox"
                        id="autoRefresh"
                        checked={autoRefreshLogs}
                        onChange={(e) => setAutoRefreshLogs(e.target.checked)}
                        className="rounded"
                      />
                      <label htmlFor="autoRefresh" className="text-sm text-gray-400">Auto-refresh</label>
                    </div>
                    
                    <button
                      onClick={loadLogs}
                      disabled={logsLoading}
                      className="flex items-center gap-2 px-3 py-1 bg-accent hover:bg-accent-hover disabled:bg-gray-600 rounded text-sm transition-colors ml-auto"
                    >
                      <RefreshCw className={`w-4 h-4 ${logsLoading ? 'animate-spin' : ''}`} />
                      Refresh
                    </button>
                  </div>

                  {/* Logs Display */}
                  <div className="bg-black rounded-lg border border-border-color p-4 max-h-[500px] overflow-y-auto font-mono text-xs">
                    {logsLoading && logs.length === 0 ? (
                      <div className="flex items-center justify-center gap-2 py-8 text-gray-400">
                        <Loader2 className="w-5 h-5 animate-spin" />
                        <span>Loading logs...</span>
                      </div>
                    ) : logs.length === 0 ? (
                      <div className="text-center py-8 text-gray-500">
                        <Terminal className="w-8 h-8 mx-auto mb-2 opacity-50" />
                        <div>No logs available</div>
                        <div className="text-xs mt-1">Run an analysis to generate logs</div>
                      </div>
                    ) : (
                      <div className="space-y-1">
                        {logs.map((log, i) => (
                          <div
                            key={i}
                            className={`py-0.5 ${
                              log.level === 'error' ? 'text-red-400' :
                              log.level === 'warning' ? 'text-yellow-400' :
                              log.level === 'debug' ? 'text-gray-500' :
                              'text-green-400'
                            }`}
                          >
                            <span className={`inline-block w-16 uppercase text-[10px] font-bold ${
                              log.level === 'error' ? 'text-red-500' :
                              log.level === 'warning' ? 'text-yellow-500' :
                              log.level === 'debug' ? 'text-gray-600' :
                              'text-green-500'
                            }`}>
                              [{log.level}]
                            </span>
                            {log.message}
                          </div>
                        ))}
                        <div ref={logsEndRef} />
                      </div>
                    )}
                  </div>

                  {/* Log Stats */}
                  <div className="flex gap-4 text-xs text-gray-500">
                    <span>Total: {logs.length} entries</span>
                    <span>Errors: {logs.filter(l => l.level === 'error').length}</span>
                    <span>Warnings: {logs.filter(l => l.level === 'warning').length}</span>
                  </div>
                </div>
              )}

              {/* Error Display */}
              {error && (
                <div className="flex items-center gap-3 p-4 bg-red-500/10 border border-red-500/30 rounded-lg text-red-400 mt-4">
                  <AlertCircle className="w-5 h-5 flex-shrink-0" />
                  <span>{error}</span>
                  <button
                    onClick={() => setError(null)}
                    className="ml-auto p-1 hover:bg-red-500/20 rounded"
                  >
                    <X className="w-4 h-4" />
                  </button>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Input Area */}
        <div className="border-t border-border-color p-4">
          <form onSubmit={handleSubmit} className="max-w-4xl mx-auto">
            <div className="relative">
              <textarea
                ref={inputRef}
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    handleSubmit();
                  }
                }}
                placeholder="Enter a research topic or question..."
                rows={1}
                className="w-full px-4 py-3 pr-12 bg-input-bg border border-border-color rounded-xl resize-none focus:outline-none focus:border-accent transition-colors"
                disabled={isLoading}
              />
              <button
                type="submit"
                disabled={!query.trim() || isLoading}
                className="absolute right-2 bottom-2 p-2 bg-accent hover:bg-accent-hover disabled:bg-gray-600 disabled:cursor-not-allowed rounded-lg transition-colors"
              >
                {isLoading ? (
                  <Loader2 className="w-5 h-5 animate-spin" />
                ) : (
                  <Search className="w-5 h-5" />
                )}
              </button>
            </div>
            <div className="text-xs text-gray-500 mt-2 text-center">
              Press Enter to search • Shift+Enter for new line
            </div>
          </form>
        </div>
      </main>
    </div>
  );
}

export default App;
