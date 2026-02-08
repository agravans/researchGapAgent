import { useState, useRef, useEffect } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import {
  Send,
  Loader2,
  MessageCircle,
  ChevronRight,
  CheckCircle2,
  BookOpen,
  Target,
  Sparkles,
  ChevronDown,
  ChevronUp,
  Clock,
} from 'lucide-react';
import { Analysis, FollowupResponse } from '../types';

interface ConversationEntry {
  id: string;
  question: string;
  answer: string;
  timestamp: string;
  confidence: number;
  citations_used: number[];
  related_gaps: string[];
}

interface UnifiedReportViewProps {
  analysis: Analysis;
  qaHistory: FollowupResponse[];
  onAskQuestion: (question: string) => Promise<void>;
  isAskLoading: boolean;
}

export function UnifiedReportView({
  analysis,
  qaHistory,
  onAskQuestion,
  isAskLoading,
}: UnifiedReportViewProps) {
  const [question, setQuestion] = useState('');
  const [showHistory, setShowHistory] = useState(true);
  const conversationEndRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  // Scroll to bottom when new messages arrive
  useEffect(() => {
    if (qaHistory.length > 0) {
      conversationEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    }
  }, [qaHistory]);

  const handleSubmit = async (e?: React.FormEvent) => {
    e?.preventDefault();
    if (!question.trim() || isAskLoading) return;
    
    const q = question.trim();
    setQuestion('');
    await onAskQuestion(q);
  };

  const suggestedQuestions = [
    'What are the most promising research directions?',
    'Which gaps have the highest potential impact?',
    'What methodologies are commonly used in this field?',
    'Are there any contradictions in the current research?',
    'What would be a good starting point for a PhD thesis?',
    'Which gaps are suitable for a single researcher?',
  ];

  return (
    <div className="space-y-6">
      {/* Report Section */}
      <div className="markdown-content prose prose-invert max-w-none">
        <ReactMarkdown remarkPlugins={[remarkGfm]}>{analysis.report || 'No report available yet.'}</ReactMarkdown>
      </div>

      {/* Divider with Ask Section Header */}
      <div className="relative py-8">
        <div className="absolute inset-0 flex items-center">
          <div className="w-full border-t border-border-color"></div>
        </div>
        <div className="relative flex justify-center">
          <div className="flex items-center gap-3 px-6 py-2 bg-main-bg border border-accent/30 rounded-full">
            <Sparkles className="w-5 h-5 text-accent" />
            <span className="text-sm font-medium text-accent">Ask Follow-up Questions</span>
          </div>
        </div>
      </div>

      {/* Conversation Section */}
      <div className="bg-sidebar rounded-xl border border-border-color overflow-hidden">
        {/* Conversation Header */}
        <div className="flex items-center justify-between px-4 py-3 border-b border-border-color bg-input-bg">
          <div className="flex items-center gap-3">
            <MessageCircle className="w-5 h-5 text-accent" />
            <div>
              <div className="font-medium text-sm">Research Assistant</div>
              <div className="text-xs text-gray-500">
                Ask questions about the {analysis.papers_count} papers analyzed
              </div>
            </div>
          </div>
          {qaHistory.length > 0 && (
            <button
              onClick={() => setShowHistory(!showHistory)}
              className="flex items-center gap-1 text-xs text-gray-400 hover:text-white transition-colors"
            >
              {showHistory ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
              {qaHistory.length} {qaHistory.length === 1 ? 'conversation' : 'conversations'}
            </button>
          )}
        </div>

        {/* Conversation History */}
        {showHistory && qaHistory.length > 0 && (
          <div className="max-h-[600px] overflow-y-auto">
            <div className="p-4 space-y-6">
              {qaHistory.map((qa, i) => (
                <div key={i} className="space-y-4">
                  {/* User Question */}
                  <div className="flex justify-end">
                    <div className="max-w-[85%]">
                      <div className="text-xs text-gray-500 text-right mb-1 flex items-center justify-end gap-1">
                        <Clock className="w-3 h-3" />
                        {new Date(qa.timestamp || Date.now()).toLocaleTimeString()}
                      </div>
                      <div className="bg-accent/20 rounded-2xl rounded-tr-sm px-4 py-3 border border-accent/30">
                        <div className="text-sm">{qa.question}</div>
                      </div>
                    </div>
                  </div>

                  {/* AI Answer */}
                  <div className="flex justify-start">
                    <div className="max-w-[90%]">
                      <div className="bg-input-bg rounded-2xl rounded-tl-sm px-4 py-3 border border-border-color">
                        <div className="prose prose-invert prose-sm max-w-none">
                          <ReactMarkdown remarkPlugins={[remarkGfm]}>{qa.answer}</ReactMarkdown>
                        </div>

                        {/* Answer Metadata */}
                        <div className="flex flex-wrap items-center gap-3 mt-4 pt-3 border-t border-border-color text-xs">
                          {/* Confidence */}
                          <span
                            className={`flex items-center gap-1 ${
                              qa.confidence >= 0.8
                                ? 'text-green-400'
                                : qa.confidence >= 0.5
                                ? 'text-yellow-400'
                                : 'text-orange-400'
                            }`}
                          >
                            <CheckCircle2 className="w-3.5 h-3.5" />
                            {Math.round(qa.confidence * 100)}% confidence
                          </span>

                          {/* Citations */}
                          {qa.citations_used.length > 0 && (
                            <span className="flex items-center gap-1 text-gray-400">
                              <BookOpen className="w-3.5 h-3.5" />
                              {qa.citations_used.length} sources
                            </span>
                          )}

                          {/* Related Gaps */}
                          {qa.related_gaps.length > 0 && (
                            <span className="flex items-center gap-1 text-purple-400">
                              <Target className="w-3.5 h-3.5" />
                              {qa.related_gaps.length} gaps
                            </span>
                          )}
                        </div>

                        {/* Related Gaps Tags */}
                        {qa.related_gaps.length > 0 && (
                          <div className="mt-2 flex flex-wrap gap-1">
                            {qa.related_gaps.map((gap, j) => (
                              <span
                                key={j}
                                className="text-xs px-2 py-1 bg-purple-500/10 text-purple-400 rounded-full border border-purple-500/20"
                              >
                                {gap}
                              </span>
                            ))}
                          </div>
                        )}
                      </div>
                    </div>
                  </div>
                </div>
              ))}

              {/* Loading State */}
              {isAskLoading && (
                <div className="flex justify-start">
                  <div className="bg-input-bg rounded-2xl rounded-tl-sm px-4 py-3 flex items-center gap-3 border border-border-color">
                    <Loader2 className="w-5 h-5 animate-spin text-accent" />
                    <span className="text-sm text-gray-400">
                      Analyzing papers and formulating response...
                    </span>
                  </div>
                </div>
              )}
              
              <div ref={conversationEndRef} />
            </div>
          </div>
        )}

        {/* Suggested Questions (when no history) */}
        {qaHistory.length === 0 && (
          <div className="p-4">
            <div className="text-center py-4">
              <MessageCircle className="w-10 h-10 text-gray-600 mx-auto mb-3" />
              <div className="text-gray-400 mb-1">Start a conversation</div>
              <div className="text-sm text-gray-500 mb-4">
                Ask anything about the research gaps, methodologies, or findings
              </div>
            </div>
            
            <div className="space-y-2">
              <div className="text-xs text-gray-500 uppercase tracking-wide mb-2 px-1">
                Suggested Questions
              </div>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
                {suggestedQuestions.map((suggestion) => (
                  <button
                    key={suggestion}
                    onClick={() => setQuestion(suggestion)}
                    className="flex items-center gap-2 px-3 py-2 bg-input-bg hover:bg-border-color rounded-lg text-sm text-left transition-colors group"
                  >
                    <ChevronRight className="w-4 h-4 text-accent group-hover:translate-x-0.5 transition-transform" />
                    <span className="text-gray-300 group-hover:text-white transition-colors">
                      {suggestion}
                    </span>
                  </button>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* Input Area */}
        <div className="border-t border-border-color p-4 bg-input-bg/50">
          <form onSubmit={handleSubmit}>
            <div className="relative">
              <textarea
                ref={inputRef}
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    handleSubmit();
                  }
                }}
                placeholder="Ask a follow-up question..."
                rows={2}
                className="w-full px-4 py-3 pr-12 bg-main-bg border border-border-color rounded-xl resize-none focus:outline-none focus:border-accent transition-colors"
                disabled={isAskLoading}
              />
              <button
                type="submit"
                disabled={!question.trim() || isAskLoading}
                className="absolute right-2 bottom-2 p-2 bg-accent hover:bg-accent-hover disabled:bg-gray-600 disabled:cursor-not-allowed rounded-lg transition-colors"
              >
                {isAskLoading ? (
                  <Loader2 className="w-5 h-5 animate-spin" />
                ) : (
                  <Send className="w-5 h-5" />
                )}
              </button>
            </div>
            <div className="flex items-center justify-between mt-2 text-xs text-gray-500">
              <span>Press Enter to send • Shift+Enter for new line</span>
              {qaHistory.length > 0 && (
                <span className="text-accent">
                  Context includes {qaHistory.length} previous {qaHistory.length === 1 ? 'exchange' : 'exchanges'}
                </span>
              )}
            </div>
          </form>
        </div>
      </div>
    </div>
  );
}

export default UnifiedReportView;
