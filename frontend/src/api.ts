import { Analysis, HistoryItem, FollowupResponse, ExportFormat, CitationStyle, ExportOptions, LogsResponse, ConversationSnapshot } from './types';

const API_BASE = '/api';

export async function checkHealth(): Promise<{
  status: string;
  api_keys: { openai: boolean; anthropic: boolean };
  model: string;
}> {
  const res = await fetch(`${API_BASE}/health`);
  if (!res.ok) throw new Error('Health check failed');
  return res.json();
}

export async function startAnalysis(
  query: string,
  maxIterations: number = 3
): Promise<Analysis> {
  const res = await fetch(`${API_BASE}/analyze`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query, max_iterations: maxIterations }),
  });
  if (!res.ok) throw new Error('Failed to start analysis');
  return res.json();
}

export async function getAnalysis(id: string): Promise<Analysis> {
  const res = await fetch(`${API_BASE}/analyze/${id}`);
  if (!res.ok) throw new Error('Analysis not found');
  return res.json();
}

export function streamProgress(
  id: string,
  onProgress: (data: any) => void,
  onDone: () => void,
  onError: (error: string) => void
): () => void {
  const eventSource = new EventSource(`${API_BASE}/analyze/${id}/stream`);

  eventSource.onmessage = (event) => {
    try {
      const data = JSON.parse(event.data);
      if (data.type === 'done') {
        eventSource.close();
        onDone();
      } else if (data.type === 'error') {
        onError(data.message);
      } else {
        onProgress(data);
      }
    } catch (e) {
      console.error('Failed to parse SSE data:', e);
    }
  };

  eventSource.onerror = () => {
    eventSource.close();
    onError('Connection lost');
  };

  return () => eventSource.close();
}

export async function getHistory(): Promise<HistoryItem[]> {
  const res = await fetch(`${API_BASE}/history`);
  if (!res.ok) throw new Error('Failed to fetch history');
  return res.json();
}

export async function deleteHistoryItem(id: string): Promise<void> {
  const res = await fetch(`${API_BASE}/history/${id}`, { method: 'DELETE' });
  if (!res.ok) throw new Error('Failed to delete');
}

export async function clearHistory(): Promise<void> {
  const res = await fetch(`${API_BASE}/history`, { method: 'DELETE' });
  if (!res.ok) throw new Error('Failed to clear history');
}

export async function askFollowup(
  analysisId: string,
  question: string
): Promise<FollowupResponse> {
  const res = await fetch(`${API_BASE}/analyze/${analysisId}/followup`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question }),
  });
  if (!res.ok) {
    const error = await res.json().catch(() => ({ detail: 'Failed to ask question' }));
    throw new Error(error.detail || 'Failed to ask question');
  }
  return res.json();
}

export async function getFollowupHistory(
  analysisId: string
): Promise<FollowupResponse[]> {
  const res = await fetch(`${API_BASE}/analyze/${analysisId}/followup`);
  if (!res.ok) throw new Error('Failed to fetch Q&A history');
  return res.json();
}

export async function revertConversation(
  analysisId: string,
  turnIndex: number
): Promise<{ status: string; turn_index: number; remaining_turns: number }> {
  const res = await fetch(`${API_BASE}/analyze/${analysisId}/followup/revert/${turnIndex}`, {
    method: 'POST',
  });
  if (!res.ok) throw new Error('Failed to revert conversation');
  return res.json();
}

export async function getConversationSnapshots(
  analysisId: string
): Promise<ConversationSnapshot[]> {
  const res = await fetch(`${API_BASE}/analyze/${analysisId}/conversation/snapshots`);
  if (!res.ok) throw new Error('Failed to fetch snapshots');
  return res.json();
}

export async function restoreFromSnapshot(
  analysisId: string,
  snapshotIndex: number
): Promise<{ status: string; snapshot_index: number; restored_turns: number }> {
  const res = await fetch(`${API_BASE}/analyze/${analysisId}/conversation/restore/${snapshotIndex}`, {
    method: 'POST',
  });
  if (!res.ok) throw new Error('Failed to restore from snapshot');
  return res.json();
}

export async function getExportOptions(): Promise<ExportOptions> {
  const res = await fetch(`${API_BASE}/export/formats`);
  if (!res.ok) throw new Error('Failed to fetch export options');
  return res.json();
}

export async function exportAnalysis(
  analysisId: string,
  format: ExportFormat,
  style: CitationStyle = 'apa'
): Promise<void> {
  const url = `${API_BASE}/analyze/${analysisId}/export?format=${format}&style=${style}`;
  const res = await fetch(url);
  
  if (!res.ok) {
    const error = await res.json().catch(() => ({ detail: 'Export failed' }));
    throw new Error(error.detail || 'Export failed');
  }
  
  // Get filename from Content-Disposition header
  const disposition = res.headers.get('Content-Disposition');
  let filename = `export.${format}`;
  if (disposition) {
    const match = disposition.match(/filename="?([^"]+)"?/);
    if (match) filename = match[1];
  }
  
  // Download the file
  const blob = await res.blob();
  const downloadUrl = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = downloadUrl;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(downloadUrl);
}

export async function getLogs(lines: number = 100, level: string = 'all'): Promise<LogsResponse> {
  const res = await fetch(`${API_BASE}/logs?lines=${lines}&level=${level}`);
  if (!res.ok) throw new Error('Failed to fetch logs');
  return res.json();
}

export function streamLogs(
  onLog: (message: string) => void,
  onError: (error: string) => void
): () => void {
  const eventSource = new EventSource(`${API_BASE}/logs/stream`);

  eventSource.onmessage = (event) => {
    try {
      const data = JSON.parse(event.data);
      onLog(data.message);
    } catch (e) {
      console.error('Failed to parse log:', e);
    }
  };

  eventSource.onerror = () => {
    eventSource.close();
    onError('Log stream disconnected');
  };

  return () => eventSource.close();
}
