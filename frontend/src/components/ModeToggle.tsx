import { Search, MessageCircle } from 'lucide-react';

type Mode = 'research' | 'ask';

interface ModeToggleProps {
  mode: Mode;
  onModeChange: (mode: Mode) => void;
  disabled?: boolean;
  analysisComplete?: boolean;
}

export function ModeToggle({ 
  mode, 
  onModeChange, 
  disabled = false,
  analysisComplete = false 
}: ModeToggleProps) {
  return (
    <div className="flex items-center gap-1 p-1 bg-input-bg rounded-xl border border-border-color">
      <button
        onClick={() => onModeChange('research')}
        disabled={disabled}
        className={`flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium transition-all duration-200 ${
          mode === 'research'
            ? 'bg-accent text-white shadow-md'
            : 'text-gray-400 hover:text-white hover:bg-sidebar-hover'
        } ${disabled ? 'opacity-50 cursor-not-allowed' : ''}`}
      >
        <Search className="w-4 h-4" />
        <span>Research</span>
      </button>
      <button
        onClick={() => onModeChange('ask')}
        disabled={disabled || !analysisComplete}
        className={`flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium transition-all duration-200 ${
          mode === 'ask'
            ? 'bg-accent text-white shadow-md'
            : 'text-gray-400 hover:text-white hover:bg-sidebar-hover'
        } ${disabled || !analysisComplete ? 'opacity-50 cursor-not-allowed' : ''}`}
        title={!analysisComplete ? 'Complete a research analysis first' : ''}
      >
        <MessageCircle className="w-4 h-4" />
        <span>Ask</span>
        {!analysisComplete && (
          <span className="text-xs bg-gray-700 px-1.5 py-0.5 rounded">
            locked
          </span>
        )}
      </button>
    </div>
  );
}

export default ModeToggle;
