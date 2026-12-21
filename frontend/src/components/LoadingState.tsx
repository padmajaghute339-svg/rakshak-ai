import { AlertTriangle, Loader2 } from 'lucide-react';

export function LoadingState({ label = 'Loading real STATS19 data...' }: { label?: string }) {
  return (
    <div className="flex flex-col items-center justify-center py-20 gap-3 text-slate-400">
      <Loader2 className="h-7 w-7 animate-spin text-cyan-400" />
      <p className="text-sm">{label}</p>
    </div>
  );
}

export function ErrorState({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div className="rounded-2xl border border-rose-500/30 bg-rose-500/10 p-6 flex flex-col items-start gap-3">
      <div className="flex items-center gap-2 text-rose-300 font-semibold">
        <AlertTriangle className="h-5 w-5" />
        <span>Failed to load backend data</span>
      </div>
      <p className="text-sm text-rose-200/80">{message}</p>
      {onRetry && (
        <button
          onClick={onRetry}
          className="rounded-lg bg-rose-500/20 px-3.5 py-1.5 text-xs font-medium text-rose-200 hover:bg-rose-500/30 border border-rose-500/30 transition"
        >
          Retry Request
        </button>
      )}
    </div>
  );
}
