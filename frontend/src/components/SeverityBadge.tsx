interface SeverityBadgeProps {
  severity: string;
  size?: 'sm' | 'md' | 'lg';
}

export function SeverityBadge({ severity, size = 'md' }: SeverityBadgeProps) {
  const styles: Record<string, string> = {
    Slight: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
    Serious: 'bg-amber-500/15 text-amber-300 border-amber-500/30',
    Fatal: 'bg-rose-500/15 text-rose-300 border-rose-500/30',
  };
  const sizes = {
    sm: 'text-[11px] px-2 py-0.5',
    md: 'text-xs px-2.5 py-1',
    lg: 'text-sm px-3.5 py-1.5 font-semibold',
  };
  const dotColors: Record<string, string> = {
    Slight: 'bg-emerald-400',
    Serious: 'bg-amber-400',
    Fatal: 'bg-rose-400',
  };

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border font-medium ${styles[severity] || 'bg-slate-800 text-slate-300 border-slate-700'} ${sizes[size]}`}
    >
      <span className={`h-1.5 w-1.5 rounded-full ${dotColors[severity] || 'bg-slate-400'}`} />
      {severity}
    </span>
  );
}
