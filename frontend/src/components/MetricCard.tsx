import { motion } from 'framer-motion';
import type { LucideIcon } from 'lucide-react';

interface MetricCardProps {
  title: string;
  value: string | number;
  subtitle?: string;
  icon: LucideIcon;
  accent?: 'cyan' | 'emerald' | 'amber' | 'rose' | 'indigo';
  delay?: number;
}

const ACCENTS = {
  cyan: 'from-cyan-500/15 to-blue-500/5 border-cyan-500/25 text-cyan-400',
  emerald: 'from-emerald-500/15 to-teal-500/5 border-emerald-500/25 text-emerald-400',
  amber: 'from-amber-500/15 to-orange-500/5 border-amber-500/25 text-amber-400',
  rose: 'from-rose-500/15 to-red-500/5 border-rose-500/25 text-rose-400',
  indigo: 'from-indigo-500/15 to-violet-500/5 border-indigo-500/25 text-indigo-400',
};

export function MetricCard({
  title,
  value,
  subtitle,
  icon: Icon,
  accent = 'cyan',
  delay = 0,
}: MetricCardProps) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.35, delay }}
      className="rounded-2xl border border-slate-800/80 bg-slate-900/70 p-5 backdrop-blur-sm hover:border-slate-700 transition-colors"
    >
      <div className="flex items-start justify-between gap-3">
        <div className="space-y-1.5 min-w-0">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400">{title}</p>
          <p className="text-2xl font-bold tracking-tight text-white tabular-nums">{value}</p>
          {subtitle && <p className="text-xs text-slate-400 leading-relaxed">{subtitle}</p>}
        </div>
        <div className={`shrink-0 rounded-xl border bg-gradient-to-br p-2.5 ${ACCENTS[accent]}`}>
          <Icon className="h-5 w-5" />
        </div>
      </div>
    </motion.div>
  );
}
