import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { motion } from 'framer-motion';
import {
  Activity,
  AlertOctagon,
  ArrowRight,
  Clock,
  ShieldAlert,
  TrendingUp,
  Users,
} from 'lucide-react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../lib/api';
import type { AnalyticsResponse, ModelPerformanceResponse } from '../types/api';
import { MetricCard } from '../components/MetricCard';
import { ErrorState, LoadingState } from '../components/LoadingState';

const SEV_COLORS: Record<string, string> = {
  Slight: '#10b981',
  Serious: '#f59e0b',
  Fatal: '#ef4444',
};

export function OverviewPage() {
  const [analytics, setAnalytics] = useState<AnalyticsResponse | null>(null);
  const [models, setModels] = useState<ModelPerformanceResponse | null>(null);
  const [error, setError] = useState('');

  const load = async () => {
    setError('');
    try {
      const [a, m] = await Promise.all([api.getAnalytics(), api.getModelPerformance()]);
      setAnalytics(a);
      setModels(m);
    } catch (err: any) {
      setError(err?.response?.data?.detail || err?.message || 'Unable to connect to FastAPI backend.');
    }
  };

  useEffect(() => {
    load();
  }, []);

  if (error) return <ErrorState message={error} onRetry={load} />;
  if (!analytics) return <LoadingState label="Loading RAKSHAK AI executive dashboard..." />;

  const { kpis } = analytics;
  const championRow = models?.models?.find((r) => r.model_name === models.champion_model) || models?.models?.[0];

  return (
    <div className="space-y-8">
      {/* Hero Banner */}
      <motion.section
        initial={{ opacity: 0, y: 14 }}
        animate={{ opacity: 1, y: 0 }}
        className="relative overflow-hidden rounded-3xl border border-slate-800 bg-gradient-to-br from-slate-900 via-slate-900 to-cyan-950/50 p-6 sm:p-8"
      >
        <div className="max-w-3xl space-y-4">
          <span className="inline-flex items-center gap-2 rounded-full border border-cyan-500/30 bg-cyan-500/10 px-3 py-1 text-xs font-medium text-cyan-300">
            <Activity className="h-3.5 w-3.5" />
            Official UK DfT STATS19 2023 · Real-Time ML + SHAP Platform
          </span>
          <h1 className="text-3xl sm:text-4xl font-extrabold tracking-tight text-white">
            RAKSHAK AI Command Center
          </h1>
          <p className="text-sm sm:text-base text-slate-300 leading-relaxed">
            End-to-end road accident severity intelligence powered by{' '}
            <span className="text-white font-semibold">{kpis.total_accidents.toLocaleString()}</span> real validated
            collisions, 9 classical ML classifiers, a TensorFlow/Keras tabular ANN, SHAP explainability, and
            GeoPandas/DBSCAN spatial hotspot detection.
          </p>
          <div className="flex flex-wrap gap-3 pt-1">
            <Link
              to="/predict"
              className="inline-flex items-center gap-2 rounded-xl bg-cyan-500 px-5 py-2.5 text-sm font-semibold text-slate-950 hover:bg-cyan-400 transition"
            >
              <ShieldAlert className="h-4 w-4" />
              Run Severity Prediction
              <ArrowRight className="h-4 w-4" />
            </Link>
            <Link
              to="/map"
              className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-900/90 px-5 py-2.5 text-sm font-medium text-slate-200 hover:border-cyan-500/40 hover:text-white transition"
            >
              Explore Hotspot Map
            </Link>
          </div>
        </div>
      </motion.section>

      {/* KPI Row */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <MetricCard
          title="Total Collisions"
          value={kpis.total_accidents.toLocaleString()}
          subtitle={`${kpis.total_casualties.toLocaleString()} total casualties recorded`}
          icon={Users}
          accent="cyan"
          delay={0.05}
        />
        <MetricCard
          title="Severe Rate (Serious + Fatal)"
          value={`${kpis.severe_rate_pct.toFixed(1)}%`}
          subtitle={`${(kpis.serious_count + kpis.fatal_count).toLocaleString()} high-severity crashes`}
          icon={AlertOctagon}
          accent="amber"
          delay={0.1}
        />
        <MetricCard
          title="Fatal Collisions"
          value={kpis.fatal_count.toLocaleString()}
          subtitle={`${kpis.fatal_rate_pct.toFixed(2)}% of total cleaned records`}
          icon={ShieldAlert}
          accent="rose"
          delay={0.15}
        />
        <MetricCard
          title="Champion Model"
          value={championRow ? `${(championRow.severe_or_fatal_roc_auc * 100).toFixed(1)}% AUC` : '—'}
          subtitle={
            championRow
              ? `${championRow.model_name} · Macro F1 ${(championRow.macro_f1).toFixed(3)}`
              : 'Model metrics loading'
          }
          icon={TrendingUp}
          accent="emerald"
          delay={0.2}
        />
      </div>

      {/* Charts Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Severity Breakdown Pie */}
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
          <h2 className="text-sm font-semibold text-white mb-1">Severity Distribution</h2>
          <p className="text-xs text-slate-400 mb-4">Real class balance across cleaned dataset</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={analytics.severity_breakdown}
                  dataKey="count"
                  nameKey="severity"
                  innerRadius={58}
                  outerRadius={88}
                  paddingAngle={3}
                >
                  {analytics.severity_breakdown.map((entry) => (
                    <Cell key={entry.severity} fill={SEV_COLORS[entry.severity] || '#64748b'} />
                  ))}
                </Pie>
                <Tooltip
                  contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: 12 }}
                  formatter={(v: number, name: string) => [v.toLocaleString(), name]}
                />
              </PieChart>
            </ResponsiveContainer>
          </div>
          <div className="grid grid-cols-3 gap-2 pt-2 border-t border-slate-800">
            {analytics.severity_breakdown.map((s) => (
              <div key={s.severity} className="text-center">
                <p className="text-xs text-slate-400">{s.severity}</p>
                <p className="text-sm font-bold text-white">{s.pct}%</p>
              </div>
            ))}
          </div>
        </div>

        {/* Hourly Severe Rate Trend */}
        <div className="lg:col-span-2 rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h2 className="text-sm font-semibold text-white">Severe Collision Rate by Hour of Day</h2>
              <p className="text-xs text-slate-400">Serious + Fatal share (%) across 24-hour cycle</p>
            </div>
            <Clock className="h-4 w-4 text-rose-400" />
          </div>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={analytics.by_hour}>
                <defs>
                  <linearGradient id="sevGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#ef4444" stopOpacity={0.35} />
                    <stop offset="95%" stopColor="#ef4444" stopOpacity={0.02} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="label" stroke="#94a3b8" fontSize={11} tickFormatter={(h) => `${h}h`} />
                <YAxis stroke="#94a3b8" fontSize={11} unit="%" />
                <Tooltip
                  contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: 12 }}
                  formatter={(v: number) => [`${v}%`, 'Severe Rate']}
                  labelFormatter={(l) => `Hour: ${l}:00`}
                />
                <Area type="monotone" dataKey="serious_or_fatal_rate" stroke="#ef4444" fill="url(#sevGrad)" strokeWidth={2.5} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Regional & Road Type Highlights */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
          <h2 className="text-sm font-semibold text-white mb-1">Collisions by Region</h2>
          <p className="text-xs text-slate-400 mb-4">Real STATS19 volume grouped by police force region</p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={analytics.by_region.slice(0, 10)} layout="vertical" margin={{ left: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis type="number" stroke="#94a3b8" fontSize={11} />
                <YAxis type="category" dataKey="label" width={125} stroke="#94a3b8" fontSize={11} />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: 12 }} />
                <Bar dataKey="slight" stackId="a" fill="#10b981" name="Slight" />
                <Bar dataKey="serious" stackId="a" fill="#f59e0b" name="Serious" />
                <Bar dataKey="fatal" stackId="a" fill="#ef4444" name="Fatal" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
          <h2 className="text-sm font-semibold text-white mb-1">Severe Rate by Speed Limit</h2>
          <p className="text-xs text-slate-400 mb-4">Higher speed limits strongly correlate with severe injury outcomes</p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={analytics.by_speed_limit}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="label" stroke="#94a3b8" fontSize={11} tickFormatter={(v) => `${v} mph`} />
                <YAxis stroke="#94a3b8" fontSize={11} unit="%" />
                <Tooltip
                  contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: 12 }}
                  formatter={(v: number) => [`${v}%`, 'Severe Rate (S+F)']}
                />
                <Bar dataKey="serious_or_fatal_rate" fill="#38bdf8" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
}
