import { useEffect, useRef, useState } from 'react';
import Plotly from 'plotly.js-dist-min';
import { BarChart3, Filter, RotateCcw } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api, type AnalyticsFilters } from '../lib/api';
import type { AnalyticsResponse } from '../types/api';
import { ErrorState, LoadingState } from '../components/LoadingState';

export function AnalyticsPage() {
  const [filters, setFilters] = useState<AnalyticsFilters>({});
  const [data, setData] = useState<AnalyticsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const corrRef = useRef<HTMLDivElement>(null);

  const load = async (activeFilters: AnalyticsFilters) => {
    setLoading(true);
    setError('');
    try {
      const res = await api.getAnalytics(activeFilters);
      setData(res);
    } catch (err: any) {
      setError(err?.response?.data?.detail || err?.message || 'Failed to load analytics');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load(filters);
  }, [filters]);

  useEffect(() => {
    if (!data?.correlation?.labels?.length || !corrRef.current) return;
    Plotly.react(
      corrRef.current,
      [
        {
          z: data.correlation.matrix,
          x: data.correlation.labels,
          y: data.correlation.labels,
          type: 'heatmap',
          colorscale: 'RdBu',
          zmid: 0,
          hovertemplate: '%{x} vs %{y}: %{z:.3f}<extra></extra>',
        },
      ],
      {
        paper_bgcolor: 'transparent',
        plot_bgcolor: 'transparent',
        font: { color: '#cbd5e1', size: 10 },
        margin: { t: 20, r: 20, b: 100, l: 120 },
      },
      { responsive: true, displayModeBar: false }
    );
  }, [data]);

  const setFilter = (k: keyof AnalyticsFilters, v: string) => {
    setFilters((prev) => ({ ...prev, [k]: v === 'All' ? undefined : v }));
  };

  const reset = () => setFilters({});

  if (error) return <ErrorState message={error} onRetry={() => load(filters)} />;
  if (!data && loading) return <LoadingState label="Computing filtered STATS19 analytics..." />;
  if (!data) return null;

  const fo = data.filter_options || {};

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white flex items-center gap-2.5">
            <BarChart3 className="h-6 w-6 text-cyan-400" />
            Exploratory Data Analysis & Safety Trends
          </h1>
          <p className="text-sm text-slate-400 mt-1">
            Interactive multi-dimensional breakdown of{' '}
            <span className="text-white font-semibold">{data.kpis.total_accidents.toLocaleString()}</span> matching
            collisions across weather, road condition, vehicle category, driver age, and time.
          </p>
        </div>
        <button
          onClick={reset}
          className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-900 px-3.5 py-2 text-xs font-medium text-slate-200 hover:border-cyan-500/40 transition"
        >
          <RotateCcw className="h-3.5 w-3.5" />
          Reset Filters
        </button>
      </div>

      {/* Live Multi-Filter Bar */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
        <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
          <Filter className="h-3.5 w-3.5 text-cyan-400" />
          Live Dataset Filters
        </div>
        <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-3">
          {[
            { key: 'region', label: 'Region', items: fo.regions || [] },
            { key: 'severity', label: 'Severity', items: fo.severities || [] },
            { key: 'weather', label: 'Weather', items: fo.weather_conditions || [] },
            { key: 'road_type', label: 'Road Type', items: fo.road_types || [] },
            { key: 'vehicle_category', label: 'Vehicle', items: fo.vehicle_categories || [] },
            { key: 'urban_or_rural', label: 'Area', items: fo.urban_or_rural || [] },
          ].map((f) => (
            <select
              key={f.key}
              value={filters[f.key as keyof AnalyticsFilters] || 'All'}
              onChange={(e) => setFilter(f.key as keyof AnalyticsFilters, e.target.value)}
              className="rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100 focus:border-cyan-500 focus:outline-none"
            >
              <option value="All">All {f.label}s</option>
              {f.items.map((opt) => (
                <option key={opt} value={opt}>
                  {opt}
                </option>
              ))}
            </select>
          ))}
        </div>
      </div>

      {/* Quick Filtered Summary Strip */}
      <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
        {[
          { label: 'Matching Crashes', value: data.kpis.total_accidents.toLocaleString() },
          { label: 'Severe Rate (S+F)', value: `${data.kpis.severe_rate_pct}%` },
          { label: 'Fatal Rate', value: `${data.kpis.fatal_rate_pct}%` },
          { label: 'Nighttime Share', value: `${data.kpis.night_share_pct}%` },
          { label: 'Vulnerable Vehicles', value: `${data.kpis.vulnerable_vehicle_pct}%` },
        ].map((item) => (
          <div key={item.label} className="rounded-xl border border-slate-800 bg-slate-900/60 p-3.5">
            <p className="text-[11px] text-slate-400">{item.label}</p>
            <p className="text-lg font-bold text-white tabular-nums mt-0.5">{item.value}</p>
          </div>
        ))}
      </div>

      {/* Chart Row 1: Weather & Road Type */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
          <h2 className="text-sm font-semibold text-white mb-1">Weather Impact Analysis</h2>
          <p className="text-xs text-slate-400 mb-4">Severe collision rate (%) across weather conditions</p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.by_weather} layout="vertical" margin={{ left: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis type="number" stroke="#94a3b8" fontSize={11} unit="%" />
                <YAxis type="category" dataKey="label" width={145} stroke="#94a3b8" fontSize={10} />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: 12 }} />
                <Bar dataKey="serious_or_fatal_rate" fill="#38bdf8" name="Severe Rate %" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
          <h2 className="text-sm font-semibold text-white mb-1">Vehicle Category Analysis</h2>
          <p className="text-xs text-slate-400 mb-4">Severe rate (%) highlights vulnerable road users</p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.by_vehicle}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="label" stroke="#94a3b8" fontSize={10} angle={-18} textAnchor="end" height={55} />
                <YAxis stroke="#94a3b8" fontSize={11} unit="%" />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: 12 }} />
                <Bar dataKey="serious_or_fatal_rate" fill="#f59e0b" name="Severe Rate %" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Chart Row 2: Road Surface & Monthly Trend */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
          <h2 className="text-sm font-semibold text-white mb-1">Road Surface & Lighting</h2>
          <p className="text-xs text-slate-400 mb-4">Collision volume by surface condition</p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.by_road_surface}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="label" stroke="#94a3b8" fontSize={10} />
                <YAxis stroke="#94a3b8" fontSize={11} />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: 12 }} />
                <Bar dataKey="slight" stackId="a" fill="#10b981" name="Slight" />
                <Bar dataKey="serious" stackId="a" fill="#f59e0b" name="Serious" />
                <Bar dataKey="fatal" stackId="a" fill="#ef4444" name="Fatal" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
          <h2 className="text-sm font-semibold text-white mb-1">Monthly Accident Pattern (2023)</h2>
          <p className="text-xs text-slate-400 mb-4">Total crashes and severe rate across the year</p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data.by_month}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="label" stroke="#94a3b8" fontSize={11} tickFormatter={(m) => `M${m}`} />
                <YAxis yAxisId="left" stroke="#94a3b8" fontSize={11} />
                <YAxis yAxisId="right" orientation="right" stroke="#f59e0b" fontSize={11} unit="%" />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: 12 }} />
                <Line yAxisId="left" type="monotone" dataKey="total" stroke="#38bdf8" strokeWidth={2.5} name="Total Crashes" />
                <Line yAxisId="right" type="monotone" dataKey="serious_or_fatal_rate" stroke="#f59e0b" strokeWidth={2} name="Severe %" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Correlation Heatmap (Plotly.js) */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
        <h2 className="text-sm font-semibold text-white mb-1">Feature Correlation Matrix (Plotly)</h2>
        <p className="text-xs text-slate-400 mb-3">
          Pearson correlation across numeric/engineered features and ordinal severity (0=Slight, 1=Serious, 2=Fatal)
        </p>
        <div ref={corrRef} className="w-full h-[460px]" />
      </div>
    </div>
  );
}
