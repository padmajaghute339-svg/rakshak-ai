import { useEffect, useState } from 'react';
import { BrainCircuit, Info, Sparkles } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../lib/api';
import type { FeatureImportanceResponse } from '../types/api';
import { ErrorState, LoadingState } from '../components/LoadingState';

export function ExplainabilityPage() {
  const [data, setData] = useState<FeatureImportanceResponse | null>(null);
  const [error, setError] = useState('');

  useEffect(() => {
    api
      .getFeatureImportance()
      .then(setData)
      .catch((err) => setError(err?.message || 'Failed to load SHAP feature importance'));
  }, []);

  if (error) return <ErrorState message={error} />;
  if (!data) return <LoadingState label="Loading global SHAP attributions..." />;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white flex items-center gap-2.5">
          <BrainCircuit className="h-6 w-6 text-cyan-400" />
          Explainable AI (SHAP Global Feature Attribution)
        </h1>
        <p className="text-sm text-slate-400 mt-1">
          Computed via <span className="text-white font-medium">{data.method}</span> on{' '}
          <span className="text-white font-medium">{data.champion_model}</span> across{' '}
          {data.samples_explained} held-out STATS19 2023 test observations.
        </p>
      </div>

      {/* Prominent Correlation vs Causation Callout */}
      <div className="rounded-2xl border border-amber-500/30 bg-amber-500/10 p-4 flex items-start gap-3 text-xs sm:text-sm text-amber-100 leading-relaxed">
        <Info className="h-5 w-5 shrink-0 text-amber-400 mt-0.5" />
        <div>
          <p className="font-semibold text-amber-300 mb-0.5">Correlation & Model Attribution ≠ Causation</p>
          <p>{data.causation_disclaimer}</p>
        </div>
      </div>

      {/* Grouped Original Feature Importance */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
          <h2 className="text-sm font-semibold text-white mb-1 flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-cyan-400" />
            Aggregated Mean |SHAP| by Original Feature
          </h2>
          <p className="text-xs text-slate-400 mb-4">One-hot dummies summed back to interpretable domain groups</p>
          <div className="h-[420px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.grouped_features} layout="vertical" margin={{ left: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis type="number" stroke="#94a3b8" fontSize={10} />
                <YAxis type="category" dataKey="label" width={145} stroke="#94a3b8" fontSize={11} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: 12 }}
                  formatter={(v: number) => [v.toFixed(5), 'Mean |SHAP|']}
                />
                <Bar dataKey="importance" fill="#38bdf8" radius={[0, 5, 5, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Top Encoded Features */}
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
          <h2 className="text-sm font-semibold text-white mb-1">Top Specific Encoded Predictors (SHAP)</h2>
          <p className="text-xs text-slate-400 mb-4">Individual levels/signals with highest average model impact</p>
          <div className="h-[420px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.top_encoded_features.slice(0, 15)} layout="vertical" margin={{ left: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis type="number" stroke="#94a3b8" fontSize={10} />
                <YAxis type="category" dataKey="label" width={175} stroke="#94a3b8" fontSize={10} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: 12 }}
                  formatter={(v: number) => [v.toFixed(5), 'Mean |SHAP|']}
                />
                <Bar dataKey="importance" fill="#10b981" radius={[0, 5, 5, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Native Model Importance Table */}
      {data.native_model_importance.length > 0 && (
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 overflow-x-auto">
          <h2 className="text-sm font-semibold text-white mb-3">
            Cross-Check: Native Model Feature Importance ({data.champion_model})
          </h2>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
            {data.native_model_importance.slice(0, 12).map((item, i) => (
              <div key={item.feature} className="rounded-xl border border-slate-800 bg-slate-950/60 p-3">
                <div className="flex items-center justify-between text-xs mb-1.5">
                  <span className="text-slate-300 truncate pr-2">
                    {i + 1}. {item.label}
                  </span>
                  <span className="font-mono text-cyan-300 shrink-0">{(item.importance * 100).toFixed(2)}%</span>
                </div>
                <div className="h-1.5 rounded-full bg-slate-800 overflow-hidden">
                  <div
                    className="h-full rounded-full bg-cyan-500"
                    style={{ width: `${Math.min(100, item.importance * 400)}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
