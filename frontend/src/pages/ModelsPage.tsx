import { useEffect, useState } from 'react';
import { Award, BrainCircuit, Cpu, Info } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../lib/api';
import type { ModelBenchmarkRow, ModelPerformanceResponse } from '../types/api';
import { ErrorState, LoadingState } from '../components/LoadingState';

const CLASSES = ['Slight', 'Serious', 'Fatal'];

export function ModelsPage() {
  const [perf, setPerf] = useState<ModelPerformanceResponse | null>(null);
  const [selected, setSelected] = useState<ModelBenchmarkRow | null>(null);
  const [error, setError] = useState('');

  useEffect(() => {
    api
      .getModelPerformance()
      .then((res) => {
        setPerf(res);
        setSelected(res.models?.[0] || null);
      })
      .catch((err) => setError(err?.message || 'Failed to load model metrics'));
  }, []);

  if (error) return <ErrorState message={error} />;
  if (!perf) return <LoadingState label="Loading model evaluation & ANN metrics..." />;

  const ann = perf.ann_training;
  const curveData = (ann?.loss || []).map((lossVal, idx) => ({
    epoch: idx + 1,
    train_loss: lossVal,
    val_loss: ann?.val_loss?.[idx] ?? null,
    train_acc: ann?.accuracy?.[idx] ?? null,
    val_acc: ann?.val_accuracy?.[idx] ?? null,
  }));

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white flex items-center gap-2.5">
          <Cpu className="h-6 w-6 text-cyan-400" />
          Model Laboratory: 9 Classical ML + Keras Tabular ANN
        </h1>
        <p className="text-sm text-slate-400 mt-1">
          Evaluated on the same holdout split ({perf.test_rows.toLocaleString()} test / {perf.train_rows.toLocaleString()} train rows
          from {perf.full_dataset_rows.toLocaleString()} total STATS19 records; {perf.transformed_feature_count} preprocessed features).
        </p>
      </div>

      {/* Champion & Deep Learning Comparison Note */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="rounded-2xl border border-cyan-500/30 bg-cyan-500/10 p-5 space-y-1.5">
          <div className="flex items-center gap-2 text-cyan-300 font-semibold text-sm">
            <Award className="h-4 w-4" />
            Selected Champion: {perf.champion_model}
          </div>
          <p className="text-xs text-slate-300 leading-relaxed">
            Selection formula: <span className="font-mono text-cyan-200">{perf.selection_criterion}</span>
          </p>
        </div>

        {perf.deep_learning_comparison && (
          <div className="rounded-2xl border border-slate-700 bg-slate-900/70 p-5 space-y-1.5">
            <div className="flex items-center gap-2 text-indigo-300 font-semibold text-sm">
              <BrainCircuit className="h-4 w-4" />
              Deep Learning vs Classical ML Verdict
            </div>
            <p className="text-xs text-slate-300 leading-relaxed">{perf.deep_learning_comparison.summary}</p>
          </div>
        )}
      </div>

      {/* Comparison Bar Chart */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
        <h2 className="text-sm font-semibold text-white mb-1">Macro F1 vs Severe ROC-AUC Across All Models</h2>
        <p className="text-xs text-slate-400 mb-4">Real holdout validation scores — click any table row below to inspect its confusion matrix</p>
        <div className="h-80">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={perf.models} margin={{ bottom: 40 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="model_name" stroke="#94a3b8" fontSize={10} angle={-22} textAnchor="end" interval={0} height={68} />
              <YAxis stroke="#94a3b8" fontSize={11} domain={[0, 1]} />
              <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: 12 }} />
              <Legend />
              <Bar dataKey="macro_f1" fill="#38bdf8" name="Macro F1" radius={[4, 4, 0, 0]} />
              <Bar dataKey="severe_or_fatal_roc_auc" fill="#10b981" name="Severe ROC-AUC" radius={[4, 4, 0, 0]} />
              <Bar dataKey="severe_recall" fill="#f59e0b" name="Severe Recall" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Leaderboard Table */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 overflow-x-auto">
        <h2 className="text-sm font-semibold text-white mb-3">Full Model Benchmark Table</h2>
        <table className="w-full text-xs text-left">
          <thead className="text-slate-400 border-b border-slate-800">
            <tr>
              <th className="py-2.5 pr-3">Model</th>
              <th className="py-2.5 pr-3">Family</th>
              <th className="py-2.5 pr-3">Imbalance</th>
              <th className="py-2.5 pr-3 text-right">CV F1</th>
              <th className="py-2.5 pr-3 text-right">Macro F1</th>
              <th className="py-2.5 pr-3 text-right">Wt F1</th>
              <th className="py-2.5 pr-3 text-right">Severe AUC</th>
              <th className="py-2.5 pr-3 text-right">Severe Rec</th>
              <th className="py-2.5 pr-3 text-right">Score</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/70">
            {perf.models.map((m) => (
              <tr
                key={m.model_name}
                onClick={() => setSelected(m)}
                className={`cursor-pointer transition ${
                  selected?.model_name === m.model_name ? 'bg-cyan-500/10' : 'hover:bg-slate-800/40'
                }`}
              >
                <td className="py-2.5 pr-3 font-semibold text-white">
                  {m.model_name}
                  {m.model_name === perf.champion_model && (
                    <span className="ml-2 rounded bg-cyan-500/20 px-1.5 py-0.5 text-[10px] text-cyan-300">CHAMPION</span>
                  )}
                </td>
                <td className="py-2.5 pr-3 text-slate-400">{m.model_family}</td>
                <td className="py-2.5 pr-3 font-mono text-[11px] text-slate-400">{m.imbalance_strategy}</td>
                <td className="py-2.5 pr-3 text-right font-mono text-slate-300">
                  {m.cv_macro_f1_mean !== null ? m.cv_macro_f1_mean.toFixed(4) : '—'}
                </td>
                <td className="py-2.5 pr-3 text-right font-mono text-cyan-300">{m.macro_f1.toFixed(4)}</td>
                <td className="py-2.5 pr-3 text-right font-mono text-slate-300">{m.weighted_f1.toFixed(4)}</td>
                <td className="py-2.5 pr-3 text-right font-mono text-emerald-300">{m.severe_or_fatal_roc_auc.toFixed(4)}</td>
                <td className="py-2.5 pr-3 text-right font-mono text-amber-300">{m.severe_recall.toFixed(4)}</td>
                <td className="py-2.5 pr-3 text-right font-mono font-bold text-white">{m.selection_score.toFixed(4)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Selected Model Confusion Matrix + Per-Class */}
      {selected && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
            <h3 className="text-sm font-semibold text-white mb-3">Confusion Matrix — {selected.model_name}</h3>
            <div className="grid grid-cols-4 gap-2 text-xs">
              <div />
              {CLASSES.map((c) => (
                <div key={c} className="text-center text-slate-400 font-medium">Pred: {c}</div>
              ))}
              {selected.confusion_matrix.map((row, ri) => (
                <div key={`row-${ri}`} className="contents">
                  <div className="flex items-center text-slate-400 font-medium">True: {CLASSES[ri]}</div>
                  {row.map((val, ci) => {
                    const isDiag = ri === ci;
                    return (
                      <div
                        key={`cell-${ri}-${ci}`}
                        className={`rounded-xl py-4 text-center font-mono font-bold border ${
                          isDiag
                            ? 'bg-emerald-500/20 border-emerald-500/40 text-emerald-200'
                            : 'bg-slate-950/70 border-slate-800 text-slate-300'
                        }`}
                      >
                        {val.toLocaleString()}
                      </div>
                    );
                  })}
                </div>
              ))}
            </div>
          </div>

          <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
            <h3 className="text-sm font-semibold text-white mb-3">Class-Wise Precision, Recall & F1</h3>
            <table className="w-full text-xs text-left">
              <thead className="text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-2">Class</th>
                  <th className="py-2 text-right">Precision</th>
                  <th className="py-2 text-right">Recall</th>
                  <th className="py-2 text-right">F1-Score</th>
                  <th className="py-2 text-right">Support</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {CLASSES.map((cls) => {
                  const m = selected.per_class[cls];
                  if (!m) return null;
                  return (
                    <tr key={cls}>
                      <td className="py-2.5 font-semibold text-white">{cls}</td>
                      <td className="py-2.5 text-right font-mono">{m.precision.toFixed(4)}</td>
                      <td className="py-2.5 text-right font-mono">{m.recall.toFixed(4)}</td>
                      <td className="py-2.5 text-right font-mono text-cyan-300">{m.f1_score.toFixed(4)}</td>
                      <td className="py-2.5 text-right font-mono text-slate-400">{m.support.toLocaleString()}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Keras Tabular ANN Training Curves */}
      {ann && curveData.length > 0 && (
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 space-y-4">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold text-white flex items-center gap-2">
                <BrainCircuit className="h-4 w-4 text-indigo-400" />
                TensorFlow / Keras Tabular ANN Training Curves ({ann.epochs_run} epochs)
              </h2>
              <p className="text-xs text-slate-400 mt-0.5">
                {ann.architecture?.optimizer} · {ann.architecture?.loss} · {ann.architecture?.total_params?.toLocaleString()} parameters
              </p>
            </div>
            <div className="inline-flex items-center gap-1.5 text-[11px] text-slate-400 rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1">
              <Info className="h-3.5 w-3.5 text-cyan-400" />
              {ann.architecture?.early_stopping}
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="h-64">
              <p className="text-xs text-slate-400 mb-2">Training vs Validation Loss</p>
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={curveData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="epoch" stroke="#94a3b8" fontSize={11} />
                  <YAxis stroke="#94a3b8" fontSize={11} />
                  <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: 12 }} />
                  <Legend />
                  <Line type="monotone" dataKey="train_loss" stroke="#38bdf8" name="Train Loss" strokeWidth={2} />
                  <Line type="monotone" dataKey="val_loss" stroke="#f59e0b" name="Val Loss" strokeWidth={2} />
                </LineChart>
              </ResponsiveContainer>
            </div>
            <div className="h-64">
              <p className="text-xs text-slate-400 mb-2">Training vs Validation Accuracy</p>
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={curveData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="epoch" stroke="#94a3b8" fontSize={11} />
                  <YAxis stroke="#94a3b8" fontSize={11} domain={[0, 1]} />
                  <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: 12 }} />
                  <Legend />
                  <Line type="monotone" dataKey="train_acc" stroke="#10b981" name="Train Acc" strokeWidth={2} />
                  <Line type="monotone" dataKey="val_acc" stroke="#ef4444" name="Val Acc" strokeWidth={2} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
