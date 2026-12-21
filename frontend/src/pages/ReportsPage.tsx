import { useEffect, useState } from 'react';
import { Database, Download, FileText, History, Loader2, ShieldCheck } from 'lucide-react';
import { api, API_BASE_URL } from '../lib/api';
import type { DatasetInfoResponse, PredictionHistoryItem, ReportItem } from '../types/api';
import { SeverityBadge } from '../components/SeverityBadge';
import { ErrorState, LoadingState } from '../components/LoadingState';

export function ReportsPage() {
  const [dsInfo, setDsInfo] = useState<DatasetInfoResponse | null>(null);
  const [history, setHistory] = useState<PredictionHistoryItem[]>([]);
  const [reports, setReports] = useState<ReportItem[]>([]);
  const [reportTitle, setReportTitle] = useState('RAKSHAK AI Safety Audit Report');
  const [regionFilter, setRegionFilter] = useState('All');
  const [generating, setGenerating] = useState(false);
  const [error, setError] = useState('');

  const loadAll = async () => {
    setError('');
    try {
      const [ds, h, r] = await Promise.all([
        api.getDatasetInfo(),
        api.getPredictionHistory(20),
        api.listReports(),
      ]);
      setDsInfo(ds);
      setHistory(h.items);
      setReports(r.items);
    } catch (err: any) {
      setError(err?.message || 'Failed to load data quality & reports');
    }
  };

  useEffect(() => {
    loadAll();
  }, []);

  const handleGenerate = async (e: React.FormEvent) => {
    e.preventDefault();
    setGenerating(true);
    try {
      await api.generateReport(reportTitle, regionFilter === 'All' ? undefined : regionFilter);
      const r = await api.listReports();
      setReports(r.items);
    } catch (err: any) {
      setError(err?.response?.data?.detail || 'Report generation failed.');
    } finally {
      setGenerating(false);
    }
  };

  if (error) return <ErrorState message={error} onRetry={loadAll} />;
  if (!dsInfo) return <LoadingState label="Loading dataset quality report and audit logs..." />;

  const regions = dsInfo.feature_schema?.categorical_options?.region || [];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white flex items-center gap-2.5">
          <FileText className="h-6 w-6 text-cyan-400" />
          Dataset Provenance, Quality Report & PDF Exports
        </h1>
        <p className="text-sm text-slate-400 mt-1">
          Transparent audit of data cleaning, leakage prevention, Chi-square significance tests, prediction history
          stored in SQLAlchemy/PostgreSQL, and downloadable ReportLab PDF reports.
        </p>
      </div>

      {/* Dataset Quality Overview */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        <div className="lg:col-span-2 rounded-2xl border border-slate-800 bg-slate-900/70 p-5 space-y-4">
          <h2 className="text-sm font-semibold text-white flex items-center gap-2">
            <Database className="h-4 w-4 text-cyan-400" />
            {dsInfo.dataset_name}
          </h2>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
            <div className="rounded-xl bg-slate-950/70 border border-slate-800 p-3">
              <p className="text-slate-400">Raw Collisions</p>
              <p className="text-lg font-bold text-white">{dsInfo.raw_collision_rows.toLocaleString()}</p>
            </div>
            <div className="rounded-xl bg-slate-950/70 border border-slate-800 p-3">
              <p className="text-slate-400">Raw Vehicles</p>
              <p className="text-lg font-bold text-white">{dsInfo.raw_vehicle_rows.toLocaleString()}</p>
            </div>
            <div className="rounded-xl bg-slate-950/70 border border-slate-800 p-3">
              <p className="text-slate-400">Cleaned Rows</p>
              <p className="text-lg font-bold text-emerald-400">{dsInfo.cleaned_rows.toLocaleString()}</p>
            </div>
            <div className="rounded-xl bg-slate-950/70 border border-slate-800 p-3">
              <p className="text-slate-400">Post-Clean NaN</p>
              <p className="text-lg font-bold text-emerald-400">{dsInfo.post_cleaning_missing}</p>
            </div>
          </div>

          <div className="rounded-xl border border-emerald-500/25 bg-emerald-500/10 p-3.5 text-xs text-emerald-100 space-y-1">
            <p className="font-semibold flex items-center gap-1.5 text-emerald-300">
              <ShieldCheck className="h-4 w-4" />
              Post-Outcome Data Leakage Excluded from ML Training
            </p>
            <p className="font-mono text-[11px] text-emerald-200/90">
              {dsInfo.excluded_leakage_columns.join(', ')}
            </p>
          </div>
        </div>

        {/* Generate PDF Report */}
        <form onSubmit={handleGenerate} className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 space-y-4">
          <h2 className="text-sm font-semibold text-white">Generate PDF Safety Audit</h2>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Report Title</label>
            <input
              value={reportTitle}
              onChange={(e) => setReportTitle(e.target.value)}
              required
              className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
            />
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Region Scope</label>
            <select
              value={regionFilter}
              onChange={(e) => setRegionFilter(e.target.value)}
              className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
            >
              <option value="All">All UK Regions</option>
              {regions.map((r) => (
                <option key={r} value={r}>{r}</option>
              ))}
            </select>
          </div>
          <button
            type="submit"
            disabled={generating}
            className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-cyan-500 py-2.5 text-xs font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-60 transition"
          >
            {generating ? <Loader2 className="h-4 w-4 animate-spin" /> : <Download className="h-4 w-4" />}
            {generating ? 'Building PDF...' : 'Generate PDF Report'}
          </button>

          {reports.length > 0 && (
            <div className="pt-2 border-t border-slate-800 space-y-2 max-h-40 overflow-y-auto">
              {reports.map((rep) => (
                <div key={rep.id} className="flex items-center justify-between text-xs bg-slate-950/60 border border-slate-800 rounded-lg px-2.5 py-2">
                  <div className="min-w-0 pr-2">
                    <p className="text-slate-200 truncate">{rep.title}</p>
                    <p className="text-[10px] text-slate-500">{rep.filter_region} · {(rep.file_size_bytes / 1024).toFixed(1)} KB</p>
                  </div>
                  <a
                    href={`${API_BASE_URL}/reports/${rep.id}/download`}
                    target="_blank"
                    rel="noreferrer"
                    className="text-cyan-400 hover:underline shrink-0 font-medium"
                  >
                    PDF
                  </a>
                </div>
              ))}
            </div>
          )}
        </form>
      </div>

      {/* Chi-Square Statistical Significance Table */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 overflow-x-auto">
        <h2 className="text-sm font-semibold text-white mb-3">Chi-Square Independence Tests (Feature vs Severity)</h2>
        <table className="w-full text-xs text-left">
          <thead className="text-slate-400 border-b border-slate-800">
            <tr>
              <th className="py-2 pr-3">Feature</th>
              <th className="py-2 pr-3 text-right">Chi² Statistic</th>
              <th className="py-2 pr-3 text-right">DoF</th>
              <th className="py-2 pr-3 text-right">p-value</th>
              <th className="py-2 pr-3 text-right">Cramér's V</th>
              <th className="py-2 text-right">Significant (p&lt;0.05)</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/70">
            {dsInfo.chi_square_tests.map((t) => (
              <tr key={t.feature}>
                <td className="py-2 pr-3 font-medium text-slate-200">{t.feature}</td>
                <td className="py-2 pr-3 text-right font-mono">{t.chi2.toLocaleString()}</td>
                <td className="py-2 pr-3 text-right font-mono text-slate-400">{t.dof}</td>
                <td className="py-2 pr-3 text-right font-mono text-slate-300">{t.p_value.toExponential(2)}</td>
                <td className="py-2 pr-3 text-right font-mono text-cyan-300">{t.cramers_v.toFixed(4)}</td>
                <td className="py-2 text-right text-emerald-400 font-semibold">{t.significant_005 ? 'Yes' : 'No'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Prediction History Database Log */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 overflow-x-auto">
        <h2 className="text-sm font-semibold text-white mb-3 flex items-center gap-2">
          <History className="h-4 w-4 text-cyan-400" />
          Recent Prediction Audit History (Database)
        </h2>
        {history.length === 0 ? (
          <p className="text-xs text-slate-500 py-4">No predictions logged yet. Run a prediction on the Predict page to populate this database log.</p>
        ) : (
          <table className="w-full text-xs text-left">
            <thead className="text-slate-400 border-b border-slate-800">
              <tr>
                <th className="py-2 pr-3">ID</th>
                <th className="py-2 pr-3">Severity</th>
                <th className="py-2 pr-3">Model</th>
                <th className="py-2 pr-3">Region</th>
                <th className="py-2 pr-3 text-right">Speed</th>
                <th className="py-2 pr-3 text-right">P(Fatal)</th>
                <th className="py-2 text-right">Confidence</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {history.map((h) => (
                <tr key={h.id}>
                  <td className="py-2 pr-3 font-mono text-slate-400">#{h.id}</td>
                  <td className="py-2 pr-3"><SeverityBadge severity={h.predicted_severity} size="sm" /></td>
                  <td className="py-2 pr-3 text-slate-300">{h.model_used}</td>
                  <td className="py-2 pr-3 text-slate-400">{h.region || '—'}</td>
                  <td className="py-2 pr-3 text-right font-mono">{h.speed_limit_mph ?? '—'} mph</td>
                  <td className="py-2 pr-3 text-right font-mono text-rose-400">{(h.prob_fatal * 100).toFixed(1)}%</td>
                  <td className="py-2 text-right font-mono text-white">{(h.confidence * 100).toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
