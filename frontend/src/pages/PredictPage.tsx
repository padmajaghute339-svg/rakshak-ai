import { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import {
  AlertCircle,
  BrainCircuit,
  Cpu,
  Info,
  Loader2,
  ShieldAlert,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../lib/api';
import type { DatasetInfoResponse, PredictionPayload, PredictionResponse } from '../types/api';
import { SeverityBadge } from '../components/SeverityBadge';
import { ErrorState, LoadingState } from '../components/LoadingState';

const REGION_COORDS: Record<string, [number, number]> = {
  'Greater London': [51.5074, -0.1278],
  'North West': [53.4808, -2.2426],
  'North East': [54.9783, -1.6178],
  'Yorkshire & Humber': [53.8008, -1.5491],
  'West Midlands': [52.4862, -1.8904],
  'East Midlands': [52.9548, -1.1581],
  'East of England': [52.2053, 0.1218],
  'South East': [51.2787, 0.5217],
  'South West': [51.4545, -2.5879],
  Wales: [51.4816, -3.1791],
  Scotland: [55.9533, -3.1883],
};

const INITIAL_FORM: PredictionPayload = {
  region: 'Greater London',
  latitude: 51.5074,
  longitude: -0.1278,
  day_of_week: 'Friday',
  month: 11,
  hour_of_day: 21,
  road_class: 'A Road',
  road_type: 'Single Carriageway',
  speed_limit_mph: 60,
  junction_detail: 'Not at Junction',
  junction_control: 'Not at Junction',
  light_condition: 'Darkness - No Lighting',
  weather_condition: 'Raining (No High Winds)',
  road_surface: 'Wet or Damp',
  urban_or_rural: 'Rural',
  vehicle_category: 'Motorcycle',
  vehicle_manoeuvre: 'Going Ahead Other',
  vehicle_age_years: 8,
  driver_age_band: '26-35',
  driver_sex: 'Male',
  number_of_vehicles: 1,
  model_choice: 'champion',
};

export function PredictPage() {
  const [dsInfo, setDsInfo] = useState<DatasetInfoResponse | null>(null);
  const [form, setForm] = useState<PredictionPayload>(INITIAL_FORM);
  const [result, setResult] = useState<PredictionResponse | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState('');
  const [loadErr, setLoadErr] = useState('');

  useEffect(() => {
    api
      .getDatasetInfo()
      .then((info) => {
        setDsInfo(info);
      })
      .catch((err) => setLoadErr(err?.message || 'Could not load model schema'));
  }, []);

  const opts = dsInfo?.feature_schema?.categorical_options || {};

  const update = <K extends keyof PredictionPayload>(key: K, value: PredictionPayload[K]) => {
    setForm((prev) => {
      const next = { ...prev, [key]: value };
      if (key === 'region' && typeof value === 'string' && REGION_COORDS[value]) {
        next.latitude = REGION_COORDS[value][0];
        next.longitude = REGION_COORDS[value][1];
      }
      return next;
    });
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError('');
    setSubmitting(true);
    try {
      const res = await api.predictSeverity(form);
      setResult(res);
    } catch (err: any) {
      setError(err?.response?.data?.detail || 'Prediction request failed.');
    } finally {
      setSubmitting(false);
    }
  };

  if (loadErr) return <ErrorState message={loadErr} />;
  if (!dsInfo) return <LoadingState label="Loading trained model schema..." />;

  const selectField = (label: string, key: keyof PredictionPayload, fallback: string[] = []) => {
    const options = opts[key as string] || fallback;
    return (
      <div>
        <label className="block text-xs font-medium text-slate-300 mb-1.5">{label}</label>
        <select
          value={String(form[key])}
          onChange={(e) => update(key, e.target.value as any)}
          className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-cyan-500 focus:outline-none"
        >
          {options.map((o) => (
            <option key={o} value={o}>
              {o}
            </option>
          ))}
        </select>
      </div>
    );
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white flex items-center gap-2.5">
          <ShieldAlert className="h-6 w-6 text-cyan-400" />
          Accident Severity Prediction & SHAP Explainability
        </h1>
        <p className="text-sm text-slate-400 mt-1">
          Submit pre-outcome roadway, weather, vehicle, and temporal inputs to run live inference via FastAPI,
          the fitted preprocessing pipeline, trained ML/ANN model, and SHAP explainer.
        </p>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Form Panel */}
        <form
          onSubmit={handleSubmit}
          className="xl:col-span-7 rounded-2xl border border-slate-800 bg-slate-900/70 p-6 space-y-5"
        >
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
            <h2 className="text-sm font-semibold text-white">Scenario Inputs</h2>
            <div className="flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-950 p-1">
              <button
                type="button"
                onClick={() => update('model_choice', 'champion')}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium flex items-center gap-1.5 transition ${
                  form.model_choice === 'champion' ? 'bg-cyan-500 text-slate-950' : 'text-slate-300 hover:text-white'
                }`}
              >
                <Cpu className="h-3.5 w-3.5" />
                {dsInfo.champion_model || 'Champion ML'}
              </button>
              <button
                type="button"
                onClick={() => update('model_choice', 'ann')}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium flex items-center gap-1.5 transition ${
                  form.model_choice === 'ann' ? 'bg-cyan-500 text-slate-950' : 'text-slate-300 hover:text-white'
                }`}
              >
                <BrainCircuit className="h-3.5 w-3.5" />
                Keras ANN
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
            {selectField('Region', 'region', Object.keys(REGION_COORDS))}
            {selectField('Urban or Rural', 'urban_or_rural', ['Urban', 'Rural'])}
            {selectField('Road Class', 'road_class', ['A Road', 'B Road', 'Motorway (M)', 'Unclassified'])}
            {selectField('Road Type', 'road_type', ['Single Carriageway', 'Dual Carriageway', 'Roundabout'])}
            {selectField('Junction Detail', 'junction_detail', ['Not at Junction', 'Crossroads', 'T or Staggered Junction'])}
            {selectField('Junction Control', 'junction_control', ['Not at Junction', 'Auto Traffic Signal', 'Give Way or Uncontrolled'])}
            {selectField('Weather Condition', 'weather_condition', ['Fine (No High Winds)', 'Raining (No High Winds)', 'Fog or Mist'])}
            {selectField('Road Surface', 'road_surface', ['Dry', 'Wet or Damp', 'Frost or Ice'])}
            {selectField('Light Condition', 'light_condition', ['Daylight', 'Darkness - Lights Lit', 'Darkness - No Lighting'])}
            {selectField('Vehicle Category', 'vehicle_category', ['Car', 'Motorcycle', 'Pedal Cycle', 'Goods Vehicle'])}
            {selectField('Vehicle Manoeuvre', 'vehicle_manoeuvre', ['Going Ahead Other', 'Turning Right', 'Turning Left'])}
            {selectField('Driver Age Band', 'driver_age_band', ['16-20', '21-25', '26-35', '36-45', '46-55', '56-65', '66-75'])}
            {selectField('Driver Sex', 'driver_sex', ['Male', 'Female', 'Unknown'])}
            {selectField('Day of Week', 'day_of_week', ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'])}

            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1.5">Speed Limit (mph)</label>
              <select
                value={form.speed_limit_mph}
                onChange={(e) => update('speed_limit_mph', Number(e.target.value))}
                className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-cyan-500 focus:outline-none"
              >
                {[20, 30, 40, 50, 60, 70].map((v) => (
                  <option key={v} value={v}>
                    {v} mph
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1.5">Hour of Day ({form.hour_of_day}:00)</label>
              <input
                type="range"
                min={0}
                max={23}
                value={form.hour_of_day}
                onChange={(e) => update('hour_of_day', Number(e.target.value))}
                className="w-full accent-cyan-500 mt-2"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1.5">Month (1-12)</label>
              <input
                type="number"
                min={1}
                max={12}
                value={form.month}
                onChange={(e) => update('month', Number(e.target.value))}
                className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-cyan-500 focus:outline-none"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1.5">Vehicles Involved</label>
              <input
                type="number"
                min={1}
                max={20}
                value={form.number_of_vehicles}
                onChange={(e) => update('number_of_vehicles', Number(e.target.value))}
                className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-cyan-500 focus:outline-none"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1.5">Vehicle Age (yrs)</label>
              <input
                type="number"
                min={0}
                max={50}
                step={0.5}
                value={form.vehicle_age_years}
                onChange={(e) => update('vehicle_age_years', Number(e.target.value))}
                className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-cyan-500 focus:outline-none"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1.5">Latitude (UK)</label>
              <input
                type="number"
                step="0.001"
                min={49.5}
                max={61.5}
                value={form.latitude}
                onChange={(e) => update('latitude', Number(e.target.value))}
                className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-cyan-500 focus:outline-none font-mono"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1.5">Longitude (UK)</label>
              <input
                type="number"
                step="0.001"
                min={-8.5}
                max={2.5}
                value={form.longitude}
                onChange={(e) => update('longitude', Number(e.target.value))}
                className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-cyan-500 focus:outline-none font-mono"
              />
            </div>
          </div>

          {error && (
            <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 flex items-center gap-2 text-xs text-rose-300">
              <AlertCircle className="h-4 w-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          <button
            type="submit"
            disabled={submitting}
            className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-cyan-500 py-3 text-sm font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-60 transition"
          >
            {submitting ? <Loader2 className="h-4 w-4 animate-spin" /> : <ShieldAlert className="h-4 w-4" />}
            {submitting ? 'Running Model + SHAP...' : 'Predict Accident Severity'}
          </button>
        </form>

        {/* Results & SHAP Panel */}
        <div className="xl:col-span-5 space-y-5">
          {!result ? (
            <div className="rounded-2xl border border-dashed border-slate-700 bg-slate-900/40 p-10 text-center space-y-3">
              <BrainCircuit className="h-10 w-10 mx-auto text-slate-600" />
              <h3 className="text-sm font-semibold text-slate-300">Ready for Live Prediction</h3>
              <p className="text-xs text-slate-500 max-w-sm mx-auto">
                Configure roadway, weather, vehicle, and location parameters on the left and click Predict to obtain
                real class probabilities and local SHAP feature contributions.
              </p>
            </div>
          ) : (
            <motion.div
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              className="space-y-5"
            >
              {/* Prediction Outcome */}
              <div className="rounded-2xl border border-slate-800 bg-slate-900/80 p-6 space-y-4">
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <p className="text-xs uppercase tracking-wider text-slate-400">Predicted Severity</p>
                    <div className="mt-2 flex items-center gap-3">
                      <SeverityBadge severity={result.predicted_severity} size="lg" />
                      <span className="text-xs text-slate-400">Risk: <strong className="text-white">{result.risk_level}</strong></span>
                    </div>
                  </div>
                  <div className="text-right">
                    <p className="text-xs text-slate-400">Confidence</p>
                    <p className="text-2xl font-bold text-white tabular-nums">{(result.confidence * 100).toFixed(1)}%</p>
                  </div>
                </div>

                {/* Probability Bars */}
                <div className="space-y-2.5 pt-2 border-t border-slate-800">
                  {(['Slight', 'Serious', 'Fatal'] as const).map((cls) => {
                    const pct = (result.probabilities[cls] || 0) * 100;
                    const color =
                      cls === 'Fatal' ? 'bg-rose-500' : cls === 'Serious' ? 'bg-amber-500' : 'bg-emerald-500';
                    return (
                      <div key={cls} className="space-y-1">
                        <div className="flex justify-between text-xs">
                          <span className="text-slate-300">{cls}</span>
                          <span className="font-mono text-white">{pct.toFixed(1)}%</span>
                        </div>
                        <div className="h-2 rounded-full bg-slate-800 overflow-hidden">
                          <div className={`h-full rounded-full ${color} transition-all duration-500`} style={{ width: `${pct}%` }} />
                        </div>
                      </div>
                    );
                  })}
                </div>

                <p className="text-xs text-slate-300 leading-relaxed pt-2 border-t border-slate-800">
                  {result.explanation_summary}
                </p>
                <div className="flex items-center justify-between text-[11px] text-slate-500">
                  <span>Model: {result.model_used}</span>
                  <span>Audit Log ID #{result.prediction_id}</span>
                </div>
              </div>

              {/* SHAP Local Feature Attribution Chart */}
              {result.top_contributors.length > 0 && (
                <div className="rounded-2xl border border-slate-800 bg-slate-900/80 p-5 space-y-3">
                  <div>
                    <h3 className="text-sm font-semibold text-white">Local SHAP Feature Contributions</h3>
                    <p className="text-xs text-slate-400">
                      Positive (red) pushes toward {result.predicted_severity}; negative (green) moderates it
                    </p>
                  </div>
                  <div className="h-72">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={result.top_contributors}
                        layout="vertical"
                        margin={{ left: 10, right: 16 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                        <XAxis type="number" stroke="#94a3b8" fontSize={10} />
                        <YAxis type="category" dataKey="label" width={145} stroke="#94a3b8" fontSize={10} />
                        <ReferenceLine x={0} stroke="#64748b" />
                        <Tooltip
                          contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: 10 }}
                          formatter={(v: number) => [v.toFixed(4), 'SHAP Value']}
                        />
                        <Bar dataKey="contribution" radius={[0, 4, 4, 0]}>
                          {result.top_contributors.map((entry) => (
                            <Cell
                              key={entry.feature}
                              fill={entry.contribution >= 0 ? '#ef4444' : '#10b981'}
                            />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}

              {/* Causation Disclaimer */}
              <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-3.5 flex gap-2.5 text-xs text-amber-200/90 leading-relaxed">
                <Info className="h-4 w-4 shrink-0 mt-0.5 text-amber-400" />
                <span>{result.causation_note}</span>
              </div>
            </motion.div>
          )}
        </div>
      </div>
    </div>
  );
}
