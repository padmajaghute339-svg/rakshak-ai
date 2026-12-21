import { useEffect, useRef, useState } from 'react';
import Plotly from 'plotly.js-dist-min';
import { Flame, Layers, MapPin, ShieldAlert } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api, API_BASE_URL } from '../lib/api';
import type { AccidentMapResponse } from '../types/api';
import { ErrorState, LoadingState } from '../components/LoadingState';

export function GeoMapPage() {
  const [region, setRegion] = useState('All');
  const [severity, setSeverity] = useState('All');
  const [roadType, setRoadType] = useState('All');
  const [mapMode, setMapMode] = useState<'plotly' | 'folium'>('plotly');
  const [data, setData] = useState<AccidentMapResponse | null>(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);
  const plotRef = useRef<HTMLDivElement>(null);

  const load = async () => {
    setLoading(true);
    setError('');
    try {
      const res = await api.getAccidentMap({
        region: region === 'All' ? undefined : region,
        severity: severity === 'All' ? undefined : severity,
        road_type: roadType === 'All' ? undefined : roadType,
        max_points: 2500,
      });
      setData(res);
    } catch (err: any) {
      setError(err?.response?.data?.detail || err?.message || 'Failed to load geospatial data');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, [region, severity, roadType]);

  useEffect(() => {
    if (mapMode !== 'plotly' || !data || !plotRef.current) return;
    const bySev = {
      Slight: data.points.filter((p) => p.severity === 'Slight'),
      Serious: data.points.filter((p) => p.severity === 'Serious'),
      Fatal: data.points.filter((p) => p.severity === 'Fatal'),
    };
    const traces = [
      {
        name: 'Slight',
        type: 'scattermap',
        lat: bySev.Slight.map((p) => p.lat),
        lon: bySev.Slight.map((p) => p.lon),
        text: bySev.Slight.map((p) => `${p.region} · ${p.road_type} (${p.speed_limit_mph} mph)<br>${p.weather} · ${p.date}`),
        marker: { size: 5, color: '#10b981', opacity: 0.55 },
        hovertemplate: '%{text}<extra>Slight</extra>',
      },
      {
        name: 'Serious',
        type: 'scattermap',
        lat: bySev.Serious.map((p) => p.lat),
        lon: bySev.Serious.map((p) => p.lon),
        text: bySev.Serious.map((p) => `${p.region} · ${p.road_type} (${p.speed_limit_mph} mph)<br>${p.weather} · ${p.date}`),
        marker: { size: 6.5, color: '#f59e0b', opacity: 0.72 },
        hovertemplate: '%{text}<extra>Serious</extra>',
      },
      {
        name: 'Fatal',
        type: 'scattermap',
        lat: bySev.Fatal.map((p) => p.lat),
        lon: bySev.Fatal.map((p) => p.lon),
        text: bySev.Fatal.map((p) => `${p.region} · ${p.road_type} (${p.speed_limit_mph} mph)<br>${p.weather} · ${p.date}`),
        marker: { size: 9, color: '#ef4444', opacity: 0.9 },
        hovertemplate: '%{text}<extra>Fatal</extra>',
      },
    ];

    const centerLat = data.points.length
      ? data.points.reduce((a, b) => a + b.lat, 0) / data.points.length
      : 53.5;
    const centerLon = data.points.length
      ? data.points.reduce((a, b) => a + b.lon, 0) / data.points.length
      : -1.8;

    Plotly.react(
      plotRef.current,
      traces,
      {
        paper_bgcolor: 'transparent',
        plot_bgcolor: 'transparent',
        font: { color: '#cbd5e1' },
        margin: { t: 0, r: 0, b: 0, l: 0 },
        map: {
          style: 'carto-darkmatter',
          center: { lat: centerLat, lon: centerLon },
          zoom: region === 'All' ? 5.2 : 7.5,
        },
        legend: {
          orientation: 'h',
          x: 0.02,
          y: 0.98,
          bgcolor: 'rgba(15,23,42,0.85)',
        },
      },
      { responsive: true, displayModeBar: true }
    );
  }, [data, mapMode, region]);

  if (error) return <ErrorState message={error} onRetry={load} />;
  if (!data && loading) return <LoadingState label="Loading real GPS coordinates and hotspots..." />;
  if (!data) return null;

  const fo = data.filter_options || {};
  const foliumUrl = `${API_BASE_URL}/accident-map/folium`;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white flex items-center gap-2.5">
            <MapPin className="h-6 w-6 text-cyan-400" />
            Geospatial AI & Accident Hotspots
          </h1>
          <p className="text-sm text-slate-400 mt-1">
            {data.coordinate_source} · Displaying{' '}
            <span className="text-white font-semibold">{data.points_returned.toLocaleString()}</span> sampled points
            from <span className="text-white font-semibold">{data.total_matching.toLocaleString()}</span> matching records.
          </p>
        </div>

        <div className="flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-900 p-1">
          <button
            onClick={() => setMapMode('plotly')}
            className={`px-3 py-1.5 rounded-lg text-xs font-medium flex items-center gap-1.5 transition ${
              mapMode === 'plotly' ? 'bg-cyan-500 text-slate-950' : 'text-slate-300 hover:text-white'
            }`}
          >
            <Layers className="h-3.5 w-3.5" />
            Plotly OSM Map
          </button>
          <button
            onClick={() => setMapMode('folium')}
            className={`px-3 py-1.5 rounded-lg text-xs font-medium flex items-center gap-1.5 transition ${
              mapMode === 'folium' ? 'bg-cyan-500 text-slate-950' : 'text-slate-300 hover:text-white'
            }`}
          >
            <Flame className="h-3.5 w-3.5" />
            Folium Heatmap
          </button>
        </div>
      </div>

      {/* Filters */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
        <select
          value={region}
          onChange={(e) => setRegion(e.target.value)}
          className="rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100"
        >
          <option value="All">All Regions</option>
          {(fo.regions || []).map((r) => (
            <option key={r} value={r}>{r}</option>
          ))}
        </select>
        <select
          value={severity}
          onChange={(e) => setSeverity(e.target.value)}
          className="rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100"
        >
          <option value="All">All Severities</option>
          {['Slight', 'Serious', 'Fatal'].map((s) => (
            <option key={s} value={s}>{s}</option>
          ))}
        </select>
        <select
          value={roadType}
          onChange={(e) => setRoadType(e.target.value)}
          className="rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100"
        >
          <option value="All">All Road Types</option>
          {(fo.road_types || []).map((rt) => (
            <option key={rt} value={rt}>{rt}</option>
          ))}
        </select>
      </div>

      {/* Map Canvas */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900/80 overflow-hidden">
        {mapMode === 'plotly' ? (
          <div ref={plotRef} className="w-full h-[520px]" />
        ) : (
          <iframe
            title="Folium Accident Heatmap"
            src={foliumUrl}
            className="w-full h-[520px] border-0 bg-slate-950"
          />
        )}
      </div>

      {/* Regional & Road Breakdown */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
          <h2 className="text-sm font-semibold text-white mb-3">Severe Rate by Road Type (%)</h2>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.road_summary} layout="vertical" margin={{ left: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis type="number" stroke="#94a3b8" fontSize={11} unit="%" />
                <YAxis type="category" dataKey="road_type" width={135} stroke="#94a3b8" fontSize={10} />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: 12 }} />
                <Bar dataKey="severe_rate_pct" fill="#f59e0b" name="Severe %" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* DBSCAN Hotspot Table */}
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 overflow-x-auto">
          <div className="flex items-center justify-between mb-3">
            <h2 className="text-sm font-semibold text-white flex items-center gap-2">
              <ShieldAlert className="h-4 w-4 text-rose-400" />
              Top DBSCAN Hotspots ({data.hotspot_metadata?.total_clusters_found ?? 0} total)
            </h2>
            <span className="text-[11px] font-mono text-slate-400">
              eps={data.hotspot_metadata?.eps_km}km · min={data.hotspot_metadata?.min_samples}
            </span>
          </div>
          <table className="w-full text-xs text-left">
            <thead className="text-slate-400 border-b border-slate-800">
              <tr>
                <th className="py-2 pr-3">Region</th>
                <th className="py-2 pr-3">Road</th>
                <th className="py-2 pr-3 text-right">Severe</th>
                <th className="py-2 pr-3 text-right">Fatal</th>
                <th className="py-2 text-right">Coords</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {data.hotspots.slice(0, 8).map((h) => (
                <tr key={h.cluster_id} className="hover:bg-slate-800/40">
                  <td className="py-2 pr-3 font-medium text-slate-200">{h.region}</td>
                  <td className="py-2 pr-3 text-slate-400">{h.dominant_road_type}</td>
                  <td className="py-2 pr-3 text-right text-amber-300 font-mono">{h.total_severe}</td>
                  <td className="py-2 pr-3 text-right text-rose-400 font-mono">{h.fatal_count}</td>
                  <td className="py-2 text-right font-mono text-slate-400">
                    {h.latitude.toFixed(3)}, {h.longitude.toFixed(3)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
