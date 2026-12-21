import { useEffect, useState } from 'react';
import { NavLink, Outlet } from 'react-router-dom';
import {
  Activity,
  BarChart3,
  BrainCircuit,
  Cpu,
  FileText,
  LogOut,
  MapPin,
  Menu,
  ShieldAlert,
  Sparkles,
  UserCircle2,
  X,
} from 'lucide-react';
import { api } from '../lib/api';
import type { AuthUser, HealthResponse } from '../types/api';
import { AuthModal } from './AuthModal';

const NAV_ITEMS = [
  { to: '/', label: 'Overview', icon: Activity },
  { to: '/predict', label: 'Predict Severity', icon: ShieldAlert },
  { to: '/analytics', label: 'Safety Analytics', icon: BarChart3 },
  { to: '/map', label: 'Geospatial Map', icon: MapPin },
  { to: '/models', label: 'Model Lab & ANN', icon: Cpu },
  { to: '/explainability', label: 'Explainable AI', icon: BrainCircuit },
  { to: '/reports', label: 'Data & Reports', icon: FileText },
];

export function Layout() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [authOpen, setAuthOpen] = useState(false);
  const [user, setUser] = useState<AuthUser | null>(null);

  useEffect(() => {
    api.getHealth().then(setHealth).catch(() => setHealth(null));
    if (localStorage.getItem('rakshak_token')) {
      api.getMe().then(setUser).catch(() => localStorage.removeItem('rakshak_token'));
    }
  }, []);

  const logout = () => {
    localStorage.removeItem('rakshak_token');
    setUser(null);
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:flex lg:w-64 lg:flex-col border-r border-slate-800/80 bg-slate-950/95 sticky top-0 h-screen">
        <div className="px-5 py-6 border-b border-slate-800/70">
          <div className="flex items-center gap-3">
            <div className="h-10 w-10 rounded-xl bg-gradient-to-br from-cyan-500 to-blue-600 flex items-center justify-center shadow-lg shadow-cyan-500/20">
              <ShieldAlert className="h-5 w-5 text-white" />
            </div>
            <div>
              <h1 className="font-extrabold text-base tracking-tight text-white">RAKSHAK AI</h1>
              <p className="text-[11px] text-slate-400">Road Safety Intelligence</p>
            </div>
          </div>
        </div>

        <nav className="flex-1 px-3 py-4 space-y-1 overflow-y-auto">
          {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === '/'}
              className={({ isActive }) =>
                `flex items-center gap-3 rounded-xl px-3.5 py-2.5 text-sm font-medium transition-all ${
                  isActive
                    ? 'bg-cyan-500/15 text-cyan-300 border border-cyan-500/30'
                    : 'text-slate-400 hover:bg-slate-900 hover:text-slate-100 border border-transparent'
                }`
              }
            >
              <Icon className="h-4 w-4 shrink-0" />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>

        {/* System Status & Optional Auth */}
        <div className="p-4 border-t border-slate-800/70 space-y-3">
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3 text-xs space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="text-slate-400">API Status</span>
              <span className="inline-flex items-center gap-1.5 font-medium text-emerald-400">
                <span className={`h-2 w-2 rounded-full ${health?.model_loaded ? 'bg-emerald-400' : 'bg-amber-400'}`} />
                {health ? (health.model_loaded ? 'Live' : 'Degraded') : 'Offline'}
              </span>
            </div>
            <div className="flex items-center justify-between text-slate-400">
              <span>Dataset</span>
              <span className="font-mono text-slate-200">
                {health?.dataset_rows ? health.dataset_rows.toLocaleString() : '—'} rows
              </span>
            </div>
            <div className="flex items-center justify-between text-slate-400">
              <span>DB Engine</span>
              <span className="font-mono text-slate-200 uppercase">
                {health?.database_dialect || '—'}
              </span>
            </div>
          </div>

          {user ? (
            <div className="flex items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-900 px-3 py-2">
              <div className="min-w-0">
                <p className="text-xs font-semibold text-white truncate">{user.full_name}</p>
                <p className="text-[11px] text-slate-400 truncate">{user.email}</p>
              </div>
              <button onClick={logout} title="Sign Out" className="text-slate-400 hover:text-rose-400 p-1">
                <LogOut className="h-4 w-4" />
              </button>
            </div>
          ) : (
            <button
              onClick={() => setAuthOpen(true)}
              className="w-full flex items-center justify-center gap-2 rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-200 hover:border-cyan-500/40 hover:text-cyan-300 transition"
            >
              <UserCircle2 className="h-4 w-4" />
              <span>Analyst Sign In</span>
            </button>
          )}
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Top Mobile Header */}
        <header className="lg:hidden sticky top-0 z-30 flex items-center justify-between border-b border-slate-800 bg-slate-950/90 px-4 py-3 backdrop-blur-md">
          <div className="flex items-center gap-2.5">
            <ShieldAlert className="h-5 w-5 text-cyan-400" />
            <span className="font-extrabold text-sm tracking-tight">RAKSHAK AI</span>
          </div>
          <button
            onClick={() => setMobileOpen(!mobileOpen)}
            className="rounded-lg border border-slate-800 p-2 text-slate-300"
          >
            {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
          </button>
        </header>

        {/* Mobile Drawer */}
        {mobileOpen && (
          <div className="lg:hidden fixed inset-x-0 top-[57px] z-20 border-b border-slate-800 bg-slate-950/98 px-4 py-3 space-y-1 shadow-2xl">
            {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
              <NavLink
                key={to}
                to={to}
                end={to === '/'}
                onClick={() => setMobileOpen(false)}
                className={({ isActive }) =>
                  `flex items-center gap-3 rounded-xl px-3.5 py-2.5 text-sm font-medium ${
                    isActive ? 'bg-cyan-500/15 text-cyan-300' : 'text-slate-300'
                  }`
                }
              >
                <Icon className="h-4 w-4" />
                <span>{label}</span>
              </NavLink>
            ))}
          </div>
        )}

        <main className="flex-1 w-full max-w-[1440px] mx-auto px-4 sm:px-6 lg:px-8 py-6 lg:py-8">
          <Outlet />
        </main>

        <footer className="border-t border-slate-900 px-6 py-4 text-xs text-slate-500 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Sparkles className="h-3.5 w-3.5 text-cyan-500" />
            <span>RAKSHAK AI · Powered by official UK DfT STATS19 2023 Open Government Data (OGL v3.0)</span>
          </div>
          <span>Predictions reflect statistical model associations, not physical causation.</span>
        </footer>
      </div>

      <AuthModal open={authOpen} onClose={() => setAuthOpen(false)} onSuccess={setUser} />
    </div>
  );
}
