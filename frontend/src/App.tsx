import { BrowserRouter, Route, Routes, Navigate } from 'react-router-dom';
import { Layout } from './components/Layout';
import { OverviewPage } from './pages/OverviewPage';
import { PredictPage } from './pages/PredictPage';
import { AnalyticsPage } from './pages/AnalyticsPage';
import { GeoMapPage } from './pages/GeoMapPage';
import { ModelsPage } from './pages/ModelsPage';
import { ExplainabilityPage } from './pages/ExplainabilityPage';
import { ReportsPage } from './pages/ReportsPage';

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<OverviewPage />} />
          <Route path="/predict" element={<PredictPage />} />
          <Route path="/analytics" element={<AnalyticsPage />} />
          <Route path="/map" element={<GeoMapPage />} />
          <Route path="/models" element={<ModelsPage />} />
          <Route path="/explainability" element={<ExplainabilityPage />} />
          <Route path="/reports" element={<ReportsPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}
