import axios from 'axios';
import type {
  AccidentMapResponse,
  AnalyticsResponse,
  AuthUser,
  DatasetInfoResponse,
  FeatureImportanceResponse,
  HealthResponse,
  ModelPerformanceResponse,
  PredictionHistoryItem,
  PredictionPayload,
  PredictionResponse,
  ReportItem,
} from '../types/api';

export const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '/api';

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 30000,
  headers: { 'Content-Type': 'application/json' },
});

apiClient.interceptors.request.use((config) => {
  const token = localStorage.getItem('rakshak_token');
  if (token) {
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

export interface AnalyticsFilters {
  region?: string;
  severity?: string;
  weather?: string;
  road_type?: string;
  light_condition?: string;
  urban_or_rural?: string;
  day_of_week?: string;
  vehicle_category?: string;
}

export const api = {
  getHealth: () => apiClient.get<HealthResponse>('/health').then((r) => r.data),
  getAnalytics: (filters: AnalyticsFilters = {}) =>
    apiClient.get<AnalyticsResponse>('/analytics', { params: filters }).then((r) => r.data),
  predictSeverity: (payload: PredictionPayload) =>
    apiClient.post<PredictionResponse>('/predict', payload).then((r) => r.data),
  getPredictionHistory: (limit = 25) =>
    apiClient.get<{ count: number; items: PredictionHistoryItem[] }>('/predictions/history', { params: { limit } }).then((r) => r.data),
  getModelPerformance: () =>
    apiClient.get<ModelPerformanceResponse>('/model-performance').then((r) => r.data),
  getFeatureImportance: () =>
    apiClient.get<FeatureImportanceResponse>('/feature-importance').then((r) => r.data),
  getAccidentMap: (params: { region?: string; severity?: string; road_type?: string; urban_or_rural?: string; max_points?: number } = {}) =>
    apiClient.get<AccidentMapResponse>('/accident-map', { params }).then((r) => r.data),
  getDatasetInfo: () =>
    apiClient.get<DatasetInfoResponse>('/dataset-info').then((r) => r.data),
  listReports: () =>
    apiClient.get<{ items: ReportItem[] }>('/reports').then((r) => r.data),
  generateReport: (title: string, region?: string) =>
    apiClient.post<ReportItem>('/reports/generate', { title, region: region || null }).then((r) => r.data),
  register: (full_name: string, email: string, password: string) =>
    apiClient.post<{ access_token: string; user: AuthUser }>('/auth/register', { full_name, email, password }).then((r) => r.data),
  login: (email: string, password: string) =>
    apiClient.post<{ access_token: string; user: AuthUser }>('/auth/login', { email, password }).then((r) => r.data),
  getMe: () => apiClient.get<AuthUser>('/auth/me').then((r) => r.data),
};
