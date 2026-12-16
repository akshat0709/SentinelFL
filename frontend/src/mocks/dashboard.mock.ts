import { FLClient, FLRoundSummary } from '@/types/federated';
import { LogEntry } from '@/types/logs';

/**
 * Clearly marked offline preview mock data for the SentinelFL Dashboard.
 * Used ONLY when the FastAPI backend is offline or a workspace has no recorded
 * runs yet, so the dashboard remains inspectable without inventing numbers inside
 * UI components. Replace/bypass automatically once live API data is returned.
 */

export interface DashboardZoneCard {
  id: string;
  name: string;
  description: string;
  status: 'Active' | 'Paused' | 'Alert';
  metricLabel: string;
  metricValue: string;
  owner: string;
  to: string;
  isMock?: boolean;
}

export const MOCK_DASHBOARD_ZONES: DashboardZoneCard[] = [
  {
    id: 'mock-gw-01',
    name: 'Smart Home Gateway 01',
    description: 'CIC IoT 2023 partition — cameras, plugs & hubs',
    status: 'Active',
    metricLabel: 'Flows indexed',
    metricValue: '14,064',
    owner: 'Smart Home Silo',
    to: '/federated-learning',
    isMock: true,
  },
  {
    id: 'mock-gw-02',
    name: 'Industrial Edge Node 02',
    description: 'Modbus/TCP & telemetry gateway partition',
    status: 'Active',
    metricLabel: 'Flows indexed',
    metricValue: '11,820',
    owner: 'Industrial Silo',
    to: '/federated-learning',
    isMock: true,
  },
  {
    id: 'mock-gw-03',
    name: 'Campus Sensor Cluster 03',
    description: 'Non-IID Dirichlet α=0.5 traffic partition',
    status: 'Alert',
    metricLabel: 'Flagged flows',
    metricValue: '318',
    owner: 'Campus NetOps',
    to: '/detection',
    isMock: true,
  },
  {
    id: 'mock-gw-04',
    name: 'Lab Staging Gateway 04',
    description: 'Awaiting next FedAvg aggregation round',
    status: 'Paused',
    metricLabel: 'Flows indexed',
    metricValue: '6,450',
    owner: 'Research Lab',
    to: '/datasets',
    isMock: true,
  },
  {
    id: 'mock-gw-05',
    name: 'Gateway 05 — Perimeter',
    description: 'DDoS SYN/ACK & Mirai UDP flood monitor',
    status: 'Active',
    metricLabel: 'Flows indexed',
    metricValue: '9,240',
    owner: 'Perimeter Sec',
    to: '/detection',
    isMock: true,
  },
];

export const MOCK_DASHBOARD_KPIS = {
  datasetsCount: 3,
  totalFlows: 41574,
  federatedRounds: 20,
  edgeClients: 10,
  registeredModels: 2,
  classifiedFlows: 4900,
  maliciousFlows: 318,
  isMock: true,
};

export const MOCK_CONVERGENCE_HISTORY: FLRoundSummary[] = [
  { round: 1, globalAccuracy: 0.812, globalF1: 0.784, globalLoss: 0.642, activeClientsCount: 10, durationSeconds: 1.8, clientMetrics: [], aggregatedAt: '2026-10-26T08:00:00Z' },
  { round: 2, globalAccuracy: 0.854, globalF1: 0.829, globalLoss: 0.518, activeClientsCount: 10, durationSeconds: 1.7, clientMetrics: [], aggregatedAt: '2026-10-26T08:02:00Z' },
  { round: 3, globalAccuracy: 0.881, globalF1: 0.861, globalLoss: 0.431, activeClientsCount: 10, durationSeconds: 1.7, clientMetrics: [], aggregatedAt: '2026-10-26T08:04:00Z' },
  { round: 4, globalAccuracy: 0.903, globalF1: 0.887, globalLoss: 0.354, activeClientsCount: 10, durationSeconds: 1.6, clientMetrics: [], aggregatedAt: '2026-10-26T08:06:00Z' },
  { round: 5, globalAccuracy: 0.919, globalF1: 0.904, globalLoss: 0.298, activeClientsCount: 10, durationSeconds: 1.6, clientMetrics: [], aggregatedAt: '2026-10-26T08:08:00Z' },
  { round: 6, globalAccuracy: 0.934, globalF1: 0.921, globalLoss: 0.251, activeClientsCount: 10, durationSeconds: 1.6, clientMetrics: [], aggregatedAt: '2026-10-26T08:10:00Z' },
  { round: 7, globalAccuracy: 0.946, globalF1: 0.935, globalLoss: 0.214, activeClientsCount: 10, durationSeconds: 1.5, clientMetrics: [], aggregatedAt: '2026-10-26T08:12:00Z' },
  { round: 8, globalAccuracy: 0.957, globalF1: 0.948, globalLoss: 0.182, activeClientsCount: 10, durationSeconds: 1.5, clientMetrics: [], aggregatedAt: '2026-10-26T08:14:00Z' },
  { round: 9, globalAccuracy: 0.964, globalF1: 0.955, globalLoss: 0.159, activeClientsCount: 10, durationSeconds: 1.5, clientMetrics: [], aggregatedAt: '2026-10-26T08:16:00Z' },
  { round: 10, globalAccuracy: 0.971, globalF1: 0.963, globalLoss: 0.138, activeClientsCount: 10, durationSeconds: 1.5, clientMetrics: [], aggregatedAt: '2026-10-26T08:18:00Z' },
  { round: 11, globalAccuracy: 0.977, globalF1: 0.970, globalLoss: 0.121, activeClientsCount: 10, durationSeconds: 1.5, clientMetrics: [], aggregatedAt: '2026-10-26T08:20:00Z' },
  { round: 12, globalAccuracy: 0.982, globalF1: 0.976, globalLoss: 0.106, activeClientsCount: 10, durationSeconds: 1.4, clientMetrics: [], aggregatedAt: '2026-10-26T08:22:00Z' },
];

export const MOCK_LATEST_EVENTS: Array<{
  id: string;
  name: string;
  initials: string;
  type: string;
  status: 'Active' | 'Alert' | 'Paused';
  timestamp: string;
  to: string;
  isMock: boolean;
}> = [
  {
    id: 'mock-ev-1',
    name: 'FedAvg Round 12 aggregated',
    initials: 'FA',
    type: 'Federated',
    status: 'Active',
    timestamp: new Date(Date.now() - 18 * 60 * 1000).toISOString(),
    to: '/federated-learning',
    isMock: true,
  },
  {
    id: 'mock-ev-2',
    name: 'DDoS-SYN flood burst flagged',
    initials: 'DS',
    type: 'Detection',
    status: 'Alert',
    timestamp: new Date(Date.now() - 45 * 60 * 1000).toISOString(),
    to: '/detection',
    isMock: true,
  },
  {
    id: 'mock-ev-3',
    name: 'CIC IoT 2023 schema validated',
    initials: 'CI',
    type: 'Dataset',
    status: 'Active',
    timestamp: new Date(Date.now() - 3 * 3600 * 1000).toISOString(),
    to: '/datasets',
    isMock: true,
  },
  {
    id: 'mock-ev-4',
    name: 'FLMLP v1.0 bundle registered',
    initials: 'FM',
    type: 'Model',
    status: 'Active',
    timestamp: new Date(Date.now() - 6 * 3600 * 1000).toISOString(),
    to: '/models',
    isMock: true,
  },
  {
    id: 'mock-ev-5',
    name: 'Edge-IIoTset schema rejected',
    initials: 'EI',
    type: 'Adapter',
    status: 'Paused',
    timestamp: new Date(Date.now() - 26 * 3600 * 1000).toISOString(),
    to: '/datasets',
    isMock: true,
  },
  {
    id: 'mock-ev-6',
    name: 'Evaluation report exported',
    initials: 'EV',
    type: 'Evaluation',
    status: 'Active',
    timestamp: new Date(Date.now() - 72 * 3600 * 1000).toISOString(),
    to: '/evaluation',
    isMock: true,
  },
];

export function mapFLClientToZoneCard(client: FLClient): DashboardZoneCard {
  const status: DashboardZoneCard['status'] =
    client.status === 'offline'
      ? 'Paused'
      : typeof client.localAccuracy === 'number' && client.localAccuracy < 0.75
      ? 'Alert'
      : client.status === 'idle'
      ? 'Paused'
      : 'Active';

  return {
    id: client.id,
    name: client.name,
    description:
      client.deviceTypes.length > 0
        ? client.deviceTypes.join(', ')
        : client.simulatedEnvironment || 'Federated IoT client partition',
    status,
    metricLabel: 'Samples',
    metricValue: client.sampleCount.toLocaleString(),
    owner:
      client.clientType === 'industrial'
        ? 'Industrial Silo'
        : client.clientType === 'campus'
        ? 'Campus NetOps'
        : 'Smart Home Silo',
    to: '/federated-learning',
    isMock: false,
  };
}

export function mapLogEntryToEvent(log: LogEntry) {
  const status: 'Active' | 'Alert' | 'Paused' =
    log.severity === 'ERROR'
      ? 'Alert'
      : log.severity === 'WARN'
      ? 'Paused'
      : 'Active';

  const initials = log.category.slice(0, 2).toUpperCase();
  const routeMap: Record<string, string> = {
    DATASET: '/datasets',
    PREPROCESSING: '/preprocessing',
    TRAINING: '/models',
    FEDERATED: '/federated-learning',
    DETECTION: '/detection',
    SYSTEM: '/logs',
  };

  return {
    id: log.id,
    name: log.message,
    initials,
    type: log.category.charAt(0) + log.category.slice(1).toLowerCase(),
    status,
    timestamp: log.timestamp,
    to: routeMap[log.category] || '/logs',
    isMock: false,
  };
}
