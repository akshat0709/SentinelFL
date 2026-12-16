import React, { useState, useEffect, useCallback, useMemo, useRef } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import {
  Database,
  Cpu,
  Network,
  Activity,
  ShieldAlert,
  ChevronRight,
  ChevronLeft,
  Search,
  AlertCircle,
  RefreshCw,
  Server,
  TrendingUp,
  TrendingDown,
} from 'lucide-react';
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
} from 'recharts';
import { Card } from '@/components/ui/Card';
import { MetricCard } from '@/components/charts/MetricCard';
import { Badge } from '@/components/ui/Badge';
import { ActiveDatasetSelector } from '@/components/common/ActiveDatasetSelector';
import { storage } from '@/lib/storage';
import { isSupabaseConfigured } from '@/lib/supabase';
import { localSession } from '@/lib/localSession';
import { fetchWorkspaceDatasets } from '@/lib/datasetService';
import { apiClient } from '@/api/client';
import { Dataset } from '@/types/dataset';
import { ModelItem } from '@/types/model';
import { FLExperiment } from '@/types/federated';
import { LogEntry } from '@/types/logs';
import { useWorkspace } from '@/contexts/WorkspaceContext';
import { useBackendHealth } from '@/contexts/BackendHealthContext';
import { useActiveDataset } from '@/contexts/ActiveDatasetContext';
import {
  MOCK_DASHBOARD_ZONES,
  MOCK_DASHBOARD_KPIS,
  MOCK_CONVERGENCE_HISTORY,
  MOCK_LATEST_EVENTS,
  DashboardZoneCard,
  mapFLClientToZoneCard,
  mapLogEntryToEvent,
} from '@/mocks/dashboard.mock';

type ChartRange = 'all' | '10r' | '5r';
type EventsRange = 'mtd' | '7d' | 'all';

function formatRelativeDate(isoDate: string): string {
  const date = new Date(isoDate);
  if (Number.isNaN(date.getTime())) return 'Recent';
  const diffMs = Date.now() - date.getTime();
  const diffMins = Math.floor(diffMs / 60000);
  if (diffMins < 1) return 'Just now';
  if (diffMins < 60) return `${diffMins}m ago`;
  const diffHours = Math.floor(diffMins / 60);
  if (diffHours < 24) return `${diffHours}h ago`;
  const diffDays = Math.floor(diffHours / 24);
  if (diffDays === 1) return 'Yesterday';
  if (diffDays < 7) return `${diffDays}d ago`;
  return `Since ${date.toLocaleDateString('en-US', { month: 'short', day: 'numeric' })}`;
}

export const DashboardPage: React.FC = () => {
  const navigate = useNavigate();
  const { workspace, counts } = useWorkspace();
  const { activePredictions } = useActiveDataset();
  const { status: backendStatus } = useBackendHealth();

  // Real data states
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [models, setModels] = useState<ModelItem[]>([]);
  const [experiment, setExperiment] = useState<FLExperiment | null>(null);
  const [auditLogs, setAuditLogs] = useState<LogEntry[]>([]);

  // Per-section loading & inline error states
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [zonesError, setZonesError] = useState<string | null>(null);
  const [kpisError, setKpisError] = useState<string | null>(null);
  const [chartError, setChartError] = useState<string | null>(null);
  const [eventsError, setEventsError] = useState<string | null>(null);

  // Interactive UI controls
  const [chartRange, setChartRange] = useState<ChartRange>('all');
  const [eventsRange, setEventsRange] = useState<EventsRange>('mtd');
  const [eventsQuery, setEventsQuery] = useState<string>('');
  const [showEventSearch, setShowEventSearch] = useState<boolean>(false);

  // Horizontal scroll overflow state for status cards
  const scrollContainerRef = useRef<HTMLDivElement>(null);
  const [canScrollLeft, setCanScrollLeft] = useState(false);
  const [canScrollRight, setCanScrollRight] = useState(false);

  const loadDashboardData = useCallback(async (silent = false) => {
    if (!silent) {
      setIsLoading(true);
    }
    setZonesError(null);
    setKpisError(null);
    setChartError(null);
    setEventsError(null);

    try {
      // 1. Datasets: instant localStorage for demo/local sessions; Supabase only for remote sessions
      let ds: Dataset[] = [];
      try {
        if (
          workspace?.id &&
          !workspace.isFallback &&
          isSupabaseConfigured &&
          !localSession.get()
        ) {
          ds = await fetchWorkspaceDatasets(workspace.id);
        }
        if (ds.length === 0) {
          ds = storage.getDatasets(false);
        }
        setDatasets(ds);
      } catch (err) {
        setKpisError(err instanceof Error ? err.message : 'Unable to load workspace datasets.');
      }

      // If backend is known to be offline, skip backend API calls for instant render
      if (backendStatus === 'offline') {
        setModels(storage.getModels(false).filter(m => !m.isDemoSample));
        setExperiment(null);
        setAuditLogs([]);
        return;
      }

      // 2. Models, Active FL Experiment, Audit Logs in parallel (with 2.5s timeout in ApiClient)
      const [modelsRes, expRes, logsRes] = await Promise.allSettled([
        apiClient.getModels(),
        apiClient.getActiveExperiment(),
        apiClient.getAuditLogs({ limit: 8 }),
      ]);

      if (modelsRes.status === 'fulfilled') {
        setModels(modelsRes.value.data.filter(m => !m.isDemoSample));
      } else {
        setModels([]);
      }

      if (expRes.status === 'fulfilled') {
        setExperiment(expRes.value.data || null);
      } else {
        setExperiment(null);
        if (backendStatus === 'online') {
          setChartError('Could not retrieve federated learning convergence run.');
          setZonesError('Could not retrieve edge gateway partitions.');
        }
      }

      if (logsRes.status === 'fulfilled') {
        setAuditLogs(logsRes.value.logs.filter(l => !l.isSyntheticDemo));
      } else {
        setAuditLogs([]);
        if (backendStatus === 'online') {
          setEventsError('Could not fetch audit log entries from backend.');
        }
      }
    } finally {
      setIsLoading(false);
    }
  }, [workspace?.id, workspace?.isFallback, backendStatus]);

  useEffect(() => {
    loadDashboardData(false);
  }, [workspace?.id]);

  useEffect(() => {
    if (backendStatus === 'online') {
      loadDashboardData(true);
    }
  }, [backendStatus, loadDashboardData]);

  // Status cards (real FL clients when loaded, else clearly marked mock zones)
  const zoneCards = useMemo<DashboardZoneCard[]>(() => {
    if (experiment?.clients && experiment.clients.length > 0) {
      return experiment.clients.map(mapFLClientToZoneCard);
    }
    return MOCK_DASHBOARD_ZONES;
  }, [experiment]);

  const usingMockZones = !(experiment?.clients && experiment.clients.length > 0);

  // Horizontal scroll overflow detection
  const updateScrollButtons = useCallback(() => {
    const el = scrollContainerRef.current;
    if (!el) return;
    setCanScrollLeft(el.scrollLeft > 4);
    setCanScrollRight(el.scrollLeft + el.clientWidth < el.scrollWidth - 4);
  }, []);

  useEffect(() => {
    updateScrollButtons();
    const el = scrollContainerRef.current;
    if (!el) return;
    const ro = new ResizeObserver(updateScrollButtons);
    ro.observe(el);
    return () => ro.disconnect();
  }, [zoneCards, isLoading, updateScrollButtons]);

  const scrollZones = (direction: 'left' | 'right') => {
    const el = scrollContainerRef.current;
    if (!el) return;
    const delta = direction === 'right' ? 300 : -300;
    el.scrollBy({ left: delta, behavior: 'smooth' });
  };

  // KPI metrics (real workspace/backend metrics, falling back to clearly marked mock only when empty & offline)
  const realTotalFlows = useMemo(
    () => datasets.reduce((sum, d) => sum + (d.rowCount || 0), 0),
    [datasets]
  );
  const hasRealKpis =
    datasets.length > 0 ||
    counts.datasetCount > 0 ||
    models.length > 0 ||
    Boolean(experiment?.roundsHistory?.length) ||
    Boolean(activePredictions);

  const kpis = useMemo(() => {
    if (hasRealKpis || backendStatus === 'online') {
      const dsCount = datasets.length > 0 ? datasets.length : counts.datasetCount;
      const roundsCount = experiment?.roundsHistory?.length || counts.federatedRoundCount;
      const clientCount = experiment?.clients?.length || 0;
      const modelCount = models.length > 0 ? models.length : counts.modelCount;
      const classified = activePredictions?.total_flows || 0;
      const malicious = activePredictions?.malicious_count || 0;

      return {
        isMock: false,
        datasetsCount: dsCount,
        totalFlows: realTotalFlows,
        federatedRounds: roundsCount,
        edgeClients: clientCount,
        registeredModels: modelCount,
        classifiedFlows: classified,
        maliciousFlows: malicious,
      };
    }
    return MOCK_DASHBOARD_KPIS;
  }, [hasRealKpis, backendStatus, datasets.length, counts, experiment, models.length, activePredictions, realTotalFlows]);

  // Trend chart data (real FL round history or clearly marked mock series)
  const rawHistory = useMemo(() => {
    if (experiment?.roundsHistory && experiment.roundsHistory.length > 0) {
      return { rounds: experiment.roundsHistory, isMock: false };
    }
    if (backendStatus !== 'online') {
      return { rounds: MOCK_CONVERGENCE_HISTORY, isMock: true };
    }
    return { rounds: [], isMock: false };
  }, [experiment, backendStatus]);

  const chartData = useMemo(() => {
    const list = rawHistory.rounds;
    if (list.length === 0) return [];
    const sliced =
      chartRange === '5r' ? list.slice(-5) : chartRange === '10r' ? list.slice(-10) : list;
    return sliced.map(r => ({
      round: `R${r.round}`,
      accuracy: +(r.globalAccuracy * 100).toFixed(2),
      f1: +(r.globalF1 * 100).toFixed(2),
      period: r.aggregatedAt ? formatRelativeDate(r.aggregatedAt) : `Round ${r.round}`,
    }));
  }, [rawHistory.rounds, chartRange]);

  const chartSummary = useMemo(() => {
    if (chartData.length === 0) return null;
    const latest = chartData[chartData.length - 1];
    const first = chartData[0];
    const delta = +(latest.accuracy - first.accuracy).toFixed(1);
    return {
      latestValue: latest.accuracy,
      delta,
      isPositive: delta >= 0,
    };
  }, [chartData]);

  // Latest events table data (real audit logs or clearly marked mock events)
  const eventRows = useMemo(() => {
    const base =
      auditLogs.length > 0
        ? auditLogs.map(mapLogEntryToEvent)
        : backendStatus !== 'online'
        ? MOCK_LATEST_EVENTS
        : [];

    const now = Date.now();
    const filteredByTime = base.filter(ev => {
      if (eventsRange === 'all') return true;
      const t = new Date(ev.timestamp).getTime();
      if (Number.isNaN(t)) return true;
      if (eventsRange === '7d') return now - t <= 7 * 24 * 3600 * 1000;
      const startOfMonth = new Date();
      startOfMonth.setDate(1);
      startOfMonth.setHours(0, 0, 0, 0);
      return t >= startOfMonth.getTime();
    });

    const q = eventsQuery.trim().toLowerCase();
    const filtered = q
      ? filteredByTime.filter(
          ev => ev.name.toLowerCase().includes(q) || ev.type.toLowerCase().includes(q)
        )
      : filteredByTime;

    return filtered.slice(0, 7);
  }, [auditLogs, backendStatus, eventsRange, eventsQuery]);

  const statusPillStyle = (status: 'Active' | 'Paused' | 'Alert') => {
    if (status === 'Active') {
      return {
        badge: 'forest' as const,
        dot: 'bg-[#059669]',
        avatarBg: 'bg-[#ECFDF5] text-[#047857]',
      };
    }
    if (status === 'Alert') {
      return {
        badge: 'red' as const,
        dot: 'bg-[#DC2626]',
        avatarBg: 'bg-[#FEF2F2] text-[#B91C1C]',
      };
    }
    return {
      badge: 'amber' as const,
      dot: 'bg-[#D97706]',
      avatarBg: 'bg-[#FFFBEB] text-[#B45309]',
    };
  };

  return (
    <div className="space-y-5">
      {/* Compact Active Dataset Context Bar */}
      <ActiveDatasetSelector compact />

      {/* 3. Status Card Row — Horizontally scrollable with › arrow on overflow */}
      <section aria-labelledby="status-row-heading" className="relative">
        <div className="flex items-center justify-between mb-2.5">
          <div className="flex items-center gap-2">
            <h2 id="status-row-heading" className="text-[13px] font-semibold text-[#111827]">
              Monitored Edge Gateways
            </h2>
            {usingMockZones && !isLoading && (
              <span className="text-[11px] font-medium px-2 py-0.5 rounded-full bg-[#F3F4F6] text-[#525866] border border-[#EDEDED]">
                Mock preview
              </span>
            )}
          </div>
          <div className="flex items-center gap-1.5">
            {canScrollLeft && (
              <button
                type="button"
                onClick={() => scrollZones('left')}
                aria-label="Scroll gateways left"
                className="p-1.5 rounded-lg bg-white border border-[#EDEDED] text-[#525866] hover:text-[#111827] hover:border-[#D4D4D8] transition-colors"
              >
                <ChevronLeft className="w-3.5 h-3.5" />
              </button>
            )}
            {canScrollRight && (
              <button
                type="button"
                onClick={() => scrollZones('right')}
                aria-label="Scroll gateways right"
                className="p-1.5 rounded-lg bg-white border border-[#EDEDED] text-[#525866] hover:text-[#111827] hover:border-[#D4D4D8] transition-colors"
              >
                <ChevronRight className="w-3.5 h-3.5" />
              </button>
            )}
          </div>
        </div>

        {zonesError ? (
          <Card className="p-4 flex items-center justify-between gap-3 border-[#FECACA] bg-[#FEF2F2]/60">
            <div className="flex items-center gap-2 text-xs text-[#B91C1C]">
              <AlertCircle className="w-4 h-4 flex-shrink-0" />
              <span>{zonesError}</span>
            </div>
            <button
              type="button"
              onClick={() => loadDashboardData(false)}
              className="inline-flex items-center gap-1 text-xs font-medium text-[#111827] hover:underline"
            >
              <RefreshCw className="w-3 h-3" />
              Retry
            </button>
          </Card>
        ) : isLoading ? (
          <div className="flex gap-4 overflow-hidden">
            {[1, 2, 3, 4].map(n => (
              <Card key={n} className="min-w-[268px] flex-1 p-4 animate-pulse">
                <div className="flex items-center gap-2.5">
                  <div className="w-8 h-8 rounded-[10px] bg-[#EDEDED]" />
                  <div className="flex-1 space-y-1.5">
                    <div className="h-3.5 w-32 bg-[#EDEDED] rounded" />
                    <div className="h-2.5 w-44 bg-[#F2F2F3] rounded" />
                  </div>
                </div>
                <div className="mt-3 p-3 rounded-[10px] bg-[#F7F7F8] space-y-2">
                  <div className="h-3 w-full bg-[#EDEDED] rounded" />
                  <div className="h-3 w-4/5 bg-[#EDEDED] rounded" />
                  <div className="h-3 w-3/4 bg-[#EDEDED] rounded" />
                </div>
              </Card>
            ))}
          </div>
        ) : zoneCards.length === 0 ? (
          <Card className="p-6 text-center text-xs text-[#525866]">
            No edge gateways are currently registered in this workspace.
          </Card>
        ) : (
          <div className="relative">
            <div
              ref={scrollContainerRef}
              onScroll={updateScrollButtons}
              className="flex gap-4 overflow-x-auto pb-1 scroll-smooth [scrollbar-width:none] [&::-webkit-scrollbar]:hidden"
            >
              {zoneCards.map(zone => {
                const style = statusPillStyle(zone.status);
                return (
                  <Link
                    key={zone.id}
                    to={zone.to}
                    className="min-w-[268px] sm:min-w-[280px] flex-1 max-w-[340px] flex-shrink-0 group focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#111827] rounded-[14px]"
                  >
                    <Card className="p-4 h-full hover:border-[#D4D4D8] transition-colors duration-150">
                      <div className="flex items-start gap-2.5">
                        <div className="w-8 h-8 rounded-[10px] bg-[#F7F7F8] border border-[#EDEDED] flex items-center justify-center text-[#111827] flex-shrink-0">
                          <Server className="w-4 h-4" />
                        </div>
                        <div className="min-w-0">
                          <h3 className="text-[13px] font-semibold text-[#111827] truncate group-hover:text-[#047857] transition-colors">
                            {zone.name}
                          </h3>
                          <p className="text-[12px] text-[#525866] truncate mt-0.5">
                            {zone.description}
                          </p>
                        </div>
                      </div>

                      <div className="mt-3 rounded-[10px] bg-[#F7F7F8] border border-[#EDEDED] p-3 space-y-2 text-[12px]">
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-[#525866]">Status</span>
                          <Badge variant={style.badge} size="sm" dot>
                            {zone.status}
                          </Badge>
                        </div>
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-[#525866]">{zone.metricLabel}</span>
                          <span className="font-semibold text-[#111827] tabular-nums">
                            {zone.metricValue}
                          </span>
                        </div>
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-[#525866]">Owner</span>
                          <span className="font-medium text-[#111827] truncate max-w-[140px]">
                            {zone.owner}
                          </span>
                        </div>
                      </div>
                    </Card>
                  </Link>
                );
              })}
            </div>

            {canScrollRight && (
              <button
                type="button"
                onClick={() => scrollZones('right')}
                aria-label="Scroll right for more edge gateways"
                className="hidden sm:flex absolute right-2 top-1/2 -translate-y-1/2 w-8 h-8 rounded-full bg-white border border-[#EDEDED] shadow-dropdown items-center justify-center text-[#111827] hover:bg-[#F7F7F8] transition-colors"
              >
                <ChevronRight className="w-4 h-4" />
              </button>
            )}
          </div>
        )}
      </section>

      {/* 4. KPI Row — 4 equal tiles */}
      <section aria-labelledby="kpi-row-heading">
        <h2 id="kpi-row-heading" className="sr-only">
          Key telemetry metrics
        </h2>
        {kpisError ? (
          <Card className="p-4 flex items-center justify-between gap-3 border-[#FECACA] bg-[#FEF2F2]/60">
            <div className="flex items-center gap-2 text-xs text-[#B91C1C]">
              <AlertCircle className="w-4 h-4 flex-shrink-0" />
              <span>{kpisError}</span>
            </div>
            <button
              type="button"
              onClick={() => loadDashboardData(false)}
              className="text-xs font-medium text-[#111827] hover:underline"
            >
              Retry
            </button>
          </Card>
        ) : isLoading ? (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            {[1, 2, 3, 4].map(n => (
              <Card key={n} className="p-4 sm:p-5 animate-pulse">
                <div className="flex items-center justify-between">
                  <div className="h-3 w-24 bg-[#EDEDED] rounded" />
                  <div className="w-7 h-7 rounded-lg bg-[#F2F2F3]" />
                </div>
                <div className="h-8 w-20 bg-[#EDEDED] rounded mt-3" />
                <div className="h-3 w-36 bg-[#F2F2F3] rounded mt-3" />
              </Card>
            ))}
          </div>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <MetricCard
              label="Workspace Datasets"
              value={kpis.datasetsCount.toLocaleString()}
              icon={<Database className="w-4 h-4" />}
              hint={
                kpis.totalFlows > 0
                  ? `${kpis.totalFlows.toLocaleString()} flows indexed`
                  : 'No CSV captures uploaded yet'
              }
              badge={kpis.isMock ? { text: 'Mock', variant: 'neutral' } : undefined}
            />
            <MetricCard
              label="Federated Rounds"
              value={kpis.federatedRounds.toLocaleString()}
              icon={<Network className="w-4 h-4" />}
              hint={
                kpis.edgeClients > 0
                  ? `Across ${kpis.edgeClients.toLocaleString()} edge gateways`
                  : 'Sample-weighted FedAvg runs'
              }
              badge={kpis.isMock ? { text: 'Mock', variant: 'neutral' } : undefined}
            />
            <MetricCard
              label="Registered Models"
              value={kpis.registeredModels.toLocaleString()}
              icon={<Cpu className="w-4 h-4" />}
              hint="PyTorch FLMLP 39-feature bundles"
              badge={kpis.isMock ? { text: 'Mock', variant: 'neutral' } : undefined}
            />
            <MetricCard
              label="Flows Classified"
              value={kpis.classifiedFlows.toLocaleString()}
              icon={<ShieldAlert className="w-4 h-4" />}
              hint={
                kpis.maliciousFlows > 0
                  ? `${kpis.maliciousFlows.toLocaleString()} malicious flows flagged`
                  : 'Run batch detection to classify'
              }
              badge={kpis.isMock ? { text: 'Mock', variant: 'neutral' } : undefined}
            />
          </div>
        )}
      </section>

      {/* 5. Bottom Row — 60 / 40 Split (Trend Chart + Latest Events Table) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* Left (~60%): Trend Chart Card */}
        <Card className="lg:col-span-7 flex flex-col">
          <div className="px-5 pt-5 pb-3 flex flex-col sm:flex-row sm:items-start justify-between gap-3">
            <div>
              <div className="flex items-center gap-2">
                <h2 className="text-[14px] font-semibold text-[#111827]">
                  Validation accuracy over rounds
                </h2>
                <span className="inline-flex items-center gap-1.5 text-[11px] font-medium text-[#111827] px-2 py-0.5 rounded-full bg-[#F7F7F8] border border-[#EDEDED]">
                  <span
                    className={`w-1.5 h-1.5 rounded-full ${
                      rawHistory.isMock ? 'bg-[#D97706]' : 'bg-[#DC2626]'
                    }`}
                    aria-hidden="true"
                  />
                  {rawHistory.isMock ? 'Mock' : 'Live'}
                </span>
              </div>

              {isLoading ? (
                <div className="h-8 w-36 bg-[#EDEDED] rounded mt-2 animate-pulse" />
              ) : chartSummary ? (
                <div className="mt-2 flex items-center gap-2.5">
                  <span className="text-[28px] leading-none font-semibold text-[#111827] tracking-tight tabular-nums">
                    {chartSummary.latestValue.toFixed(2)}%
                  </span>
                  <span
                    className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-medium tabular-nums ${
                      chartSummary.isPositive
                        ? 'bg-[#ECFDF5] text-[#047857]'
                        : 'bg-[#FEF2F2] text-[#B91C1C]'
                    }`}
                  >
                    {chartSummary.isPositive ? (
                      <TrendingUp className="w-3 h-3" />
                    ) : (
                      <TrendingDown className="w-3 h-3" />
                    )}
                    {chartSummary.isPositive ? '↑' : '↓'} {Math.abs(chartSummary.delta).toFixed(1)}%
                  </span>
                </div>
              ) : null}
            </div>

            {/* Range Dropdown */}
            <div className="flex items-center gap-2">
              <label htmlFor="chart-range-select" className="sr-only">
                Select round range
              </label>
              <select
                id="chart-range-select"
                value={chartRange}
                onChange={e => setChartRange(e.target.value as ChartRange)}
                className="text-[12px] font-medium text-[#111827] bg-white border border-[#EDEDED] rounded-lg px-2.5 py-1.5 hover:border-[#D4D4D8] focus:outline-none focus:ring-2 focus:ring-[#111827]"
              >
                <option value="all">All rounds</option>
                <option value="10r">Last 10 rounds</option>
                <option value="5r">Last 5 rounds</option>
              </select>
            </div>
          </div>

          <div className="px-5 pb-5 flex-1">
            {chartError ? (
              <div className="h-64 rounded-[10px] border border-[#FECACA] bg-[#FEF2F2]/60 flex flex-col items-center justify-center text-center px-4 gap-2">
                <AlertCircle className="w-5 h-5 text-[#B91C1C]" />
                <p className="text-xs text-[#B91C1C]">{chartError}</p>
                <button
                  type="button"
                  onClick={() => loadDashboardData(false)}
                  className="text-xs font-medium text-[#111827] underline"
                >
                  Retry
                </button>
              </div>
            ) : isLoading ? (
              <div className="h-64 rounded-[10px] bg-[#F7F7F8] animate-pulse" />
            ) : chartData.length === 0 ? (
              <div className="h-64 rounded-[10px] border border-dashed border-[#EDEDED] bg-[#F7F7F8] flex flex-col items-center justify-center text-center px-4 gap-1.5">
                <Activity className="w-5 h-5 text-[#525866]" />
                <p className="text-xs text-[#525866]">
                  No federated round history is available yet for this workspace.
                </p>
              </div>
            ) : (
              <div className="w-full h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={chartData} margin={{ top: 10, right: 12, left: -16, bottom: 0 }}>
                    <defs>
                      <linearGradient id="flTrendGradient" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%" stopColor="#059669" stopOpacity={0.14} />
                        <stop offset="95%" stopColor="#059669" stopOpacity={0.0} />
                      </linearGradient>
                    </defs>
                    <CartesianGrid strokeDasharray="3 3" stroke="#EDEDED" vertical={false} />
                    <XAxis
                      dataKey="round"
                      stroke="#525866"
                      fontSize={11}
                      tickLine={false}
                      axisLine={false}
                    />
                    <YAxis
                      domain={[60, 100]}
                      stroke="#525866"
                      fontSize={11}
                      tickLine={false}
                      axisLine={false}
                      unit="%"
                    />
                    <Tooltip
                      formatter={(val: any) => [`${Number(val).toFixed(2)}%`, 'Validation Accuracy']}
                      labelFormatter={(label, payload) => {
                        const period = payload?.[0]?.payload?.period;
                        return period ? `${label} • ${period}` : String(label);
                      }}
                      contentStyle={{
                        backgroundColor: '#FFFFFF',
                        borderColor: '#EDEDED',
                        borderRadius: '10px',
                        fontSize: '12px',
                        color: '#111827',
                        boxShadow: '0 4px 12px -2px rgba(17, 24, 39, 0.08)',
                      }}
                    />
                    <Area
                      type="monotone"
                      dataKey="accuracy"
                      stroke="#059669"
                      strokeWidth={1.75}
                      fillOpacity={1}
                      fill="url(#flTrendGradient)"
                      dot={(props: any) => {
                        const { cx, cy, index } = props;
                        if (index !== chartData.length - 1 || cx == null || cy == null) {
                          return <g key={`dot-${index}`} />;
                        }
                        return (
                          <g key={`dot-${index}`}>
                            <circle cx={cx} cy={cy} r={6} fill="#059669" fillOpacity={0.2} />
                            <circle cx={cx} cy={cy} r={3.5} fill="#059669" stroke="#FFFFFF" strokeWidth={1.5} />
                          </g>
                        );
                      }}
                      activeDot={{ r: 4.5, fill: '#059669', stroke: '#FFFFFF', strokeWidth: 1.5 }}
                    />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>
        </Card>

        {/* Right (~40%): Latest Events Semantic Table */}
        <Card className="lg:col-span-5 flex flex-col">
          <div className="px-5 py-4 border-b border-[#EDEDED] flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <h2 className="text-[14px] font-semibold text-[#111827]">Latest events</h2>
              {eventRows.some(r => r.isMock) && !isLoading && (
                <span className="text-[10px] font-medium px-2 py-0.5 rounded-full bg-[#F7F7F8] text-[#525866] border border-[#EDEDED]">
                  Mock
                </span>
              )}
            </div>

            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => setShowEventSearch(prev => !prev)}
                aria-label="Search latest events"
                className={`p-1.5 rounded-lg border transition-colors ${
                  showEventSearch
                    ? 'bg-[#F7F7F8] border-[#D4D4D8] text-[#111827]'
                    : 'bg-white border-[#EDEDED] text-[#525866] hover:text-[#111827]'
                }`}
              >
                <Search className="w-3.5 h-3.5" />
              </button>

              <label htmlFor="events-range-select" className="sr-only">
                Filter events by period
              </label>
              <select
                id="events-range-select"
                value={eventsRange}
                onChange={e => setEventsRange(e.target.value as EventsRange)}
                className="text-[12px] font-medium text-[#111827] bg-white border border-[#EDEDED] rounded-lg px-2 py-1 hover:border-[#D4D4D8] focus:outline-none focus:ring-2 focus:ring-[#111827]"
              >
                <option value="mtd">Month to date</option>
                <option value="7d">Last 7 days</option>
                <option value="all">All time</option>
              </select>
            </div>
          </div>

          {showEventSearch && (
            <div className="px-5 py-2.5 border-b border-[#EDEDED] bg-[#F7F7F8]">
              <input
                type="text"
                value={eventsQuery}
                onChange={e => setEventsQuery(e.target.value)}
                placeholder="Filter by event or category..."
                aria-label="Filter events"
                className="w-full text-[12px] px-2.5 py-1.5 rounded-lg border border-[#EDEDED] bg-white text-[#111827] placeholder:text-[#9CA3AF] focus:outline-none focus:ring-2 focus:ring-[#111827]"
              />
            </div>
          )}

          <div className="flex-1 overflow-x-auto">
            {eventsError ? (
              <div className="p-6 text-center space-y-2">
                <p className="text-xs text-[#B91C1C]">{eventsError}</p>
                <button
                  type="button"
                  onClick={() => loadDashboardData(false)}
                  className="text-xs font-medium text-[#111827] underline"
                >
                  Retry
                </button>
              </div>
            ) : isLoading ? (
              <div className="p-4 space-y-3 animate-pulse">
                {[1, 2, 3, 4, 5].map(n => (
                  <div key={n} className="flex items-center justify-between gap-3">
                    <div className="flex items-center gap-2.5">
                      <div className="w-7 h-7 rounded-full bg-[#EDEDED]" />
                      <div className="space-y-1">
                        <div className="h-3 w-36 bg-[#EDEDED] rounded" />
                        <div className="h-2.5 w-20 bg-[#F2F2F3] rounded" />
                      </div>
                    </div>
                    <div className="h-3 w-12 bg-[#F2F2F3] rounded" />
                  </div>
                ))}
              </div>
            ) : eventRows.length === 0 ? (
              <div className="h-60 flex items-center justify-center px-6 text-center text-xs text-[#525866]">
                No audit or detection events match the selected period.
              </div>
            ) : (
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-[#EDEDED] text-[11px] font-medium text-[#525866]">
                    <th scope="col" className="py-2.5 pl-5 pr-2 font-medium">
                      Name
                    </th>
                    <th scope="col" className="py-2.5 px-2 font-medium">
                      Category
                    </th>
                    <th scope="col" className="py-2.5 pl-2 pr-4 text-right font-medium">
                      <span className="sr-only">Open</span>
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#F2F2F3] text-[12px]">
                  {eventRows.map(ev => {
                    const style = statusPillStyle(ev.status);
                    return (
                      <tr
                        key={ev.id}
                        onClick={() => navigate(ev.to)}
                        tabIndex={0}
                        onKeyDown={e => {
                          if (e.key === 'Enter' || e.key === ' ') {
                            e.preventDefault();
                            navigate(ev.to);
                          }
                        }}
                        className="hover:bg-[#F7F7F8] cursor-pointer transition-colors focus-visible:outline-none focus-visible:bg-[#F7F7F8]"
                      >
                        <td className="py-2.5 pl-5 pr-2">
                          <div className="flex items-center gap-2.5 min-w-0">
                            <div
                              className={`w-7 h-7 rounded-full flex items-center justify-center text-[11px] font-semibold flex-shrink-0 ${style.avatarBg}`}
                            >
                              {ev.initials}
                            </div>
                            <div className="min-w-0">
                              <div className="flex items-center gap-1.5">
                                <span className="font-medium text-[#111827] truncate max-w-[165px] sm:max-w-[200px]">
                                  {ev.name}
                                </span>
                                <span
                                  className={`w-1.5 h-1.5 rounded-full flex-shrink-0 ${style.dot}`}
                                  aria-hidden="true"
                                />
                              </div>
                              <span className="text-[11px] text-[#525866] block">
                                {formatRelativeDate(ev.timestamp)}
                              </span>
                            </div>
                          </div>
                        </td>
                        <td className="py-2.5 px-2 whitespace-nowrap">
                          <span className="text-[#111827] font-medium block">{ev.type}</span>
                          <span className="text-[11px] text-[#525866]">{ev.status}</span>
                        </td>
                        <td className="py-2.5 pl-2 pr-4 text-right">
                          <ChevronRight className="w-4 h-4 text-[#525866] inline-block" aria-hidden="true" />
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            )}
          </div>
        </Card>
      </div>
    </div>
  );
};
