import React, { useState, useEffect, useMemo } from 'react';
import { NavLink, Link, useNavigate } from 'react-router-dom';
import {
  LayoutDashboard,
  Database,
  Sliders,
  Cpu,
  Network,
  ShieldAlert,
  BarChart3,
  Terminal,
  Settings,
  Shield,
  X,
  Search,
  LogOut,
  HelpCircle,
  PanelLeftClose,
  PanelLeftOpen,
} from 'lucide-react';
import { useAuth } from '@/contexts/AuthContext';
import { useWorkspace } from '@/contexts/WorkspaceContext';

interface SidebarProps {
  isOpen: boolean;
  onClose: () => void;
  isDemoMode: boolean;
}

interface NavItem {
  to: string;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
  keywords?: string;
}

export const Sidebar: React.FC<SidebarProps> = ({ isOpen, onClose }) => {
  const navigate = useNavigate();
  const { profile, isAuthenticated, signOut } = useAuth();
  const { workspace } = useWorkspace();

  const [collapsed, setCollapsed] = useState(false);
  const [commandOpen, setCommandOpen] = useState(false);
  const [commandQuery, setCommandQuery] = useState('');
  const [helpOpen, setHelpOpen] = useState(false);

  const navItems: NavItem[] = [
    { to: '/dashboard', label: 'Dashboard', icon: LayoutDashboard, keywords: 'overview home summary' },
    { to: '/datasets', label: 'Datasets', icon: Database, keywords: 'csv upload cic iot 2023' },
    { to: '/preprocessing', label: 'Preprocessing', icon: Sliders, keywords: 'scaling split clean' },
    { to: '/models', label: 'Model Registry', icon: Cpu, keywords: 'flmlp pytorch checkpoints' },
    { to: '/federated-learning', label: 'Federated Learning', icon: Network, keywords: 'fedavg clients rounds' },
    { to: '/detection', label: 'Flow Detection', icon: ShieldAlert, keywords: 'predict inference botnet ddos' },
    { to: '/evaluation', label: 'Evaluation', icon: BarChart3, keywords: 'confusion matrix f1 metrics' },
    { to: '/logs', label: 'Audit Logs', icon: Terminal, keywords: 'events telemetry errors' },
  ];

  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setCommandOpen(prev => !prev);
      } else if (e.key === 'Escape') {
        setCommandOpen(false);
        setHelpOpen(false);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, []);

  const filteredCommands = useMemo(() => {
    const all = [
      ...navItems,
      { to: '/settings', label: 'Settings', icon: Settings, keywords: 'api supabase config' },
    ];
    const q = commandQuery.trim().toLowerCase();
    if (!q) return all;
    return all.filter(
      item =>
        item.label.toLowerCase().includes(q) ||
        item.to.toLowerCase().includes(q) ||
        (item.keywords && item.keywords.includes(q))
    );
  }, [commandQuery]);

  const handleSelectCommand = (to: string) => {
    setCommandOpen(false);
    setCommandQuery('');
    onClose();
    navigate(to);
  };

  const orgLabel = workspace?.name || profile?.organization || 'IoT Threat Lab';

  return (
    <>
      {/* Mobile drawer backdrop (< 1024px) */}
      {isOpen && (
        <div
          className="fixed inset-0 bg-[#111827]/25 z-40 lg:hidden backdrop-blur-[1px]"
          onClick={onClose}
          aria-hidden="true"
        />
      )}

      {/* Left Sidebar (~240px expanded, collapsible to icon rail on desktop) */}
      <aside
        aria-label="Primary navigation"
        className={`fixed inset-y-0 left-0 z-50 bg-[#F7F7F8] text-[#111827] flex flex-col border-r border-[#EDEDED] transition-all duration-200 ease-in-out lg:static lg:translate-x-0 ${
          isOpen ? 'translate-x-0' : '-translate-x-full'
        } ${collapsed ? 'lg:w-[68px] w-60' : 'w-60'}`}
      >
        {/* Top: SentinelFL logo + org name + collapse button */}
        <div className={`px-3.5 pt-4 pb-3 flex items-center ${collapsed ? 'lg:justify-center justify-between' : 'justify-between'} gap-2`}>
          <Link
            to="/dashboard"
            onClick={onClose}
            className="flex items-center gap-2.5 min-w-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#111827] rounded-lg"
            title="SentinelFL Dashboard"
          >
            <div className="w-8 h-8 rounded-[10px] bg-[#111827] flex items-center justify-center text-white flex-shrink-0">
              <Shield className="w-4 h-4" />
            </div>
            <div className={`min-w-0 leading-tight ${collapsed ? 'lg:hidden' : ''}`}>
              <span className="font-display font-semibold text-[13px] tracking-tight text-[#111827] block truncate">
                SentinelFL
              </span>
              <span className="text-[11px] text-[#525866] block truncate">
                {orgLabel}
              </span>
            </div>
          </Link>

          {/* Desktop collapse button */}
          <button
            type="button"
            onClick={() => setCollapsed(prev => !prev)}
            className="hidden lg:inline-flex items-center justify-center w-7 h-7 rounded-lg text-[#525866] hover:text-[#111827] hover:bg-white border border-transparent hover:border-[#EDEDED] transition-colors flex-shrink-0"
            aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          >
            {collapsed ? <PanelLeftOpen className="w-4 h-4" /> : <PanelLeftClose className="w-4 h-4" />}
          </button>

          {/* Mobile close button */}
          <button
            type="button"
            onClick={onClose}
            className="lg:hidden text-[#525866] hover:text-[#111827] p-1.5 rounded-lg hover:bg-white transition-colors"
            aria-label="Close navigation"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Search field with ⌘K hint */}
        <div className="px-3 pb-3">
          <button
            type="button"
            onClick={() => setCommandOpen(true)}
            aria-label="Quick search navigation"
            title="Quick jump (⌘K)"
            className={`w-full flex items-center ${
              collapsed ? 'lg:justify-center px-2' : 'justify-between px-2.5'
            } py-1.5 rounded-[10px] border border-[#EDEDED] bg-white hover:border-[#D4D4D8] transition-colors text-[12px] text-[#525866]`}
          >
            <span className="flex items-center gap-2 min-w-0">
              <Search className="w-3.5 h-3.5 text-[#525866] flex-shrink-0" />
              <span className={collapsed ? 'lg:hidden truncate' : 'truncate'}>Search...</span>
            </span>
            <kbd
              className={`px-1.5 py-0.5 text-[10px] font-mono font-medium text-[#525866] bg-[#F7F7F8] border border-[#EDEDED] rounded ${
                collapsed ? 'lg:hidden' : ''
              }`}
            >
              ⌘K
            </kbd>
          </button>
        </div>

        {/* Primary Navigation */}
        <nav className="flex-1 px-2.5 space-y-0.5 overflow-y-auto">
          {navItems.map(item => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.to}
                to={item.to}
                onClick={onClose}
                title={collapsed ? item.label : undefined}
                className={({ isActive }) =>
                  `flex items-center ${
                    collapsed ? 'lg:justify-center px-2.5' : 'px-2.5'
                  } gap-2.5 py-2 rounded-[10px] text-[13px] transition-all duration-150 ${
                    isActive
                      ? 'bg-white text-[#111827] font-medium border border-[#EDEDED] shadow-subtle'
                      : 'text-[#525866] hover:text-[#111827] hover:bg-white/60 border border-transparent'
                  }`
                }
              >
                {({ isActive }) => (
                  <>
                    <Icon
                      className={`w-4 h-4 flex-shrink-0 ${
                        isActive ? 'text-[#111827]' : 'text-[#525866]'
                      }`}
                    />
                    <span className={collapsed ? 'lg:hidden truncate' : 'truncate'}>
                      {item.label}
                    </span>
                  </>
                )}
              </NavLink>
            );
          })}
        </nav>

        {/* Bottom: Settings, Help, User Avatar + Name + Role */}
        <div className="px-2.5 py-3 border-t border-[#EDEDED] space-y-1">
          <NavLink
            to="/settings"
            onClick={onClose}
            title={collapsed ? 'Settings' : undefined}
            className={({ isActive }) =>
              `flex items-center ${
                collapsed ? 'lg:justify-center px-2.5' : 'px-2.5'
              } gap-2.5 py-2 rounded-[10px] text-[13px] transition-all duration-150 ${
                isActive
                  ? 'bg-white text-[#111827] font-medium border border-[#EDEDED] shadow-subtle'
                  : 'text-[#525866] hover:text-[#111827] hover:bg-white/60 border border-transparent'
              }`
            }
          >
            <Settings className="w-4 h-4 flex-shrink-0" />
            <span className={collapsed ? 'lg:hidden' : ''}>Settings</span>
          </NavLink>

          <button
            type="button"
            onClick={() => setHelpOpen(true)}
            title={collapsed ? 'Help' : undefined}
            className={`w-full flex items-center ${
              collapsed ? 'lg:justify-center px-2.5' : 'px-2.5'
            } gap-2.5 py-2 rounded-[10px] text-[13px] text-[#525866] hover:text-[#111827] hover:bg-white/60 border border-transparent transition-all duration-150`}
          >
            <HelpCircle className="w-4 h-4 flex-shrink-0" />
            <span className={collapsed ? 'lg:hidden' : ''}>Help</span>
          </button>

          {/* User Avatar + Name + Role */}
          <div
            className={`mt-2 pt-2.5 border-t border-[#EDEDED] flex items-center ${
              collapsed ? 'lg:justify-center px-1' : 'justify-between px-1.5'
            } gap-2.5`}
          >
            <div className="flex items-center gap-2.5 min-w-0">
              <div className="w-8 h-8 rounded-full bg-[#111827] text-white flex items-center justify-center text-xs font-semibold flex-shrink-0">
                {profile?.name ? profile.name.charAt(0).toUpperCase() : 'R'}
              </div>
              <div className={`min-w-0 leading-tight ${collapsed ? 'lg:hidden' : ''}`}>
                <p className="text-[12px] font-semibold text-[#111827] truncate">
                  {profile?.name || 'Researcher'}
                </p>
                <p className="text-[11px] text-[#525866] truncate mt-0.5">
                  {profile?.role || 'Security Researcher'}
                </p>
              </div>
            </div>

            {isAuthenticated ? (
              <button
                type="button"
                onClick={async () => {
                  await signOut();
                  navigate('/login', { replace: true });
                }}
                title="Sign out"
                aria-label="Sign out"
                className={`text-[#525866] hover:text-[#DC2626] p-1.5 rounded-lg hover:bg-[#FEF2F2] transition-colors flex-shrink-0 ${
                  collapsed ? 'lg:hidden' : ''
                }`}
              >
                <LogOut className="w-3.5 h-3.5" />
              </button>
            ) : (
              <Link
                to="/login"
                className={`text-[11px] font-medium text-[#111827] hover:underline ${
                  collapsed ? 'lg:hidden' : ''
                }`}
              >
                Sign In
              </Link>
            )}
          </div>
        </div>
      </aside>

      {/* ⌘K Command Palette */}
      {commandOpen && (
        <div
          className="fixed inset-0 z-50 bg-[#111827]/25 backdrop-blur-[1px] flex items-start justify-center pt-20 px-4"
          onClick={() => setCommandOpen(false)}
          role="dialog"
          aria-modal="true"
          aria-label="Quick navigation"
        >
          <div
            className="w-full max-w-md bg-white rounded-[14px] border border-[#EDEDED] shadow-dropdown overflow-hidden"
            onClick={e => e.stopPropagation()}
          >
            <div className="flex items-center gap-2.5 px-4 py-3 border-b border-[#EDEDED]">
              <Search className="w-4 h-4 text-[#525866]" />
              <input
                type="text"
                autoFocus
                value={commandQuery}
                onChange={e => setCommandQuery(e.target.value)}
                placeholder="Jump to a SentinelFL page..."
                className="flex-1 text-[13px] text-[#111827] placeholder:text-[#9CA3AF] focus:outline-none bg-transparent"
              />
              <button
                type="button"
                onClick={() => setCommandOpen(false)}
                className="text-[10px] font-mono text-[#525866] px-1.5 py-0.5 rounded bg-[#F7F7F8] border border-[#EDEDED]"
              >
                ESC
              </button>
            </div>
            <div className="max-h-72 overflow-y-auto p-1.5 space-y-0.5">
              {filteredCommands.length > 0 ? (
                filteredCommands.map(cmd => {
                  const Icon = cmd.icon;
                  return (
                    <button
                      key={cmd.to}
                      type="button"
                      onClick={() => handleSelectCommand(cmd.to)}
                      className="w-full flex items-center gap-2.5 px-3 py-2 rounded-[10px] text-left text-[13px] text-[#374151] hover:bg-[#F7F7F8] hover:text-[#111827] transition-colors"
                    >
                      <Icon className="w-4 h-4 text-[#525866]" />
                      <span className="font-medium">{cmd.label}</span>
                    </button>
                  );
                })
              ) : (
                <div className="py-6 text-center text-xs text-[#525866]">
                  No matching pages found.
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* Help Modal */}
      {helpOpen && (
        <div
          className="fixed inset-0 z-50 bg-[#111827]/25 backdrop-blur-[1px] flex items-center justify-center p-4"
          onClick={() => setHelpOpen(false)}
          role="dialog"
          aria-modal="true"
          aria-label="SentinelFL Help"
        >
          <div
            className="w-full max-w-md bg-white rounded-[14px] border border-[#EDEDED] shadow-dropdown p-5 space-y-3"
            onClick={e => e.stopPropagation()}
          >
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-[#111827]">SentinelFL Quick Reference</h3>
              <button
                type="button"
                onClick={() => setHelpOpen(false)}
                className="p-1 rounded-lg text-[#525866] hover:text-[#111827] hover:bg-[#F7F7F8]"
                aria-label="Close help"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <p className="text-xs text-[#525866] leading-relaxed">
              SentinelFL classifies 7 IoT botnet and DDoS flow classes across 39 canonical CIC IoT 2023 features using sample-weighted FedAvg and PyTorch FLMLP checkpoints.
            </p>
            <div className="rounded-[10px] bg-[#F7F7F8] border border-[#EDEDED] p-3 space-y-1.5 text-xs text-[#374151]">
              <div className="flex items-center justify-between">
                <span>Quick Navigation</span>
                <kbd className="px-1.5 py-0.5 rounded bg-white border border-[#EDEDED] font-mono text-[10px]">⌘K</kbd>
              </div>
              <div className="flex items-center justify-between">
                <span>Supported Inference Adapter</span>
                <span className="font-medium text-[#111827]">CIC IoT 2023 (39 cols)</span>
              </div>
              <div className="flex items-center justify-between">
                <span>Backend API Endpoint</span>
                <span className="font-mono text-[11px] text-[#111827]">localhost:8000</span>
              </div>
            </div>
            <div className="flex items-center justify-end gap-2 pt-1">
              <Link
                to="/"
                onClick={() => setHelpOpen(false)}
                className="text-xs font-medium text-[#525866] hover:text-[#111827] px-2.5 py-1.5"
              >
                Platform Overview
              </Link>
              <button
                type="button"
                onClick={() => setHelpOpen(false)}
                className="px-3 py-1.5 rounded-lg bg-[#111827] text-white text-xs font-medium hover:bg-[#1F2937]"
              >
                Done
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  );
};
