import React from 'react';
import { Link } from 'react-router-dom';
import { Menu, RefreshCw, Plus } from 'lucide-react';
import { Button } from '@/components/ui/Button';
import { useBackendHealth } from '@/contexts/BackendHealthContext';

interface TopNavProps {
  onMenuClick: () => void;
  title: string;
  description?: string;
}

export const TopNav: React.FC<TopNavProps> = ({
  onMenuClick,
  title,
  description,
}) => {
  const { status: healthStatus, isChecking: isCheckingHealth, checkHealth } = useBackendHealth();

  return (
    <header className="sticky top-0 z-30 h-16 bg-white/95 backdrop-blur-xs border-b border-[#EDEDED] px-4 sm:px-6 lg:px-8 flex items-center justify-between gap-4">
      {/* Left: Mobile drawer button + Page Title & Subtitle */}
      <div className="flex items-center gap-3 min-w-0">
        <button
          type="button"
          onClick={onMenuClick}
          className="lg:hidden p-2 text-[#525866] hover:text-[#111827] rounded-lg border border-[#EDEDED] bg-white hover:bg-[#F7F7F8] transition-colors"
          aria-label="Open navigation menu"
        >
          <Menu className="w-4 h-4" />
        </button>

        <div className="min-w-0">
          <h1 className="font-display text-[17px] sm:text-[18px] font-semibold text-[#111827] tracking-tight truncate">
            {title}
          </h1>
          {description && (
            <p className="text-[12px] text-[#525866] truncate hidden sm:block">
              {description}
            </p>
          )}
        </div>
      </div>

      {/* Right: Live Status Chip + Primary CTA */}
      <div className="flex items-center gap-2.5 flex-shrink-0">
        <button
          type="button"
          onClick={() => checkHealth(undefined, true)}
          disabled={isCheckingHealth}
          aria-label="Refresh backend connection status"
          title="Click to check FastAPI backend sync status"
          className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border text-[12px] font-medium transition-colors duration-150 ${
            healthStatus === 'online'
              ? 'bg-[#ECFDF5] border-[#D1FAE5] text-[#047857] hover:bg-[#D1FAE5]/70'
              : healthStatus === 'loading'
              ? 'bg-[#FFFBEB] border-[#FDE68A] text-[#B45309]'
              : 'bg-[#FFFBEB] border-[#FDE68A] text-[#B45309] hover:bg-[#FEF3C7]'
          }`}
        >
          <span
            className={`w-1.5 h-1.5 rounded-full flex-shrink-0 ${
              healthStatus === 'online' ? 'bg-[#059669]' : 'bg-[#D97706]'
            }`}
            aria-hidden="true"
          />
          <span className="whitespace-nowrap">
            {isCheckingHealth || healthStatus === 'loading'
              ? 'Checking sync...'
              : healthStatus === 'online'
              ? 'All sources in sync'
              : 'Backend offline'}
          </span>
          <RefreshCw
            className={`w-3 h-3 opacity-70 ${isCheckingHealth ? 'animate-spin' : ''}`}
            aria-hidden="true"
          />
        </button>

        <Link to="/detection">
          <Button
            variant="primary"
            size="sm"
            className="rounded-lg px-3.5 h-9 text-[12px] font-medium whitespace-nowrap"
            leftIcon={<Plus className="w-3.5 h-3.5" />}
          >
            <span className="hidden sm:inline">New detection</span>
            <span className="sm:hidden">Detect</span>
          </Button>
        </Link>
      </div>
    </header>
  );
};
