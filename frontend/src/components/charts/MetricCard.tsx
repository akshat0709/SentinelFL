import React from 'react';
import { Card } from '@/components/ui/Card';
import { Badge } from '@/components/ui/Badge';

interface MetricCardProps {
  label: string;
  value: string | number;
  subValue?: string;
  badge?: {
    text: string;
    variant: 'neutral' | 'forest' | 'sage' | 'amber' | 'red';
  };
  icon?: React.ReactNode;
  hint?: string;
  className?: string;
}

export const MetricCard: React.FC<MetricCardProps> = ({
  label,
  value,
  subValue,
  badge,
  icon,
  hint,
  className = '',
}) => {
  return (
    <Card className={`p-4 sm:p-5 hover:border-[#DCDCE0] transition-colors duration-150 ${className}`}>
      <div className="flex items-center justify-between gap-2">
        <p className="text-xs font-medium text-[#525866]">{label}</p>
        {icon && (
          <div className="text-[#525866] p-1.5 rounded-lg bg-[#F7F7F8] border border-[#EDEDED]">
            {icon}
          </div>
        )}
      </div>

      <div className="mt-2.5 flex items-baseline gap-2">
        <span className="text-[28px] leading-tight font-semibold tracking-tight text-[#111827] tabular-nums">
          {value}
        </span>
        {subValue && (
          <span className="text-xs text-[#525866] tabular-nums">{subValue}</span>
        )}
      </div>

      {(badge || hint) && (
        <div className="mt-2.5 flex items-center justify-between gap-2 text-xs">
          {hint ? (
            <span className="text-xs text-[#525866] truncate">{hint}</span>
          ) : (
            <span />
          )}
          {badge && (
            <Badge variant={badge.variant} size="sm">
              {badge.text}
            </Badge>
          )}
        </div>
      )}
    </Card>
  );
};
