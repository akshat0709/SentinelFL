import React from 'react';

export type BadgeVariant = 'neutral' | 'forest' | 'sage' | 'amber' | 'red' | 'outline' | 'demo' | 'blue';

interface BadgeProps {
  children: React.ReactNode;
  variant?: BadgeVariant;
  size?: 'sm' | 'md';
  className?: string;
  dot?: boolean;
}

export const Badge: React.FC<BadgeProps> = ({
  children,
  variant = 'neutral',
  size = 'sm',
  className = '',
  dot = false,
}) => {
  const sizeClasses = size === 'sm' ? 'px-2.5 py-0.5 text-[11px]' : 'px-3 py-1 text-xs';

  const variantClasses: Record<BadgeVariant, { container: string; dotColor?: string }> = {
    neutral: {
      container: 'bg-[#F3F4F6] text-[#4B5563] border border-[#E5E7EB]',
      dotColor: 'bg-[#9CA3AF]',
    },
    forest: {
      container: 'bg-[#ECFDF5] text-[#059669] border border-[#D1FAE5]',
      dotColor: 'bg-[#059669]',
    },
    sage: {
      container: 'bg-[#F1F5F9] text-[#475569] border border-[#E2E8F0]',
      dotColor: 'bg-[#64748B]',
    },
    blue: {
      container: 'bg-[#EFF6FF] text-[#1D4ED8] border border-[#DBEAFE]',
      dotColor: 'bg-[#2563EB]',
    },
    amber: {
      container: 'bg-[#FFFBEB] text-[#B45309] border border-[#FDE68A]',
      dotColor: 'bg-[#D97706]',
    },
    red: {
      container: 'bg-[#FEF2F2] text-[#DC2626] border border-[#FECACA]',
      dotColor: 'bg-[#DC2626]',
    },
    outline: {
      container: 'bg-white text-[#4B5563] border border-[#E5E7EB]',
      dotColor: 'bg-[#9CA3AF]',
    },
    demo: {
      container: 'bg-[#FFFBEB] text-[#B45309] border border-dashed border-[#FCD34D] font-mono tracking-tight',
      dotColor: 'bg-[#F59E0B]',
    },
  };

  const current = variantClasses[variant] || variantClasses.neutral;

  return (
    <span
      className={`inline-flex items-center gap-1.5 font-medium rounded-full ${sizeClasses} ${current.container} ${className}`}
    >
      {dot && (
        <span
          className={`w-1.5 h-1.5 rounded-full flex-shrink-0 ${current.dotColor || 'bg-current'}`}
          aria-hidden="true"
        />
      )}
      <span>{children}</span>
    </span>
  );
};
