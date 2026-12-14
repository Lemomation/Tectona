import React from 'react';
import type { PlanetConfig } from '../types/planet';
import { AppIcon } from './AppIcon';

interface PlanetLoadingScreenProps {
  config: PlanetConfig;
  title: string;
  progressPct: number;
  progressLabel: string;
}

export const PlanetLoadingScreen: React.FC<PlanetLoadingScreenProps> = ({
  config,
  title,
  progressPct,
  progressLabel,
}) => {
  const clamped = Math.max(4, Math.min(100, Math.round(progressPct)));

  return (
    <div className="flex h-full w-full flex-1 items-center justify-center bg-[#070B12] px-6 text-[#E6EDF7] select-none">
      <div className="w-full max-w-md rounded-xl border border-[#1B273A] bg-[#0D131F] p-6 shadow-2xl">
        <div className="flex items-center gap-3.5">
          <div className="relative flex h-11 w-11 shrink-0 items-center justify-center">
            <AppIcon className="h-11 w-11 animate-pulse" />
          </div>
          <div className="min-w-0 flex-1">
            <h2 className="truncate text-sm font-semibold text-white">
              {title}
            </h2>
            <p className="mt-0.5 truncate text-xs text-[#8CA2BE]">
              {config.name} · {config.plateCount} plates · R{' '}
              {Math.round(config.radiusKm).toLocaleString()} km
            </p>
          </div>
          <span className="font-mono text-xs font-semibold tabular-nums text-[#5CE1F5]">
            {clamped}%
          </span>
        </div>

        {/* Smooth Progress Track */}
        <div className="mt-5 h-1.5 w-full overflow-hidden rounded-full bg-[#151F30]">
          <div
            className="h-full rounded-full bg-gradient-to-r from-[#1A8EA6] to-[#38D4EC] transition-[width] duration-200 ease-out"
            style={{ width: `${clamped}%` }}
          />
        </div>

        <div className="mt-3 flex items-center justify-between gap-2 text-xs">
          <span className="truncate text-[#B5C6DC]">{progressLabel}</span>
          <span className="shrink-0 font-mono text-[11px] tabular-nums text-[#6B809C]">
            {config.tectonicAgeMa} Ma
          </span>
        </div>
      </div>
    </div>
  );
};
