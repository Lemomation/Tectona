import React from 'react';
import {
  Anchor,
  Building2,
  Crosshair,
  Minus,
  Plus,
  Trash2,
  X,
} from 'lucide-react';
import {
  defaultPopulationForTier,
  ERA_PROFILES,
  formatPopulation,
} from '../engine/civilization';
import { unitToLatLon } from '../engine/tectonics';
import type {
  CivilizationEra,
  Settlement,
  SettlementTier,
} from '../types/planet';

interface CityInspectorCardProps {
  city: Settlement;
  era: CivilizationEra;
  canBePort: boolean;
  connectedRoads: number;
  connectedSeaLanes: number;
  onUpdate: (
    cityId: string,
    patch: Partial<Pick<Settlement, 'name' | 'tier' | 'population' | 'isPort'>>,
  ) => void;
  onFlyToLocal: (city: Settlement) => void;
  onDelete: (cityId: string) => void;
  onClose: () => void;
}

const TIER_OPTIONS: { id: SettlementTier; label: string }[] = [
  { id: 'hamlet', label: 'Hamlet' },
  { id: 'town', label: 'Town' },
  { id: 'city', label: 'City' },
  { id: 'metropolis', label: 'Metro' },
  { id: 'capital', label: 'Capital' },
];

export const CityInspectorCard: React.FC<CityInspectorCardProps> = ({
  city,
  era,
  canBePort,
  connectedRoads,
  connectedSeaLanes,
  onUpdate,
  onFlyToLocal,
  onDelete,
  onClose,
}) => {
  const { latRad, lonRad } = unitToLatLon(city.position);
  const latDeg = (latRad * 180) / Math.PI;
  const lonDeg = (lonRad * 180) / Math.PI;
  const habPct = Math.round(city.habitability * 100);
  const harborPct = Math.round(city.harborScore * 100);
  const eraLabel = ERA_PROFILES[era].label;

  const handleTierSelect = (nextTier: SettlementTier) => {
    if (nextTier === city.tier) return;
    const suggestedPop = defaultPopulationForTier(nextTier, era, city.habitability);
    onUpdate(city.id, { tier: nextTier, population: suggestedPop });
  };

  const stepPopulation = (factor: number) => {
    const raw = Math.max(200, Math.round((city.population * factor) / 100) * 100);
    onUpdate(city.id, { population: raw });
  };

  return (
    <div className="absolute bottom-14 right-4 z-20 w-[308px] rounded-md border border-[#1E2C42] bg-[#0B111C] text-[#E6EDF7] shadow-2xl select-none">
      {/* Header: Editable Name + Close */}
      <div className="flex items-center justify-between gap-2 border-b border-[#182334] px-3 py-2">
        <div className="flex min-w-0 flex-1 items-center gap-2">
          <Building2
            className={`h-3.5 w-3.5 shrink-0 ${
              city.tier === 'capital' ? 'text-[#F5B84B]' : 'text-[#22B8CF]'
            }`}
          />
          <input
            type="text"
            value={city.name}
            onChange={(e) => onUpdate(city.id, { name: e.target.value })}
            aria-label="Settlement name"
            className="w-full min-w-0 bg-transparent text-sm font-semibold text-white outline-none focus:border-b focus:border-[#22B8CF]"
          />
        </div>
        <button
          type="button"
          onClick={onClose}
          title="Close inspector (Esc)"
          className="rounded p-1 text-[#7D92AE] transition-colors hover:bg-[#162133] hover:text-white"
        >
          <X className="h-3.5 w-3.5" />
        </button>
      </div>

      {/* Body */}
      <div className="space-y-3 px-3 py-2.5">
        {/* Coordinate & Era Metadata Line */}
        <div className="flex flex-wrap items-center gap-x-1.5 gap-y-0.5 font-mono text-[11px] tabular-nums text-[#8FA4BE]">
          <span>
            {latDeg >= 0 ? `${latDeg.toFixed(2)}°N` : `${Math.abs(latDeg).toFixed(2)}°S`},{' '}
            {lonDeg >= 0 ? `${lonDeg.toFixed(2)}°E` : `${Math.abs(lonDeg).toFixed(2)}°W`}
          </span>
          <span className="text-[#3C4F69]">·</span>
          <span className="text-[#6CE3B5]">Hab {habPct}%</span>
          <span className="text-[#3C4F69]">·</span>
          <span>Ø {(city.urbanRadiusKm * 2).toFixed(1)} km</span>
          <span className="text-[#3C4F69]">·</span>
          <span className="font-sans text-[#7D92AE]">{eraLabel}</span>
        </div>

        {/* Tier Selector */}
        <div className="space-y-1">
          <div className="flex items-center justify-between text-[11px]">
            <span className="uppercase tracking-wider text-[#7A8FA9]">Settlement Tier</span>
            <span className="text-[#8DA2BE]">
              {city.foundedMode === 'manual' ? 'Manual' : 'Auto-placed'}
            </span>
          </div>
          <div className="grid grid-cols-5 gap-0.5 rounded border border-[#192436] bg-[#080C14] p-0.5">
            {TIER_OPTIONS.map((opt) => {
              const active = city.tier === opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => handleTierSelect(opt.id)}
                  className={`rounded py-1 text-[10px] font-medium transition-colors ${
                    active
                      ? opt.id === 'capital'
                        ? 'bg-[#362912] text-[#FAD17A]'
                        : 'bg-[#153142] text-[#6EE2F5]'
                      : 'text-[#8499B5] hover:bg-[#121C2C] hover:text-white'
                  }`}
                >
                  {opt.label}
                </button>
              );
            })}
          </div>
        </div>

        {/* Population Control */}
        <div className="flex items-center justify-between gap-2">
          <span className="text-[11px] uppercase tracking-wider text-[#7A8FA9]">Population</span>
          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={() => stepPopulation(0.75)}
              title="Decrease population"
              className="flex h-6 w-6 items-center justify-center rounded border border-[#1E2C42] bg-[#101826] text-[#9EB2CC] transition-colors hover:border-[#2E4464] hover:text-white"
            >
              <Minus className="h-3 w-3" />
            </button>
            <input
              type="number"
              min={200}
              max={50_000_000}
              step={1000}
              value={city.population}
              onChange={(e) => {
                const parsed = parseInt(e.target.value, 10);
                if (!Number.isNaN(parsed) && parsed >= 100) {
                  onUpdate(city.id, { population: Math.min(50_000_000, parsed) });
                }
              }}
              className="h-6 w-24 rounded border border-[#1E2C42] bg-[#080C14] px-1.5 text-right font-mono text-xs tabular-nums text-white outline-none focus:border-[#22B8CF]"
            />
            <button
              type="button"
              onClick={() => stepPopulation(1.35)}
              title="Increase population"
              className="flex h-6 w-6 items-center justify-center rounded border border-[#1E2C42] bg-[#101826] text-[#9EB2CC] transition-colors hover:border-[#2E4464] hover:text-white"
            >
              <Plus className="h-3 w-3" />
            </button>
            <span className="w-11 text-right font-mono text-[11px] tabular-nums text-[#22B8CF]">
              {formatPopulation(city.population)}
            </span>
          </div>
        </div>

        {/* Port City Designation Toggle */}
        <div className="flex items-center justify-between gap-2 border-t border-[#162030] pt-2">
          <div className="min-w-0">
            <div className="flex items-center gap-1.5 text-xs font-medium text-[#D6E2F0]">
              <Anchor
                className={`h-3.5 w-3.5 ${
                  city.isPort ? 'text-[#38D6EA]' : 'text-[#5C718D]'
                }`}
              />
              <span>Port City</span>
            </div>
            <div className="font-mono text-[10px] tabular-nums text-[#748AA6]">
              {canBePort || city.isPort
                ? `Harbor shelter ${harborPct}%`
                : 'Inland — too far from navigable sea'}
            </div>
          </div>
          <button
            type="button"
            disabled={!canBePort && !city.isPort}
            onClick={() => onUpdate(city.id, { isPort: !city.isPort })}
            className={`rounded border px-2.5 py-1 text-[11px] font-medium transition-colors disabled:opacity-35 disabled:pointer-events-none ${
              city.isPort
                ? 'border-[#22B8CF] bg-[#123242] text-[#7BE8F7]'
                : 'border-[#1E2C42] bg-[#101826] text-[#9BB0CB] hover:border-[#2E4464] hover:text-white'
            }`}
          >
            {city.isPort ? 'Designated' : 'Designate'}
          </button>
        </div>

        {/* Site Traits & Network Links */}
        <div className="space-y-1 border-t border-[#162030] pt-2 text-[11px]">
          {city.siteTraits.length > 0 && (
            <div className="text-[#9AB0CA] leading-snug">
              {city.siteTraits.join(' · ')}
            </div>
          )}
          <div className="flex items-center gap-2 font-mono text-[10px] tabular-nums text-[#7188A4]">
            <span>
              {connectedRoads} {connectedRoads === 1 ? 'road' : 'roads'}
            </span>
            <span className="text-[#3C4F69]">·</span>
            <span>
              {connectedSeaLanes} {connectedSeaLanes === 1 ? 'sea lane' : 'sea lanes'}
            </span>
          </div>
        </div>
      </div>

      {/* Footer Actions */}
      <div className="flex items-center justify-between gap-2 border-t border-[#182334] bg-[#080D16] px-3 py-2">
        <button
          type="button"
          onClick={() => onFlyToLocal(city)}
          className="flex flex-1 items-center justify-center gap-1.5 rounded bg-[#142D3E] px-2.5 py-1.5 text-xs font-medium text-[#70E0F5] transition-colors hover:bg-[#1A3D54] hover:text-white"
        >
          <Crosshair className="h-3.5 w-3.5" />
          Zoom to Urban Grid
        </button>
        <button
          type="button"
          onClick={() => onDelete(city.id)}
          title="Delete settlement"
          className="flex items-center justify-center rounded border border-[#2C2029] bg-[#17121A] px-2.5 py-1.5 text-xs font-medium text-[#E07A7A] transition-colors hover:border-[#522A32] hover:bg-[#24161D] hover:text-[#F59B9B]"
        >
          <Trash2 className="h-3.5 w-3.5" />
        </button>
      </div>
    </div>
  );
};
