import React, { useMemo, useState } from 'react';
import { ArrowLeft, ArrowRight, Dices } from 'lucide-react';
import { computeGeophysics, PLANET_ARCHETYPES } from '../engine/geophysics';
import type { PlanetArchetype, PlanetConfig } from '../types/planet';

interface FormationStudioProps {
  initialConfig: PlanetConfig;
  onLaunchSimulation: (draftConfig: PlanetConfig) => void;
  onOpenBlankEditor?: (draftConfig: PlanetConfig) => void;
  onBackToMenu: () => void;
}

export const FormationStudio: React.FC<FormationStudioProps> = ({
  initialConfig,
  onLaunchSimulation,
  onOpenBlankEditor,
  onBackToMenu,
}) => {
  const [draft, setDraft] = useState<PlanetConfig>(() => ({
    ...initialConfig,
    climate: { ...initialConfig.climate },
  }));

  const metrics = useMemo(() => computeGeophysics(draft), [draft]);
  const isBlankWorld = draft.archetype === 'blank-ocean';
  const activeArchetypeDef = useMemo(
    () => PLANET_ARCHETYPES.find((a) => a.id === draft.archetype) ?? PLANET_ARCHETYPES[0],
    [draft.archetype],
  );
  const handleProceed = () => {
    if (isBlankWorld && onOpenBlankEditor) {
      onOpenBlankEditor({ ...draft, tectonicAgeMa: 0 });
    } else {
      onLaunchSimulation(draft);
    }
  };

  const handleArchetypeSelect = (archId: PlanetArchetype) => {
    const def = PLANET_ARCHETYPES.find((a) => a.id === archId);
    if (!def) return;
    setDraft((prev) => ({
      ...prev,
      archetype: archId,
      ...def.defaults,
    }));
  };

  // Proportional interior cross-section radii
  const R_MAX = 96;
  const totalR = draft.radiusKm;
  const crustR = R_MAX;
  const mantleOuterR = R_MAX * ((totalR - metrics.crustKm * 2.4) / totalR);
  const outerCoreR =
    R_MAX * ((metrics.innerCoreKm + metrics.outerCoreKm) / totalR);
  const innerCoreR = R_MAX * (metrics.innerCoreKm / totalR);

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-[#080B11] text-[#E6EDF7]">
      {/* Simple Linear Step Header */}
      <header className="flex h-[54px] shrink-0 items-center justify-between gap-6 border-b border-[#192334] bg-[#0B1018] px-6">
        <button
          type="button"
          onClick={onBackToMenu}
          className="flex items-center gap-1.5 text-xs font-medium text-[#95A9C4] hover:text-white transition-colors whitespace-nowrap shrink-0"
        >
          <ArrowLeft className="h-3.5 w-3.5" />
          Main Menu
        </button>

        <div className="flex items-center gap-2.5 text-sm font-semibold text-white whitespace-nowrap">
          <span className="font-mono text-xs font-medium text-[#22B8CF]">
            Step 1 of 2
          </span>
          <span className="text-[#3C4F69]">·</span>
          <span>Planetary Formation & Geophysics</span>
        </div>

        <button
          type="button"
          onClick={handleProceed}
          className="flex items-center gap-2 rounded-lg bg-[#22B8CF] px-4 py-1.5 text-xs font-semibold text-[#06131A] hover:bg-[#38CBE0] transition-colors whitespace-nowrap shrink-0"
        >
          {isBlankWorld ? 'Open Blank Ocean World' : 'Run Tectonic Simulation'}
          <ArrowRight className="h-3.5 w-3.5" />
        </button>
      </header>

      {/* Main Content */}
      <main className="flex-1 overflow-y-auto px-6 py-7">
        <div className="mx-auto max-w-[1160px] grid grid-cols-1 lg:grid-cols-12 gap-7 items-start">
          {/* Left: Formation Parameters */}
          <div className="lg:col-span-6 rounded-xl border border-[#1C283B] bg-[#0E1420] p-6 flex flex-col gap-5">
            <div>
              <h2 className="text-base font-semibold text-white">
                Planetary Formation Parameters
              </h2>
              <p className="mt-1 text-xs text-[#8297B3]">
                Set the physical structure and initial lithospheric conditions for your planet.
              </p>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div className="flex flex-col gap-1.5">
                <label className="text-xs font-medium text-[#95A9C4]">
                  Planet Name
                </label>
                <input
                  type="text"
                  value={draft.name}
                  onChange={(e) =>
                    setDraft((p) => ({ ...p, name: e.target.value }))
                  }
                  className="rounded-md border border-[#233248] bg-[#080C14] px-3 py-2 text-sm text-white focus:border-[#22B8CF] focus:outline-none"
                />
              </div>

              <div className="flex flex-col gap-1.5">
                <label className="text-xs font-medium text-[#95A9C4]">
                  Archetype
                </label>
                <select
                  value={draft.archetype}
                  onChange={(e) =>
                    handleArchetypeSelect(e.target.value as PlanetArchetype)
                  }
                  className="rounded-md border border-[#233248] bg-[#080C14] px-3 py-2 text-sm text-white focus:border-[#22B8CF] focus:outline-none"
                >
                  {PLANET_ARCHETYPES.map((a) => (
                    <option key={a.id} value={a.id}>
                      {a.label}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <p className="rounded-md border border-[#1B2B40] bg-[#09111C] px-3 py-2 text-xs leading-relaxed text-[#9AB2CD]">
              {activeArchetypeDef.summary}
            </p>

            {/* Sliders */}
            <div className="flex flex-col gap-4 pt-3 border-t border-[#192334]">
              {(
                [
                  {
                    label: 'Radius (km)',
                    value: draft.radiusKm,
                    display: `${Math.round(draft.radiusKm).toLocaleString()} km`,
                    min: 2400,
                    max: 11500,
                    step: 50,
                    onChange: (v: number) =>
                      setDraft((p) => ({ ...p, radiusKm: v })),
                  },
                  {
                    label: 'Core Mass Fraction',
                    value: draft.coreMassFraction,
                    display: draft.coreMassFraction.toFixed(3),
                    min: 0.14,
                    max: 0.62,
                    step: 0.005,
                    onChange: (v: number) =>
                      setDraft((p) => ({ ...p, coreMassFraction: v })),
                  },
                  {
                    label: 'Internal Heat',
                    value: draft.internalHeat,
                    display: `${draft.internalHeat.toFixed(2)}× Earth`,
                    min: 0.25,
                    max: 2.1,
                    step: 0.05,
                    onChange: (v: number) =>
                      setDraft((p) => ({ ...p, internalHeat: v })),
                  },
                  {
                    label: 'Tectonic Plates',
                    value: draft.plateCount,
                    display: `${draft.plateCount} plates`,
                    min: 6,
                    max: 28,
                    step: 1,
                    onChange: (v: number) =>
                      setDraft((p) => ({ ...p, plateCount: v })),
                  },
                  {
                    label: 'Continental Crust %',
                    value: draft.continentalCrustFrac,
                    display: `${Math.round(draft.continentalCrustFrac * 100)}%`,
                    min: 0.0,
                    max: 0.72,
                    step: 0.02,
                    onChange: (v: number) =>
                      setDraft((p) => ({ ...p, continentalCrustFrac: v })),
                  },
                  {
                    label: 'Ocean Coverage',
                    value: draft.oceanCoverage,
                    display: `${Math.round(draft.oceanCoverage * 100)}%`,
                    min: 0.15,
                    max: 1.0,
                    step: 0.01,
                    onChange: (v: number) =>
                      setDraft((p) => ({ ...p, oceanCoverage: v })),
                  },
                  {
                    label: 'Mantle Hotspot Plumes',
                    value: draft.hotspotCount,
                    display: `${draft.hotspotCount} chains`,
                    min: 0,
                    max: 12,
                    step: 1,
                    onChange: (v: number) =>
                      setDraft((p) => ({ ...p, hotspotCount: v })),
                  },
                ] as const
              ).map((s) => (
                <div key={s.label} className="flex flex-col gap-1.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-[#B8C7DC]">{s.label}</span>
                    <span className="font-mono tabular-nums font-medium text-white">
                      {s.display}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={s.min}
                    max={s.max}
                    step={s.step}
                    value={s.value}
                    onChange={(e) => s.onChange(parseFloat(e.target.value))}
                    className="studio-slider w-full"
                  />
                </div>
              ))}
            </div>

            {/* Seed */}
            <div className="flex items-center gap-3 pt-3 border-t border-[#192334]">
              <label className="text-xs font-medium text-[#95A9C4] whitespace-nowrap">
                World Seed
              </label>
              <input
                type="number"
                value={draft.seed}
                onChange={(e) =>
                  setDraft((p) => ({
                    ...p,
                    seed: parseInt(e.target.value, 10) || 1,
                  }))
                }
                className="w-36 rounded-md border border-[#233248] bg-[#080C14] px-2.5 py-1.5 font-mono text-xs tabular-nums text-white focus:border-[#22B8CF] focus:outline-none"
              />
              <button
                type="button"
                onClick={() =>
                  setDraft((p) => ({
                    ...p,
                    seed: Math.floor(1000000 + Math.random() * 8999999),
                  }))
                }
                className="flex items-center gap-1.5 rounded-md border border-[#24354D] bg-[#141F30] px-3 py-1.5 text-xs font-medium text-[#C8D6E8] hover:border-[#22B8CF] hover:text-white transition-colors"
              >
                <Dices className="h-3.5 w-3.5 text-[#22B8CF]" />
                Randomize
              </button>
            </div>

            {/* Notes */}
            <div className="flex flex-col gap-1.5 pt-3 border-t border-[#192334]">
              <label className="text-xs font-medium text-[#95A9C4]">
                Worldbuilding Notes & Lore
              </label>
              <textarea
                rows={3}
                value={draft.notes}
                onChange={(e) =>
                  setDraft((p) => ({ ...p, notes: e.target.value }))
                }
                placeholder="Write lore, geological history, or worldbuilding goals for this planet..."
                className="w-full resize-none rounded-md border border-[#233248] bg-[#080C14] px-3 py-2 text-xs text-[#DCE6F3] placeholder-[#526580] focus:border-[#22B8CF] focus:outline-none"
              />
            </div>
          </div>

          {/* Right: Interior Differentiation & Geophysics Summary */}
          <div className="lg:col-span-6 flex flex-col gap-6">
            <div className="rounded-xl border border-[#1C283B] bg-[#0E1420] p-6 flex flex-col gap-6">
              <div className="flex items-center justify-between">
                <h2 className="text-base font-semibold text-white">
                  Interior Differentiation & Geophysics
                </h2>
                <span className="font-mono text-xs tabular-nums text-[#8399B6]">
                  {metrics.massEarths.toFixed(2)} M⊕ ·{' '}
                  {Math.round(metrics.surfaceAreaMkm2).toLocaleString()}M km²
                </span>
              </div>

              {/* Cross-section Diagram */}
              <div className="flex flex-wrap items-center justify-center gap-8 rounded-lg border border-[#182233] bg-[#090D15] py-7 px-4">
                <svg
                  width={208}
                  height={208}
                  viewBox="-104 -104 208 208"
                  className="shrink-0"
                >
                  <circle r={crustR} fill="#286E8C" />
                  <circle r={Math.max(10, mantleOuterR)} fill="#9E3F1F" />
                  <circle r={Math.max(6, outerCoreR)} fill="#E2882A" />
                  <circle r={Math.max(3, innerCoreR)} fill="#F7DC88" />
                </svg>

                <div className="flex flex-col gap-3 text-xs text-[#C4D3E6]">
                  <div className="flex items-center gap-2.5">
                    <span className="h-3 w-3 rounded-sm bg-[#F7DC88]" />
                    <span>Solid Inner Core</span>
                    <span className="ml-auto font-mono text-[#7F94B0]">
                      {Math.round(metrics.innerCoreKm)} km
                    </span>
                  </div>
                  <div className="flex items-center gap-2.5">
                    <span className="h-3 w-3 rounded-sm bg-[#E2882A]" />
                    <span>Liquid Outer Core</span>
                    <span className="ml-auto font-mono text-[#7F94B0]">
                      {Math.round(metrics.outerCoreKm)} km
                    </span>
                  </div>
                  <div className="flex items-center gap-2.5">
                    <span className="h-3 w-3 rounded-sm bg-[#9E3F1F]" />
                    <span>Silicate Mantle</span>
                    <span className="ml-auto font-mono text-[#7F94B0]">
                      {Math.round(metrics.mantleKm)} km
                    </span>
                  </div>
                  <div className="flex items-center gap-2.5">
                    <span className="h-3 w-3 rounded-sm bg-[#286E8C]" />
                    <span>Crust & Oceans</span>
                    <span className="ml-auto font-mono text-[#7F94B0]">
                      {Math.round(metrics.crustKm)} km
                    </span>
                  </div>
                </div>
              </div>

              {/* Calculated Physical Readouts */}
              <div className="grid grid-cols-2 gap-x-6 gap-y-4">
                <div>
                  <div className="text-[11px] text-[#788EA9]">
                    Surface Gravity
                  </div>
                  <div className="mt-0.5 font-mono text-base font-semibold tabular-nums text-white">
                    {metrics.surfaceGravityMs2.toFixed(2)} m/s²{' '}
                    <span className="text-xs font-normal text-[#8DA2BE]">
                      ({metrics.surfaceGravityG.toFixed(2)} g)
                    </span>
                  </div>
                </div>
                <div>
                  <div className="text-[11px] text-[#788EA9]">Mean Density</div>
                  <div className="mt-0.5 font-mono text-base font-semibold tabular-nums text-white">
                    {metrics.meanDensityGcm3.toFixed(2)} g/cm³
                  </div>
                </div>
                <div>
                  <div className="text-[11px] text-[#788EA9]">
                    Escape Velocity
                  </div>
                  <div className="mt-0.5 font-mono text-base font-semibold tabular-nums text-white">
                    {metrics.escapeVelocityKms.toFixed(2)} km/s
                  </div>
                </div>
                <div>
                  <div className="text-[11px] text-[#788EA9]">Max Relief</div>
                  <div className="mt-0.5 font-mono text-base font-semibold tabular-nums text-white">
                    ±{metrics.maxReliefKm.toFixed(1)} km
                  </div>
                </div>
                <div>
                  <div className="text-[11px] text-[#788EA9]">
                    Tectonic Regime
                  </div>
                  <div className="mt-0.5 text-sm font-medium text-[#22B8CF]">
                    {metrics.tectonicRegime}
                  </div>
                </div>
                <div>
                  <div className="text-[11px] text-[#788EA9]">
                    Magnetosphere
                  </div>
                  <div className="mt-0.5 text-sm font-medium text-[#D6E2F0]">
                    {metrics.magnetosphere}
                  </div>
                </div>
              </div>
            </div>

            {/* Primary Step Progression Card */}
            <button
              type="button"
              onClick={handleProceed}
              className="flex w-full items-center justify-between rounded-xl border border-[#22B8CF]/60 bg-[#113142] px-6 py-4 text-left transition-colors hover:bg-[#174258]"
            >
              <div>
                <div className="text-sm font-semibold text-white">
                  {isBlankWorld
                    ? 'Open Blank Ocean Canvas'
                    : 'Run Tectonic Drift Simulation'}
                </div>
                <div className="mt-0.5 text-xs text-[#9AC8DA]">
                  {isBlankWorld
                    ? 'Jump directly into the editor on a pristine global ocean to sculpt continents, archipelagos, and coral atolls from scratch.'
                    : 'Inspect plates drifting on the live 3D globe, then freeze your favorite epoch to start sculpting.'}
                </div>
              </div>
              <ArrowRight className="h-5 w-5 text-[#5CE1F5] shrink-0" />
            </button>
          </div>
        </div>
      </main>
    </div>
  );
};
