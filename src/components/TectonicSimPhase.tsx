import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowLeft,
  ArrowRight,
  Flame,
  Globe,
  Map as MapIcon,
  Pause,
  Play,
  RotateCcw,
  SkipForward,
  Sparkles,
} from 'lucide-react';
import { formatScaleDistance } from '../engine/mathSphere';
import { useTectonicWorker } from '../engine/useTectonicWorker';
import { PlanetLoadingScreen } from './PlanetLoadingScreen';
import type {
  BrushSettings,
  CameraViewState,
  MapLayerMode,
  OverlayToggles,
  PlanetConfig,
  ProjectionMode,
  SurfaceProbe,
} from '../types/planet';
import {
  PlanetViewport,
  type PlanetViewportHandle,
} from './PlanetViewport';

interface TectonicSimPhaseProps {
  config: PlanetConfig;
  onBackToCreate: (currentDraft: PlanetConfig) => void;
  onFreezeEpochAndEdit: (frozenConfig: PlanetConfig) => void;
}

const SIM_BRUSH_DUMMY: BrushSettings = {
  radiusKm: 200,
  strength: 0.4,
  roughness: 0.5,
  autoScaleWithZoom: true,
};

function describeEpoch(ageMa: number): string {
  if (ageMa < 35) return 'Early Lithospheric Rifting';
  if (ageMa < 95) return 'Subduction & Volcanic Island Arcs';
  if (ageMa < 170) return 'Active Continental Collision & Orogeny';
  return 'Mature Fold Belts & Hotspot Chains';
}

export const TectonicSimPhase: React.FC<TectonicSimPhaseProps> = ({
  config,
  onBackToCreate,
  onFreezeEpochAndEdit,
}) => {
  const [epochMa, setEpochMa] = useState<number>(config.tectonicAgeMa);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [isScrubbing, setIsScrubbing] = useState<boolean>(false);
  const scrubTimerRef = useRef<number | null>(null);
  const [layerMode, setLayerMode] = useState<MapLayerMode>('terrain');
  const [projection, setProjection] = useState<ProjectionMode>('globe');
  const [overlays, setOverlays] = useState<OverlayToggles>({
    atlas: false,
    temperature: false,
    precipitation: false,
    currents: false,
    plates: false,
    stress: false,
    habitability: false,
    contours: false,
    graticule: false,
    plateBoundaries: true,
    hotspots: true,
    hillshade: true,
    rivers: false,
    settlements: false,
    roads: false,
    shipping: false,
    autoSpin: false,
  });

  const [cameraState, setCameraState] = useState<CameraViewState>({
    focusLat: 0.18,
    focusLon: 0.45,
    altitudeKm: config.radiusKm * 2.15,
  });
  const [probe, setProbe] = useState<SurfaceProbe | null>(null);
  const viewportRef = useRef<PlanetViewportHandle | null>(null);

  const activeConfig = useMemo<PlanetConfig>(
    () => ({ ...config, tectonicAgeMa: epochMa }),
    [config, epochMa],
  );

  const {
    field: tectonicField,
    isComputing,
    progressPct,
    progressLabel,
  } = useTectonicWorker(activeConfig, isPlaying || isScrubbing, true);

  useEffect(() => {
    return () => {
      if (scrubTimerRef.current !== null) {
        window.clearTimeout(scrubTimerRef.current);
      }
    };
  }, []);

  // Non-blocking playback paced cleanly behind background Web Worker completion
  useEffect(() => {
    if (!isPlaying || isComputing) return;
    if (epochMa >= 250) {
      setIsPlaying(false);
      return;
    }
    const id = window.setTimeout(() => {
      setEpochMa((prev) => Math.min(250, prev + 5));
    }, 120);
    return () => window.clearTimeout(id);
  }, [isPlaying, isComputing, epochMa]);

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-[#080B11] text-[#E6EDF7]">
      {/* Simple Step 2 Header */}
      <header className="z-30 flex h-[54px] shrink-0 items-center justify-between gap-6 border-b border-[#192334] bg-[#0B1018] px-6">
        <button
          type="button"
          onClick={() => onBackToCreate(activeConfig)}
          className="flex items-center gap-1.5 text-xs font-medium text-[#95A9C4] hover:text-white transition-colors whitespace-nowrap shrink-0"
        >
          <ArrowLeft className="h-3.5 w-3.5" />
          Edit Parameters
        </button>

        <div className="flex items-center gap-2.5 text-sm font-semibold text-white whitespace-nowrap">
          <span className="font-mono text-xs font-medium text-[#22B8CF]">
            Step 2 of 2
          </span>
          <span className="text-[#3C4F69]">·</span>
          <span>Tectonic Drift Simulation</span>
          <span className="hidden sm:inline text-[#3C4F69]">·</span>
          <span className="hidden sm:inline font-normal text-[#9DB1CB]">
            {config.name}
          </span>
        </div>

        <button
          type="button"
          onClick={() => {
            setIsPlaying(false);
            onFreezeEpochAndEdit(activeConfig);
          }}
          className="flex items-center gap-2 rounded-lg bg-[#22B8CF] px-4 py-1.5 text-xs font-semibold text-[#06131A] hover:bg-[#38CBE0] transition-colors whitespace-nowrap shrink-0"
        >
          Freeze Epoch ({epochMa} Ma) & Edit Globe
          <ArrowRight className="h-3.5 w-3.5" />
        </button>
      </header>

      {/* Interactive Full-Viewport 3D Globe (or non-blocking Loading Screen) */}
      <main className="relative flex flex-1 min-h-0 w-full overflow-hidden">
        {!tectonicField ? (
          <PlanetLoadingScreen
            config={activeConfig}
            title="Building Tectonic Simulation"
            progressPct={progressPct}
            progressLabel={progressLabel}
          />
        ) : (
          <>
            <PlanetViewport
              ref={viewportRef}
              config={activeConfig}
              tectonicField={tectonicField}
              edits={[]}
              layerMode={layerMode}
              projection={projection}
              overlays={overlays}
              activeTool="orbit"
              brush={SIM_BRUSH_DUMMY}
              cameraState={cameraState}
              measurePoints={[]}
              onCameraChange={setCameraState}
              onProbeUpdate={setProbe}
              onAddEdits={() => {}}
              onBrushAutoScale={() => {}}
              onMeasureClick={() => {}}
            />

        {/* Minimal Top-Left Epoch Readout */}
        <div className="pointer-events-none fixed left-5 top-[68px] z-20 flex flex-col gap-1">
          <div className="flex items-baseline gap-2.5">
            <span className="font-mono text-xl font-semibold tabular-nums text-white">
              T + {epochMa} Ma
            </span>
            <span className="text-xs text-[#22B8CF] font-medium">
              {describeEpoch(epochMa)}
            </span>
          </div>
          <div className="text-xs text-[#899EB8]">
            Drag to orbit · Scroll to zoom · Inspect colliding plates, trenches, and island arcs
          </div>
          {probe && (
            <div className="mt-1 font-mono text-[11px] tabular-nums text-[#C4D4E8]">
              {probe.plateName} ({probe.crustType}) ·{' '}
              {probe.elevationKm >= 0
                ? `+${probe.elevationKm.toFixed(2)} km`
                : `${probe.elevationKm.toFixed(2)} km`}{' '}
              · Alt {formatScaleDistance(cameraState.altitudeKm)}
            </div>
          )}
        </div>

        {/* Focused Bottom Epoch & Tectonic Simulation Bar */}
        <div className="pointer-events-none fixed inset-x-0 bottom-4 z-20 flex justify-center px-4">
          <div className="pointer-events-auto w-full max-w-[960px] rounded-xl border border-[#223045] bg-[#0D131E]/95 p-4 shadow-2xl flex flex-col gap-3.5">
            {/* Row 1: Playback + Geological Timeline Scrubber */}
            <div className="flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={() => {
                  if (epochMa >= 250) setEpochMa(0);
                  setIsPlaying((v) => !v);
                }}
                className="flex items-center gap-1.5 rounded-md border border-[#22B8CF]/70 bg-[#123242] px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-[#19455B] transition-colors whitespace-nowrap shrink-0"
              >
                {isPlaying ? (
                  <>
                    <Pause className="h-3.5 w-3.5" />
                    Pause
                  </>
                ) : (
                  <>
                    <Play className="h-3.5 w-3.5" />
                    Play Drift
                  </>
                )}
              </button>

              <button
                type="button"
                onClick={() => {
                  setIsPlaying(false);
                  setEpochMa((prev) => Math.min(250, prev + 10));
                }}
                className="flex items-center gap-1 rounded-md border border-[#233248] bg-[#101826] px-2.5 py-1.5 text-xs text-[#C0CFE2] hover:border-[#364B6B] hover:text-white transition-colors whitespace-nowrap shrink-0"
              >
                <SkipForward className="h-3.5 w-3.5" />
                +10 Ma
              </button>

              <button
                type="button"
                onClick={() => {
                  setIsPlaying(false);
                  setEpochMa(0);
                }}
                className="flex items-center gap-1 rounded-md border border-[#233248] bg-[#101826] px-2.5 py-1.5 text-xs text-[#A3B6CE] hover:text-white transition-colors whitespace-nowrap shrink-0"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                0 Ma
              </button>

              <div className="flex flex-1 items-center gap-3 min-w-[220px]">
                <span className="font-mono text-[11px] text-[#6E839E]">
                  0 Ma
                </span>
                <input
                  type="range"
                  min={0}
                  max={250}
                  step={5}
                  value={epochMa}
                  onPointerDown={() => {
                    setIsPlaying(false);
                    setIsScrubbing(true);
                    if (scrubTimerRef.current !== null) {
                      window.clearTimeout(scrubTimerRef.current);
                    }
                  }}
                  onPointerUp={() => {
                    if (scrubTimerRef.current !== null) {
                      window.clearTimeout(scrubTimerRef.current);
                    }
                    scrubTimerRef.current = window.setTimeout(() => {
                      setIsScrubbing(false);
                    }, 120);
                  }}
                  onChange={(e) => {
                    setIsPlaying(false);
                    setIsScrubbing(true);
                    setEpochMa(parseInt(e.target.value, 10));
                    if (scrubTimerRef.current !== null) {
                      window.clearTimeout(scrubTimerRef.current);
                    }
                    scrubTimerRef.current = window.setTimeout(() => {
                      setIsScrubbing(false);
                    }, 220);
                  }}
                  className="studio-slider flex-1"
                />
                <span className="font-mono text-[11px] text-[#6E839E]">
                  250 Ma
                </span>
              </div>
            </div>

            {/* Row 2: Tectonic Inspection View Switches + Freeze CTA */}
            <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[#182233] pt-3">
              <div className="flex flex-wrap items-center gap-2">
                <div className="flex items-center gap-1">
                  {(
                    [
                      { key: 'plates', label: 'Plates' },
                      { key: 'stress', label: 'Stress' },
                      { key: 'atlas', label: 'Atlas' },
                    ] as const
                  ).map((m) => (
                    <button
                      key={m.key}
                      type="button"
                      onClick={() =>
                        setOverlays((o) => ({ ...o, [m.key]: !o[m.key] }))
                      }
                      className={`rounded-md border px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                        overlays[m.key]
                          ? 'border-[#22B8CF]/70 bg-[#122D3D] text-[#7BE3F6]'
                          : 'border-[#1C283A] bg-[#0F1724] text-[#8DA2BE] hover:text-white'
                      }`}
                    >
                      {m.label}
                    </button>
                  ))}
                </div>

                <button
                  type="button"
                  onClick={() =>
                    setOverlays((o) => ({
                      ...o,
                      plateBoundaries: !o.plateBoundaries,
                    }))
                  }
                  className={`flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                    overlays.plateBoundaries
                      ? 'border-[#22B8CF]/70 bg-[#122D3D] text-[#7BE3F6]'
                      : 'border-[#1C283A] bg-[#0F1724] text-[#8DA2BE] hover:text-white'
                  }`}
                >
                  <Sparkles className="h-3.5 w-3.5" />
                  Fault Lines
                </button>

                <button
                  type="button"
                  onClick={() =>
                    setOverlays((o) => ({ ...o, hotspots: !o.hotspots }))
                  }
                  className={`flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                    overlays.hotspots
                      ? 'border-[#E59A3C]/70 bg-[#2C2112] text-[#F7C278]'
                      : 'border-[#1C283A] bg-[#0F1724] text-[#8DA2BE] hover:text-white'
                  }`}
                >
                  <Flame className="h-3.5 w-3.5" />
                  Hotspots
                </button>

                <div className="flex items-center gap-0.5 rounded-md bg-[#080C14] p-0.5 border border-[#1A2537]">
                  <button
                    type="button"
                    onClick={() => setProjection('globe')}
                    className={`flex items-center gap-1 rounded px-2 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                      projection === 'globe'
                        ? 'bg-[#1A2A3E] text-white'
                        : 'text-[#8499B5] hover:text-white'
                    }`}
                  >
                    <Globe className="h-3.5 w-3.5" />
                    Globe
                  </button>
                  <button
                    type="button"
                    onClick={() => setProjection('flat2d')}
                    className={`flex items-center gap-1 rounded px-2 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                      projection === 'flat2d'
                        ? 'bg-[#1A2A3E] text-white'
                        : 'text-[#8499B5] hover:text-white'
                    }`}
                  >
                    <MapIcon className="h-3.5 w-3.5" />
                    2D
                  </button>
                </div>
              </div>

              <button
                type="button"
                onClick={() => {
                  setIsPlaying(false);
                  onFreezeEpochAndEdit(activeConfig);
                }}
                className="flex items-center gap-1.5 rounded-lg bg-[#22B8CF] px-4 py-1.5 text-xs font-semibold text-[#06131A] hover:bg-[#38CBE0] transition-colors whitespace-nowrap shrink-0"
              >
                Freeze Epoch & Start Editing
                <ArrowRight className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        </div>
          </>
        )}
      </main>
    </div>
  );
};
