import React, { useMemo, useRef, useState } from 'react';
import {
  Anchor,
  ArrowDown,
  ArrowUp,
  Building2,
  ChevronDown,
  ChevronRight,
  CircleDot,
  CloudRain,
  Compass,
  Crosshair,
  Download,
  Equal,
  Eye,
  EyeOff,
  Flame,
  FlipHorizontal2,
  FlipVertical2,
  Globe,
  Grid3X3,
  ImagePlus,
  Lasso,
  Layers,
  Lock,
  Map as MapIcon,
  Maximize2,
  Mountain,
  Move,
  Navigation,
  Palette,
  PanelLeftClose,
  Redo2,
  RefreshCw,
  RotateCcw,
  RotateCw,
  Route,
  Ruler,
  Ship,
  Sliders,
  Sparkles,
  Sprout,
  Thermometer,
  Trash2,
  Undo2,
  Unlock,
  Waves,
  Wind,
} from 'lucide-react';
import { ERA_PROFILES, formatPopulation } from '../engine/civilization';
import { formatScaleArea, formatScaleDistance, isPolygonEditKind } from '../engine/mathSphere';
import { unitToLatLon, type TectonicField } from '../engine/tectonics';
import type {
  BrushSettings,
  CameraViewState,
  CivilizationEra,
  CivilizationState,
  ClimateConfig,
  EditTool,
  MapLayerMode,
  MapStylePreset,
  OverlayToggles,
  PlanetConfig,
  ProjectionMode,
  ReferenceBlendMode,
  ReferenceLayer,
  Settlement,
  TerrainEditOp,
} from '../types/planet';

interface EditorSidebarProps {
  config: PlanetConfig;
  tectonicField: TectonicField;
  edits: TerrainEditOp[];
  civilization: CivilizationState;
  selectedCityId: string | null;
  canUndo: boolean;
  canRedo: boolean;
  activeTool: EditTool;
  brush: BrushSettings;
  layerMode: MapLayerMode;
  mapStyle: MapStylePreset;
  projection: ProjectionMode;
  overlays: OverlayToggles;
  cameraState: CameraViewState;
  collapsed: boolean;
  onToggleCollapse: () => void;
  onSelectTool: (tool: EditTool) => void;
  onBrushChange: (patch: Partial<BrushSettings>) => void;
  onLayerChange: (layer: MapLayerMode) => void;
  onMapStyleChange: (style: MapStylePreset) => void;
  onProjectionChange: (proj: ProjectionMode) => void;
  onOverlayToggle: (key: keyof OverlayToggles) => void;
  onClimateChange: (patch: Partial<ClimateConfig>) => void;
  onEraChange: (era: CivilizationEra) => void;
  onDensityChange: (density: number) => void;
  onToggleAutoReroute: (enabled: boolean) => void;
  onAutoPopulate: () => void;
  onRerouteNetworks: () => void;
  onClearCivilization: () => void;
  onSelectCity: (city: Settlement) => void;
  onUndo: () => void;
  onRedo: () => void;
  onClearEdits: () => void;
  onRemoveEditGroup: (ids: string[]) => void;
  onFlyTo: (target: Partial<CameraViewState>) => void;
  onExportPng: (kind: 'atlas' | 'heightmap') => void;
  onExportJson: () => void;
  referenceLayers: ReferenceLayer[];
  selectedReferenceId: string | null;
  onImportReferenceFile: (file: File) => void;
  onSelectReferenceLayer: (id: string | null) => void;
  onUpdateReferenceLayer: (id: string, patch: Partial<ReferenceLayer>) => void;
  onDeleteReferenceLayer: (id: string) => void;
  onReorderReferenceLayer: (id: string, direction: 'up' | 'down') => void;
  onCenterReferenceHere: (id: string) => void;
  onFitReferenceWorld: (id: string) => void;
}

const MIN_REF_SPAN_RAD = 0.0002;
const MAX_REF_SPAN_RAD = Math.PI * 0.5;

function refSpanToSlider(rad: number): number {
  const clamped = Math.max(MIN_REF_SPAN_RAD, Math.min(MAX_REF_SPAN_RAD, rad));
  return (
    (Math.log(clamped) - Math.log(MIN_REF_SPAN_RAD)) /
    (Math.log(MAX_REF_SPAN_RAD) - Math.log(MIN_REF_SPAN_RAD))
  );
}

function sliderToRefSpan(t: number): number {
  const clamped = Math.max(0, Math.min(1, t));
  return Math.exp(
    Math.log(MIN_REF_SPAN_RAD) +
      clamped * (Math.log(MAX_REF_SPAN_RAD) - Math.log(MIN_REF_SPAN_RAD)),
  );
}

const REF_BLEND_MODES: { id: ReferenceBlendMode; label: string }[] = [
  { id: 'normal', label: 'Normal' },
  { id: 'multiply', label: 'Multiply' },
  { id: 'screen', label: 'Screen' },
  { id: 'overlay', label: 'Overlay' },
  { id: 'difference', label: 'Diff' },
];

const MIN_BRUSH_KM = 0.05;
const MAX_BRUSH_KM = 2400;

function brushKmToSlider(km: number): number {
  const clamped = Math.max(MIN_BRUSH_KM, Math.min(MAX_BRUSH_KM, km));
  return (
    (Math.log(clamped) - Math.log(MIN_BRUSH_KM)) /
    (Math.log(MAX_BRUSH_KM) - Math.log(MIN_BRUSH_KM))
  );
}

function sliderToBrushKm(t: number): number {
  const clamped = Math.max(0, Math.min(1, t));
  return Math.exp(
    Math.log(MIN_BRUSH_KM) +
      clamped * (Math.log(MAX_BRUSH_KM) - Math.log(MIN_BRUSH_KM)),
  );
}

const TOOLS: {
  id: EditTool;
  label: string;
  keyHint: string;
  icon: React.ComponentType<{ className?: string }>;
}[] = [
  { id: 'orbit', label: 'Orbit', keyHint: 'V', icon: Compass },
  { id: 'city', label: 'City', keyHint: 'C', icon: Building2 },
  { id: 'select', label: 'Lasso', keyHint: 'A', icon: Lasso },
  { id: 'measure', label: 'Measure', keyHint: 'U', icon: Ruler },
  { id: 'raise', label: 'Raise', keyHint: 'R', icon: ArrowUp },
  { id: 'lower', label: 'Lower', keyHint: 'L', icon: ArrowDown },
  { id: 'mountain', label: 'Ridge', keyHint: 'M', icon: Mountain },
  { id: 'island', label: 'Island', keyHint: 'I', icon: Flame },
  { id: 'river', label: 'Canyon', keyHint: 'W', icon: Waves },
  { id: 'flatten', label: 'Flatten', keyHint: 'F', icon: Equal },
  { id: 'smooth', label: 'Smooth', keyHint: 'S', icon: Wind },
  { id: 'crater', label: 'Crater', keyHint: 'K', icon: CircleDot },
];

function formatEditKindLabel(kind: string): string {
  switch (kind) {
    case 'poly_land':
      return 'Landmass Fill';
    case 'poly_sea':
      return 'Carved Sea';
    case 'poly_mountain':
      return 'Mountain Massif';
    case 'poly_flatten':
      return 'Flattened Area';
    default:
      return kind;
  }
}

const DATA_LAYERS: {
  key: 'habitability' | 'currents' | 'temperature' | 'precipitation' | 'atlas' | 'plates' | 'stress';
  label: string;
  icon: React.ComponentType<{ className?: string }>;
}[] = [
  { key: 'habitability', label: 'Habitat', icon: Sprout },
  { key: 'currents', label: 'Currents', icon: Navigation },
  { key: 'temperature', label: 'Temp', icon: Thermometer },
  { key: 'precipitation', label: 'Precip', icon: CloudRain },
  { key: 'atlas', label: 'Atlas', icon: Mountain },
  { key: 'plates', label: 'Plates', icon: Layers },
  { key: 'stress', label: 'Stress', icon: Flame },
];

const ERA_ORDER: CivilizationEra[] = ['ancient', 'sail', 'industrial', 'modern'];

const STYLE_PRESETS: {
  id: MapStylePreset;
  label: string;
  swatches: [string, string, string];
}[] = [
  { id: 'realistic', label: 'Relief', swatches: ['#1B5E8E', '#3D7246', '#BFA878'] },
  { id: 'flat', label: 'Flat 2D', swatches: ['#6BB6D8', '#9CC796', '#EADCB5'] },
  { id: 'anime', label: 'Anime', swatches: ['#24A9E1', '#38B86A', '#F5D58E'] },
  { id: 'strategy', label: 'Strategy', swatches: ['#365A73', '#738A5C', '#C2AD80'] },
  { id: 'medieval', label: 'Medieval', swatches: ['#A6B0A4', '#DECBA4', '#5A3E28'] },
  { id: 'blueprint', label: 'Blueprint', swatches: ['#0B203D', '#1D4670', '#7BE8FF'] },
];

const SCALE_JUMPS: { label: string; altKm: number; brushKm: number }[] = [
  { label: 'Orbit', altKm: 13500, brushKm: 650 },
  { label: 'Region', altKm: 420, brushKm: 28 },
  { label: 'Local', altKm: 28, brushKm: 2.2 },
  { label: 'Sub-km', altKm: 0.45, brushKm: 0.06 },
];

export const EditorSidebar: React.FC<EditorSidebarProps> = ({
  config,
  tectonicField,
  edits,
  civilization,
  selectedCityId,
  canUndo,
  canRedo,
  activeTool,
  brush,
  mapStyle,
  projection,
  overlays,
  cameraState,
  collapsed,
  onToggleCollapse,
  onSelectTool,
  onBrushChange,
  onMapStyleChange,
  onProjectionChange,
  onOverlayToggle,
  onClimateChange,
  onEraChange,
  onDensityChange,
  onToggleAutoReroute,
  onAutoPopulate,
  onRerouteNetworks,
  onClearCivilization,
  onSelectCity,
  onUndo,
  onRedo,
  onClearEdits,
  onRemoveEditGroup,
  onFlyTo,
  onExportPng,
  onExportJson,
  referenceLayers,
  selectedReferenceId,
  onImportReferenceFile,
  onSelectReferenceLayer,
  onUpdateReferenceLayer,
  onDeleteReferenceLayer,
  onReorderReferenceLayer,
  onCenterReferenceHere,
  onFitReferenceWorld,
}) => {
  const [openCiv, setOpenCiv] = useState(true);
  const [cityQuery, setCityQuery] = useState('');
  const [openLayers, setOpenLayers] = useState(true);
  const [openRefLayers, setOpenRefLayers] = useState(true);
  const [openClimate, setOpenClimate] = useState(false);
  const [openBookmarks, setOpenBookmarks] = useState(false);
  const [openExport, setOpenExport] = useState(false);
  const refFileInputRef = useRef<HTMLInputElement | null>(null);

  const selectedRefLayer = useMemo(() => {
    if (referenceLayers.length === 0) return null;
    if (selectedReferenceId) {
      const match = referenceLayers.find((l) => l.id === selectedReferenceId);
      if (match) return match;
    }
    return referenceLayers[referenceLayers.length - 1];
  }, [referenceLayers, selectedReferenceId]);

  const civStats = useMemo(() => {
    let totalPop = 0;
    let ports = 0;
    for (const s of civilization.settlements) {
      totalPop += s.population;
      if (s.isPort) ports++;
    }
    return {
      totalPop,
      cities: civilization.settlements.length,
      ports,
      roads: civilization.roads.length,
      shipping: civilization.shippingRoutes.length,
    };
  }, [civilization]);

  const sortedSettlements = useMemo(() => {
    const q = cityQuery.trim().toLowerCase();
    const list = q
      ? civilization.settlements.filter((s) => s.name.toLowerCase().includes(q))
      : civilization.settlements;
    return [...list].sort((a, b) => b.population - a.population);
  }, [civilization.settlements, cityQuery]);

  const editBookmarks = useMemo(() => {
    const groups: {
      id: string;
      groupId?: string;
      kind: string;
      label?: string;
      ids: string[];
      radiusKm: number;
      areaKm2?: number;
      latRad: number;
      lonRad: number;
      createdAt: number;
    }[] = [];
    for (const op of edits) {
      const prev = groups[groups.length - 1];
      if (op.groupId && prev && prev.groupId === op.groupId) {
        prev.ids.push(op.id);
        prev.createdAt = op.createdAt;
        if (op.radiusKm > prev.radiusKm) {
          prev.radiusKm = op.radiusKm;
          const { latRad, lonRad } = unitToLatLon(op.polyCenter ?? op.p0);
          prev.latRad = latRad;
          prev.lonRad = lonRad;
        }
        if (op.areaKm2 && !prev.areaKm2) prev.areaKm2 = op.areaKm2;
        continue;
      }
      const isPoly = isPolygonEditKind(op.kind);
      if (
        !op.groupId &&
        !isPoly &&
        prev &&
        !prev.groupId &&
        prev.kind === op.kind &&
        Math.abs(op.createdAt - prev.createdAt) < 1600 &&
        Math.abs(op.radiusKm - prev.radiusKm) < prev.radiusKm * 0.3
      ) {
        prev.ids.push(op.id);
        prev.createdAt = op.createdAt;
      } else {
        const { latRad, lonRad } = unitToLatLon(op.polyCenter ?? op.p0);
        const effRadiusKm = op.areaKm2
          ? Math.max(op.radiusKm, Math.sqrt(op.areaKm2 / Math.PI))
          : op.radiusKm;
        groups.push({
          id: op.groupId ?? op.id,
          groupId: op.groupId,
          kind: op.kind,
          label: op.label,
          ids: [op.id],
          radiusKm: effRadiusKm,
          areaKm2: op.areaKm2,
          latRad,
          lonRad,
          createdAt: op.createdAt,
        });
      }
    }
    return groups.reverse();
  }, [edits]);

  if (collapsed) return null;

  const scaleTierLabel =
    brush.radiusKm < 1
      ? 'Sub-km Micro'
      : brush.radiusKm < 25
        ? 'Local'
        : brush.radiusKm < 250
          ? 'Regional'
          : 'Planetary';

  const isSelectTool = activeTool === 'select';
  const isCityTool = activeTool === 'city';
  const isRefTool = activeTool === 'reference';
  const isSculptTool =
    activeTool !== 'orbit' &&
    activeTool !== 'measure' &&
    !isSelectTool &&
    !isCityTool &&
    !isRefTool;

  return (
    <aside className="z-20 flex h-full w-[300px] shrink-0 flex-col border-r border-[#192334] bg-[#0C111B] text-[#E6EDF7] select-none">
      {/* Sidebar Top Action Bar: Projection, Undo/Redo, Collapse */}
      <div className="flex items-center justify-between gap-2 border-b border-[#182233] px-3 py-2.5 shrink-0">
        <div className="flex items-center gap-0.5 rounded-md bg-[#080C14] p-0.5 border border-[#1A2537]">
          <button
            type="button"
            onClick={() => onProjectionChange('globe')}
            className={`flex items-center gap-1 rounded px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap ${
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
            onClick={() => onProjectionChange('flat2d')}
            className={`flex items-center gap-1 rounded px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap ${
              projection === 'flat2d'
                ? 'bg-[#1A2A3E] text-white'
                : 'text-[#8499B5] hover:text-white'
            }`}
          >
            <MapIcon className="h-3.5 w-3.5" />
            2D Map
          </button>
        </div>

        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={onUndo}
            disabled={!canUndo}
            title="Undo (Ctrl+Z)"
            className="flex h-7 w-7 items-center justify-center rounded-md border border-[#1F2D42] bg-[#101826] text-[#B8C7DC] transition-colors hover:bg-[#19253A] hover:text-white disabled:opacity-35 disabled:pointer-events-none"
          >
            <Undo2 className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={onRedo}
            disabled={!canRedo}
            title="Redo (Ctrl+Y)"
            className="flex h-7 w-7 items-center justify-center rounded-md border border-[#1F2D42] bg-[#101826] text-[#B8C7DC] transition-colors hover:bg-[#19253A] hover:text-white disabled:opacity-35 disabled:pointer-events-none"
          >
            <Redo2 className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={onToggleCollapse}
            title="Hide Sidebar (H)"
            className="flex h-7 w-7 items-center justify-center rounded-md border border-[#1F2D42] bg-[#101826] text-[#8DA2BE] transition-colors hover:bg-[#19253A] hover:text-white"
          >
            <PanelLeftClose className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Scrollable Editor Controls */}
      <div className="flex-1 overflow-y-auto px-3 py-3 space-y-4">
        {/* Terrain Tools */}
        <section>
          <div className="mb-2 flex items-center justify-between">
            <h2 className="text-[11px] font-semibold uppercase tracking-wider text-[#7A8FA9]">
              Terrain Tools
            </h2>
            <span className="text-[11px] text-[#5F738E]">Mid/Right-drag orbits</span>
          </div>

          <div className="grid grid-cols-2 gap-1.5">
            {TOOLS.map((t) => {
              const Icon = t.icon;
              const active = activeTool === t.id;
              return (
                <button
                  key={t.id}
                  type="button"
                  onClick={() => onSelectTool(t.id)}
                  className={`flex items-center justify-between rounded-md border px-2.5 py-1.5 text-xs font-medium transition-colors ${
                    active
                      ? 'border-[#22B8CF] bg-[#123242] text-white'
                      : 'border-[#1B273A] bg-[#101826] text-[#A4B6CE] hover:border-[#2C405C] hover:text-white'
                  }`}
                >
                  <span className="flex items-center gap-1.5 truncate">
                    <Icon className="h-3.5 w-3.5 shrink-0" />
                    <span className="truncate">{t.label}</span>
                  </span>
                  <span className="font-mono text-[10px] text-[#667B96]">
                    {t.keyHint}
                  </span>
                </button>
              );
            })}
          </div>
        </section>

        {/* Brush Scale & Quick Zoom */}
        <section className="space-y-3 border-t border-[#182233] pt-3">
          <div className="flex items-center justify-between">
            <h2 className="text-[11px] font-semibold uppercase tracking-wider text-[#7A8FA9]">
              {isSelectTool
                ? 'Selection Fill Settings'
                : isSculptTool
                  ? 'Brush & Scale'
                  : 'Camera Scale'}
            </h2>
            <span className="text-[11px] font-medium text-[#22B8CF]">
              {isSelectTool ? 'Freehand / Poly' : scaleTierLabel}
            </span>
          </div>

          {isSelectTool && (
            <p className="rounded-md border border-[#1A2A3E] bg-[#09111C] px-2.5 py-2 text-[11px] leading-relaxed text-[#9AB1CC]">
              Drag to draw a freehand selection, or click corners to close a polygon. Use Generate to synthesize realistic islands, archipelagos, atolls, fjords, and more—or fill directly.
            </p>
          )}

          {isCityTool && (
            <p className="rounded-md border border-[#1A2A3E] bg-[#09111C] px-2.5 py-2 text-[11px] leading-relaxed text-[#9AB1CC]">
              Click land to found a settlement, or click any city marker to inspect, rename, toggle Port status, or zoom into its urban grid.
            </p>
          )}

          {isRefTool && (
            <p className="rounded-md border border-[#1A2A3E] bg-[#09111C] px-2.5 py-2 text-[11px] leading-relaxed text-[#9AB1CC]">
              Drag inside a reference image to move it, pull corners to scale, or drag the top knob to rotate. Right-drag or drag empty space to pan the map.
            </p>
          )}

          {/* Quick Altitude Jumps */}
          <div className="grid grid-cols-4 gap-1 rounded-md border border-[#192436] bg-[#080C14] p-0.5">
            {SCALE_JUMPS.map((jump) => {
              const isNear =
                Math.abs(
                  Math.log(cameraState.altitudeKm) - Math.log(jump.altKm),
                ) < 0.55;
              return (
                <button
                  key={jump.label}
                  type="button"
                  onClick={() => {
                    onFlyTo({ altitudeKm: jump.altKm });
                    if (brush.autoScaleWithZoom) {
                      onBrushChange({ radiusKm: jump.brushKm });
                    }
                  }}
                  className={`rounded py-1 text-[11px] font-medium transition-colors ${
                    isNear
                      ? 'bg-[#173242] text-[#5CE1F5]'
                      : 'text-[#8DA2BE] hover:bg-[#141E2F] hover:text-white'
                  }`}
                >
                  {jump.label}
                </button>
              );
            })}
          </div>

          {/* Brush Radius Slider (hidden when Lasso selection tool is active) */}
          {!isSelectTool && (
            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-xs">
                <span className="text-[#CBD7E6]">Radius</span>
                <div className="flex items-center gap-2">
                  <label className="flex items-center gap-1 text-[11px] text-[#8DA2BE] cursor-pointer">
                    <input
                      type="checkbox"
                      checked={brush.autoScaleWithZoom}
                      onChange={(e) =>
                        onBrushChange({ autoScaleWithZoom: e.target.checked })
                      }
                      className="accent-[#22B8CF] rounded"
                    />
                    Auto
                  </label>
                  <span className="font-mono tabular-nums font-semibold text-white">
                    {formatScaleDistance(brush.radiusKm)}
                  </span>
                </div>
              </div>
              <input
                type="range"
                min={0}
                max={1}
                step={0.002}
                value={brushKmToSlider(brush.radiusKm)}
                onChange={(e) =>
                  onBrushChange({
                    radiusKm: sliderToBrushKm(parseFloat(e.target.value)),
                    autoScaleWithZoom: false,
                  })
                }
                className="studio-slider w-full"
              />
              <div className="flex justify-between font-mono text-[10px] text-[#607490]">
                <span>50 m</span>
                <span>2,400 km</span>
              </div>
            </div>
          )}

          {/* Strength & Fractal Detail */}
          <div className="grid grid-cols-2 gap-3">
            <div className="space-y-1">
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-[#B8C7DC]">
                  {isSelectTool ? 'Elevation' : 'Strength'}
                </span>
                <span className="font-mono tabular-nums text-[#8FA4BE]">
                  {Math.round(brush.strength * 100)}%
                </span>
              </div>
              <input
                type="range"
                min={0.08}
                max={1}
                step={0.02}
                value={brush.strength}
                onChange={(e) =>
                  onBrushChange({ strength: parseFloat(e.target.value) })
                }
                className="studio-slider w-full"
              />
            </div>

            <div className="space-y-1">
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-[#B8C7DC]">
                  {isSelectTool ? 'Coast Detail' : 'Detail'}
                </span>
                <span className="font-mono tabular-nums text-[#8FA4BE]">
                  {Math.round(brush.roughness * 100)}%
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={1}
                step={0.02}
                value={brush.roughness}
                onChange={(e) =>
                  onBrushChange({ roughness: parseFloat(e.target.value) })
                }
                className="studio-slider w-full"
              />
            </div>
          </div>
        </section>

        {/* Civilization & Trade Networks Accordion */}
        <section className="border-t border-[#182233] pt-3">
          <button
            type="button"
            onClick={() => setOpenCiv((o) => !o)}
            className="flex w-full items-center justify-between text-left"
          >
            <span className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-[#7A8FA9]">
              <Building2 className="h-3.5 w-3.5 text-[#22B8CF]" />
              Civilization & Trade
              {civStats.cities > 0 && (
                <span className="font-mono text-[#22B8CF] tabular-nums">
                  ({civStats.cities})
                </span>
              )}
            </span>
            {openCiv ? (
              <ChevronDown className="h-3.5 w-3.5 text-[#6E829E]" />
            ) : (
              <ChevronRight className="h-3.5 w-3.5 text-[#6E829E]" />
            )}
          </button>

          {openCiv && (
            <div className="mt-2.5 space-y-2.5">
              {/* Era Selector */}
              <div className="space-y-1">
                <div className="grid grid-cols-4 gap-0.5 rounded-md border border-[#192436] bg-[#080C14] p-0.5">
                  {ERA_ORDER.map((eraId) => {
                    const active = civilization.era === eraId;
                    const prof = ERA_PROFILES[eraId];
                    return (
                      <button
                        key={eraId}
                        type="button"
                        onClick={() => onEraChange(eraId)}
                        className={`rounded py-1 text-[10px] font-medium transition-colors ${
                          active
                            ? 'bg-[#173242] text-[#66E3F6]'
                            : 'text-[#8DA2BE] hover:bg-[#141E2F] hover:text-white'
                        }`}
                      >
                        {prof.shortLabel === 'Industrial' ? 'Ind.' : prof.shortLabel}
                      </button>
                    );
                  })}
                </div>
                <p className="text-[11px] leading-snug text-[#7D93AE]">
                  {ERA_PROFILES[civilization.era].description}
                </p>
              </div>

              {/* Settlement Density Slider */}
              <div className="space-y-1">
                <div className="flex items-center justify-between text-[11px]">
                  <span className="text-[#B8C7DC]">Settlement Density</span>
                  <span className="font-mono tabular-nums text-[#8FA4BE]">
                    {Math.round(civilization.density * 100)}%
                  </span>
                </div>
                <input
                  type="range"
                  min={0.15}
                  max={1}
                  step={0.05}
                  value={civilization.density}
                  onChange={(e) => onDensityChange(parseFloat(e.target.value))}
                  className="studio-slider w-full"
                />
              </div>

              {/* Auto-Populate & Reroute Controls */}
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={onAutoPopulate}
                  className="flex flex-1 items-center justify-center gap-1.5 rounded-md bg-[#22B8CF] px-2.5 py-1.5 text-xs font-semibold text-[#06131A] transition-colors hover:bg-[#3CE0F6]"
                >
                  <Sparkles className="h-3.5 w-3.5" />
                  Auto-Populate
                </button>
                <button
                  type="button"
                  onClick={onRerouteNetworks}
                  disabled={civStats.cities < 2}
                  title="Recalculate terrain roads and current-aware sea lanes"
                  className="flex items-center justify-center gap-1 rounded-md border border-[#22324A] bg-[#101826] px-2.5 py-1.5 text-xs font-medium text-[#BFD0E5] transition-colors hover:border-[#22B8CF] hover:text-white disabled:opacity-35 disabled:pointer-events-none"
                >
                  <RefreshCw className="h-3.5 w-3.5" />
                  Reroute
                </button>
              </div>

              <div className="flex items-center justify-between text-[11px]">
                <label className="flex items-center gap-1.5 text-[#8DA2BE] cursor-pointer">
                  <input
                    type="checkbox"
                    checked={civilization.autoReroute}
                    onChange={(e) => onToggleAutoReroute(e.target.checked)}
                    className="accent-[#22B8CF] rounded"
                  />
                  Auto-reroute on edits
                </label>
                {civStats.cities > 0 && (
                  <button
                    type="button"
                    onClick={onClearCivilization}
                    className="text-[#D96B6B] hover:text-[#F08888]"
                  >
                    Clear
                  </button>
                )}
              </div>

              {/* Planetary Census Summary */}
              {civStats.cities > 0 && (
                <div className="space-y-1 border-t border-[#162030] pt-2">
                  <div className="flex flex-wrap items-center gap-x-1.5 gap-y-0.5 font-mono text-[11px] tabular-nums text-[#C8D7EA]">
                    <span className="font-semibold text-white">
                      {formatPopulation(civStats.totalPop)}
                    </span>
                    <span className="text-[#455873]">·</span>
                    <span>{civStats.cities} cities</span>
                    <span className="text-[#455873]">·</span>
                    <span className="text-[#5CD8EB]">{civStats.ports} ports</span>
                  </div>
                  <div className="flex items-center gap-1.5 font-mono text-[10px] tabular-nums text-[#7C91AC]">
                    <span>{civStats.roads} land roads</span>
                    <span className="text-[#3D506A]">·</span>
                    <span>{civStats.shipping} sea lanes</span>
                  </div>
                </div>
              )}

              {/* Settlement Directory */}
              {civStats.cities > 0 && (
                <div className="space-y-1.5 pt-0.5">
                  {civStats.cities > 8 && (
                    <input
                      type="text"
                      value={cityQuery}
                      onChange={(e) => setCityQuery(e.target.value)}
                      placeholder="Filter settlements..."
                      className="w-full rounded border border-[#1B273A] bg-[#080C14] px-2 py-1 text-xs text-[#DCE6F3] placeholder-[#586D88] outline-none focus:border-[#22B8CF]"
                    />
                  )}
                  <div className="max-h-44 space-y-1 overflow-y-auto pr-0.5">
                    {sortedSettlements.map((city) => {
                      const active = city.id === selectedCityId;
                      return (
                        <button
                          key={city.id}
                          type="button"
                          onClick={() => onSelectCity(city)}
                          className={`flex w-full items-center justify-between gap-2 rounded border px-2 py-1 text-left text-xs transition-colors ${
                            active
                              ? 'border-[#22B8CF] bg-[#123242] text-white'
                              : 'border-[#1B273A] bg-[#0B111C] text-[#D4E0EE] hover:border-[#2C405C]'
                          }`}
                        >
                          <span className="flex min-w-0 items-center gap-1.5">
                            <span
                              className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                                city.tier === 'capital'
                                  ? 'bg-[#F5B84B]'
                                  : city.tier === 'metropolis'
                                    ? 'bg-[#EAF2FC]'
                                    : 'bg-[#7A92AF]'
                              }`}
                            />
                            <span className="truncate font-medium">{city.name}</span>
                            {city.isPort && (
                              <Anchor className="h-2.5 w-2.5 shrink-0 text-[#38D6EA]" />
                            )}
                          </span>
                          <span className="shrink-0 font-mono text-[10px] tabular-nums text-[#8FA4BE]">
                            {formatPopulation(city.population)}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}
            </div>
          )}
        </section>

        {/* Map Style Presets */}
        <section className="border-t border-[#182233] pt-3">
          <div className="mb-2 flex items-center justify-between">
            <h2 className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-[#7A8FA9]">
              <Palette className="h-3.5 w-3.5 text-[#22B8CF]" />
              Map Style
            </h2>
            <span className="text-[11px] text-[#5F738E] capitalize">
              {STYLE_PRESETS.find((s) => s.id === mapStyle)?.label ?? 'Relief'}
            </span>
          </div>

          <div className="grid grid-cols-2 gap-1.5">
            {STYLE_PRESETS.map((preset) => {
              const active = mapStyle === preset.id;
              return (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => onMapStyleChange(preset.id)}
                  className={`flex items-center justify-between gap-2 rounded-md border px-2.5 py-1.5 text-xs font-medium transition-colors ${
                    active
                      ? 'border-[#22B8CF] bg-[#123242] text-white'
                      : 'border-[#1B273A] bg-[#101826] text-[#A4B6CE] hover:border-[#2C405C] hover:text-white'
                  }`}
                >
                  <span className="truncate">{preset.label}</span>
                  <span className="flex items-center gap-0.5 shrink-0">
                    {preset.swatches.map((hex, idx) => (
                      <span
                        key={idx}
                        className="h-2.5 w-2.5 rounded-[2px] border border-black/30"
                        style={{ backgroundColor: hex }}
                      />
                    ))}
                  </span>
                </button>
              );
            })}
          </div>
        </section>

        {/* Map Layers & Overlays Accordion */}
        <section className="border-t border-[#182233] pt-3">
          <button
            type="button"
            onClick={() => setOpenLayers((o) => !o)}
            className="flex w-full items-center justify-between text-left"
          >
            <span className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-[#7A8FA9]">
              <Layers className="h-3.5 w-3.5 text-[#22B8CF]" />
              Map Layers & Overlays
            </span>
            {openLayers ? (
              <ChevronDown className="h-3.5 w-3.5 text-[#6E829E]" />
            ) : (
              <ChevronRight className="h-3.5 w-3.5 text-[#6E829E]" />
            )}
          </button>

          {openLayers && (
            <div className="mt-2.5 space-y-2.5">
              {/* Stackable Data Layers (Mix & Match — non-exclusive!) */}
              <div className="grid grid-cols-3 gap-1">
                {DATA_LAYERS.map((l) => {
                  const Icon = l.icon;
                  const active = overlays[l.key];
                  return (
                    <button
                      key={l.key}
                      type="button"
                      onClick={() => onOverlayToggle(l.key)}
                      className={`flex items-center justify-center gap-1 rounded border px-1.5 py-1 text-[11px] font-medium transition-colors ${
                        active
                          ? 'border-[#22B8CF] bg-[#123242] text-white'
                          : 'border-[#1B273A] bg-[#101826] text-[#9EB2CC] hover:border-[#2C405C] hover:text-white'
                      }`}
                    >
                      <Icon className="h-3 w-3 shrink-0" />
                      <span className="truncate">{l.label}</span>
                    </button>
                  );
                })}
              </div>

              {overlays.habitability && (
                <div className="flex items-center justify-between rounded border border-[#1A2A3E] bg-[#09111C] px-2 py-1 text-[10px] text-[#95ABC6]">
                  <span className="flex items-center gap-1">
                    <span className="h-2 w-2 rounded-full bg-[#364253]" />
                    Barren
                  </span>
                  <span className="flex items-center gap-1">
                    <span className="h-2 w-2 rounded-full bg-[#36B58B]" />
                    Arable
                  </span>
                  <span className="flex items-center gap-1">
                    <span className="h-2 w-2 rounded-full bg-[#F5CF6B]" />
                    Prime
                  </span>
                </div>
              )}

              {overlays.currents && (
                <div className="flex items-center justify-between rounded border border-[#1A2A3E] bg-[#09111C] px-2 py-1 text-[10px] text-[#95ABC6]">
                  <span className="flex items-center gap-1.5">
                    <span className="h-2 w-2 rounded-full bg-[#FF8E3C]" />
                    Warm flow
                  </span>
                  <span className="flex items-center gap-1.5">
                    <span className="h-2 w-2 rounded-full bg-[#5CE6FF]" />
                    Cold flow
                  </span>
                  <span className="text-[#69809D]">Ocean only</span>
                </div>
              )}

              {/* Cartographic Feature Overlays */}
              <div className="grid grid-cols-2 gap-1.5">
                {(
                  [
                    { key: 'settlements', label: 'Cities', icon: Building2 },
                    { key: 'roads', label: 'Roads', icon: Route },
                    { key: 'shipping', label: 'Shipping', icon: Ship },
                    { key: 'rivers', label: 'Rivers', icon: Waves },
                    { key: 'hillshade', label: 'Hillshade', icon: Mountain },
                    { key: 'contours', label: 'Contours', icon: Layers },
                    { key: 'graticule', label: 'Lat/Lon Grid', icon: Grid3X3 },
                    { key: 'plateBoundaries', label: 'Plate Faults', icon: Sparkles },
                    { key: 'hotspots', label: 'Hotspots', icon: Flame },
                    { key: 'autoSpin', label: 'Auto Spin', icon: RotateCw },
                  ] as const
                ).map((ov) => {
                  const Icon = ov.icon;
                  const active = overlays[ov.key];
                  return (
                    <button
                      key={ov.key}
                      type="button"
                      onClick={() => onOverlayToggle(ov.key)}
                      className={`flex items-center gap-1.5 rounded border px-2 py-1 text-[11px] font-medium transition-colors ${
                        active
                          ? 'border-[#22B8CF]/70 bg-[#122D3D] text-[#7BE3F6]'
                          : 'border-[#1B2638] bg-[#0F1724] text-[#8DA2BE] hover:text-white'
                      }`}
                    >
                      <Icon className="h-3 w-3 shrink-0" />
                      <span className="truncate">{ov.label}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          )}
        </section>

        {/* Reference Overlays / Tracing Layers Accordion */}
        <section className="border-t border-[#182233] pt-3">
          <button
            type="button"
            onClick={() => setOpenRefLayers((o) => !o)}
            className="flex w-full items-center justify-between text-left"
          >
            <span className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-[#7A8FA9]">
              <ImagePlus className="h-3.5 w-3.5 text-[#22B8CF]" />
              Reference Layers
              {referenceLayers.length > 0 && (
                <span className="font-mono text-[#22B8CF] tabular-nums">
                  ({referenceLayers.length})
                </span>
              )}
            </span>
            {openRefLayers ? (
              <ChevronDown className="h-3.5 w-3.5 text-[#6E829E]" />
            ) : (
              <ChevronRight className="h-3.5 w-3.5 text-[#6E829E]" />
            )}
          </button>

          {openRefLayers && (
            <div className="mt-2.5 space-y-2.5">
              <input
                ref={refFileInputRef}
                type="file"
                accept="image/png,image/jpeg,image/webp,image/svg+xml,image/gif"
                className="hidden"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) {
                    onImportReferenceFile(file);
                  }
                  e.target.value = '';
                }}
              />

              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => refFileInputRef.current?.click()}
                  className="flex flex-1 items-center justify-center gap-1.5 rounded-md border border-[#22354E] bg-[#101B2C] px-2.5 py-1.5 text-xs font-medium text-[#D5E3F4] transition-colors hover:border-[#22B8CF] hover:text-white"
                >
                  <ImagePlus className="h-3.5 w-3.5 text-[#22B8CF]" />
                  Import Image
                </button>
                {referenceLayers.length > 0 && (
                  <button
                    type="button"
                    onClick={() =>
                      onSelectTool(activeTool === 'reference' ? 'orbit' : 'reference')
                    }
                    title="Move, scale, and rotate reference layers on map (T)"
                    className={`flex items-center justify-center gap-1 rounded-md border px-2.5 py-1.5 text-xs font-medium transition-colors ${
                      activeTool === 'reference'
                        ? 'border-[#22B8CF] bg-[#123242] text-white'
                        : 'border-[#22354E] bg-[#101826] text-[#B0C3DA] hover:border-[#22B8CF] hover:text-white'
                    }`}
                  >
                    <Move className="h-3.5 w-3.5" />
                    Move
                    <span className="font-mono text-[10px] opacity-70">T</span>
                  </button>
                )}
              </div>

              {referenceLayers.length === 0 ? (
                <p className="text-[11px] leading-snug text-[#6E839E]">
                  Import a sketch, real-world map, or tracing guide — or drag &amp; drop / Ctrl+V paste any image onto the viewport.
                </p>
              ) : (
                <>
                  {/* Layer Stack List (top layer displayed first) */}
                  <div className="max-h-36 space-y-1 overflow-y-auto pr-0.5">
                    {[...referenceLayers].reverse().map((layer, revIdx) => {
                      const active = selectedRefLayer?.id === layer.id;
                      const isTop = revIdx === 0;
                      const isBottom = revIdx === referenceLayers.length - 1;
                      return (
                        <div
                          key={layer.id}
                          onClick={() => onSelectReferenceLayer(layer.id)}
                          className={`flex cursor-pointer items-center justify-between gap-1.5 rounded border px-1.5 py-1 text-xs transition-colors ${
                            active
                              ? 'border-[#22B8CF] bg-[#123242]/90 text-white'
                              : 'border-[#1B273A] bg-[#0B111C] text-[#C8D7EA] hover:border-[#2C405C]'
                          }`}
                        >
                          <div className="flex min-w-0 items-center gap-1.5">
                            <img
                              src={layer.dataUrl}
                              alt=""
                              className="h-6 w-8 shrink-0 rounded-[3px] border border-[#24364E] bg-[#060A12] object-cover"
                            />
                            <div className="min-w-0">
                              <div className="truncate text-[11px] font-medium leading-tight">
                                {layer.name}
                              </div>
                              <div className="font-mono text-[9px] text-[#7D95B2]">
                                {Math.round(layer.opacity * 100)}% · {layer.blendMode}
                              </div>
                            </div>
                          </div>

                          <div
                            className="flex shrink-0 items-center gap-0.5"
                            onClick={(e) => e.stopPropagation()}
                          >
                            {referenceLayers.length > 1 && (
                              <>
                                <button
                                  type="button"
                                  disabled={isTop}
                                  onClick={() => onReorderReferenceLayer(layer.id, 'up')}
                                  title="Bring forward"
                                  className="p-0.5 text-[#7D93AE] hover:text-white disabled:opacity-25"
                                >
                                  <ArrowUp className="h-3 w-3" />
                                </button>
                                <button
                                  type="button"
                                  disabled={isBottom}
                                  onClick={() => onReorderReferenceLayer(layer.id, 'down')}
                                  title="Send backward"
                                  className="p-0.5 text-[#7D93AE] hover:text-white disabled:opacity-25"
                                >
                                  <ArrowDown className="h-3 w-3" />
                                </button>
                              </>
                            )}
                            <button
                              type="button"
                              onClick={() =>
                                onFlyTo({
                                  focusLat: layer.centerLat,
                                  focusLon: layer.centerLon,
                                  altitudeKm: Math.max(
                                    1.2,
                                    Math.min(
                                      config.radiusKm * 3.1,
                                      layer.spanLatRad * config.radiusKm * 3.6,
                                    ),
                                  ),
                                })
                              }
                              title="Focus camera on layer"
                              className="p-0.5 text-[#7D93AE] hover:text-[#66E3F6]"
                            >
                              <Crosshair className="h-3 w-3" />
                            </button>
                            <button
                              type="button"
                              onClick={() =>
                                onUpdateReferenceLayer(layer.id, { locked: !layer.locked })
                              }
                              title={layer.locked ? 'Unlock transform' : 'Lock position while tracing'}
                              className={`p-0.5 transition-colors ${
                                layer.locked
                                  ? 'text-[#F5B84B]'
                                  : 'text-[#7D93AE] hover:text-white'
                              }`}
                            >
                              {layer.locked ? (
                                <Lock className="h-3 w-3" />
                              ) : (
                                <Unlock className="h-3 w-3" />
                              )}
                            </button>
                            <button
                              type="button"
                              onClick={() =>
                                onUpdateReferenceLayer(layer.id, { visible: !layer.visible })
                              }
                              title={layer.visible ? 'Hide layer' : 'Show layer'}
                              className={`p-0.5 transition-colors ${
                                layer.visible
                                  ? 'text-[#7DE4F7]'
                                  : 'text-[#556982] hover:text-white'
                              }`}
                            >
                              {layer.visible ? (
                                <Eye className="h-3 w-3" />
                              ) : (
                                <EyeOff className="h-3 w-3" />
                              )}
                            </button>
                            <button
                              type="button"
                              onClick={() => onDeleteReferenceLayer(layer.id)}
                              title="Remove reference layer"
                              className="p-0.5 text-[#7D93AE] hover:text-[#EA7676]"
                            >
                              <Trash2 className="h-3 w-3" />
                            </button>
                          </div>
                        </div>
                      );
                    })}
                  </div>

                  {/* Selected Layer Transform, Opacity & Blend Inspector */}
                  {selectedRefLayer && (
                    <div className="space-y-2.5 rounded-md border border-[#192638] bg-[#080E18] p-2.5">
                      {/* Opacity Slider */}
                      <div className="space-y-1">
                        <div className="flex items-center justify-between text-[11px]">
                          <span className="text-[#C5D4E6]">Opacity</span>
                          <span className="font-mono tabular-nums text-[#5CE1F5]">
                            {Math.round(selectedRefLayer.opacity * 100)}%
                          </span>
                        </div>
                        <input
                          type="range"
                          min={0}
                          max={1}
                          step={0.01}
                          value={selectedRefLayer.opacity}
                          onChange={(e) =>
                            onUpdateReferenceLayer(selectedRefLayer.id, {
                              opacity: parseFloat(e.target.value),
                            })
                          }
                          className="studio-slider w-full"
                        />
                      </div>

                      {/* Scale Slider (Physical Height on Planet) */}
                      <div className="space-y-1">
                        <div className="flex items-center justify-between text-[11px]">
                          <span className="text-[#C5D4E6]">Scale (Height)</span>
                          <span className="font-mono tabular-nums text-[#9EB4CE]">
                            {formatScaleDistance(
                              selectedRefLayer.spanLatRad * 2 * config.radiusKm,
                            )}
                          </span>
                        </div>
                        <input
                          type="range"
                          min={0}
                          max={1}
                          step={0.003}
                          disabled={selectedRefLayer.locked}
                          value={refSpanToSlider(selectedRefLayer.spanLatRad)}
                          onChange={(e) =>
                            onUpdateReferenceLayer(selectedRefLayer.id, {
                              spanLatRad: sliderToRefSpan(parseFloat(e.target.value)),
                            })
                          }
                          className="studio-slider w-full disabled:opacity-40"
                        />
                      </div>

                      {/* Rotation Slider */}
                      <div className="space-y-1">
                        <div className="flex items-center justify-between text-[11px]">
                          <span className="text-[#C5D4E6]">Rotation</span>
                          <div className="flex items-center gap-1.5">
                            {Math.abs(selectedRefLayer.rotationDeg) > 0.1 && (
                              <button
                                type="button"
                                disabled={selectedRefLayer.locked}
                                onClick={() =>
                                  onUpdateReferenceLayer(selectedRefLayer.id, {
                                    rotationDeg: 0,
                                  })
                                }
                                title="Reset rotation to 0°"
                                className="text-[#7E96B4] hover:text-white disabled:opacity-35"
                              >
                                <RotateCcw className="h-3 w-3" />
                              </button>
                            )}
                            <span className="font-mono tabular-nums text-[#9EB4CE]">
                              {selectedRefLayer.rotationDeg.toFixed(0)}°
                            </span>
                          </div>
                        </div>
                        <input
                          type="range"
                          min={-180}
                          max={180}
                          step={1}
                          disabled={selectedRefLayer.locked}
                          value={selectedRefLayer.rotationDeg}
                          onChange={(e) =>
                            onUpdateReferenceLayer(selectedRefLayer.id, {
                              rotationDeg: parseFloat(e.target.value),
                            })
                          }
                          className="studio-slider w-full disabled:opacity-40"
                        />
                      </div>

                      {/* Blend Mode */}
                      <div className="space-y-1">
                        <span className="block text-[10px] font-medium uppercase tracking-wider text-[#6E84A1]">
                          Blend Mode
                        </span>
                        <div className="grid grid-cols-5 gap-0.5 rounded border border-[#192436] bg-[#060A12] p-0.5">
                          {REF_BLEND_MODES.map((bm) => {
                            const active = selectedRefLayer.blendMode === bm.id;
                            return (
                              <button
                                key={bm.id}
                                type="button"
                                onClick={() =>
                                  onUpdateReferenceLayer(selectedRefLayer.id, {
                                    blendMode: bm.id,
                                  })
                                }
                                className={`rounded py-1 text-[9.5px] font-medium transition-colors ${
                                  active
                                    ? 'bg-[#173242] text-[#66E3F6]'
                                    : 'text-[#849AB6] hover:bg-[#131E30] hover:text-white'
                                }`}
                              >
                                {bm.label}
                              </button>
                            );
                          })}
                        </div>
                      </div>

                      {/* Mapping Mode (Local Decal vs World Wrap) */}
                      <div className="grid grid-cols-2 gap-1 rounded border border-[#192436] bg-[#060A12] p-0.5">
                        <button
                          type="button"
                          onClick={() =>
                            onUpdateReferenceLayer(selectedRefLayer.id, {
                              mapping: 'decal',
                            })
                          }
                          className={`rounded py-1 text-[10px] font-medium transition-colors ${
                            selectedRefLayer.mapping === 'decal'
                              ? 'bg-[#173242] text-[#66E3F6]'
                              : 'text-[#849AB6] hover:text-white'
                          }`}
                        >
                          Local Decal
                        </button>
                        <button
                          type="button"
                          onClick={() =>
                            onUpdateReferenceLayer(selectedRefLayer.id, {
                              mapping: 'equirect',
                            })
                          }
                          className={`rounded py-1 text-[10px] font-medium transition-colors ${
                            selectedRefLayer.mapping === 'equirect'
                              ? 'bg-[#173242] text-[#66E3F6]'
                              : 'text-[#849AB6] hover:text-white'
                          }`}
                        >
                          World Wrap
                        </button>
                      </div>

                      {/* Quick Placement & Flip Actions */}
                      <div className="grid grid-cols-4 gap-1">
                        <button
                          type="button"
                          disabled={selectedRefLayer.locked}
                          onClick={() => onCenterReferenceHere(selectedRefLayer.id)}
                          title="Move & size layer to current view"
                          className="flex items-center justify-center gap-1 rounded border border-[#1D2B40] bg-[#0E1624] py-1 text-[10px] font-medium text-[#B8CAE0] transition-colors hover:border-[#22B8CF] hover:text-white disabled:opacity-35"
                        >
                          <Crosshair className="h-3 w-3" />
                          Here
                        </button>
                        <button
                          type="button"
                          disabled={selectedRefLayer.locked}
                          onClick={() => onFitReferenceWorld(selectedRefLayer.id)}
                          title="Stretch across entire planet (-90°..+90°)"
                          className="flex items-center justify-center gap-1 rounded border border-[#1D2B40] bg-[#0E1624] py-1 text-[10px] font-medium text-[#B8CAE0] transition-colors hover:border-[#22B8CF] hover:text-white disabled:opacity-35"
                        >
                          <Maximize2 className="h-3 w-3" />
                          World
                        </button>
                        <button
                          type="button"
                          disabled={selectedRefLayer.locked}
                          onClick={() =>
                            onUpdateReferenceLayer(selectedRefLayer.id, {
                              flipX: !selectedRefLayer.flipX,
                            })
                          }
                          title="Flip horizontally"
                          className={`flex items-center justify-center rounded border py-1 text-[10px] transition-colors disabled:opacity-35 ${
                            selectedRefLayer.flipX
                              ? 'border-[#22B8CF] bg-[#123242] text-[#66E3F6]'
                              : 'border-[#1D2B40] bg-[#0E1624] text-[#B8CAE0] hover:border-[#22B8CF] hover:text-white'
                          }`}
                        >
                          <FlipHorizontal2 className="h-3.5 w-3.5" />
                        </button>
                        <button
                          type="button"
                          disabled={selectedRefLayer.locked}
                          onClick={() =>
                            onUpdateReferenceLayer(selectedRefLayer.id, {
                              flipY: !selectedRefLayer.flipY,
                            })
                          }
                          title="Flip vertically"
                          className={`flex items-center justify-center rounded border py-1 text-[10px] transition-colors disabled:opacity-35 ${
                            selectedRefLayer.flipY
                              ? 'border-[#22B8CF] bg-[#123242] text-[#66E3F6]'
                              : 'border-[#1D2B40] bg-[#0E1624] text-[#B8CAE0] hover:border-[#22B8CF] hover:text-white'
                          }`}
                        >
                          <FlipVertical2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </div>
                  )}
                </>
              )}
            </div>
          )}
        </section>

        {/* Climate & Sea Level Accordion */}
        <section className="border-t border-[#182233] pt-3">
          <button
            type="button"
            onClick={() => setOpenClimate((o) => !o)}
            className="flex w-full items-center justify-between text-left"
          >
            <span className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-[#7A8FA9]">
              <Sliders className="h-3.5 w-3.5 text-[#22B8CF]" />
              Climate & Sea Level
            </span>
            {openClimate ? (
              <ChevronDown className="h-3.5 w-3.5 text-[#6E829E]" />
            ) : (
              <ChevronRight className="h-3.5 w-3.5 text-[#6E829E]" />
            )}
          </button>

          {openClimate && (
            <div className="mt-2.5 space-y-2.5">
              <div className="space-y-1">
                <div className="flex justify-between text-xs">
                  <span className="text-[#B4C4D8]">Sea Level</span>
                  <span className="font-mono tabular-nums text-[#22B8CF]">
                    {config.climate.seaLevelOffsetKm >= 0 ? '+' : ''}
                    {config.climate.seaLevelOffsetKm.toFixed(2)} km
                  </span>
                </div>
                <input
                  type="range"
                  min={-2.5}
                  max={2.5}
                  step={0.05}
                  value={config.climate.seaLevelOffsetKm}
                  onChange={(e) =>
                    onClimateChange({
                      seaLevelOffsetKm: parseFloat(e.target.value),
                    })
                  }
                  className="studio-slider w-full"
                />
              </div>

              <div className="space-y-1">
                <div className="flex justify-between text-xs">
                  <span className="text-[#B4C4D8]">Axial Tilt</span>
                  <span className="font-mono tabular-nums text-[#E6EDF7]">
                    {config.climate.axialTiltDeg.toFixed(1)}°
                  </span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={45}
                  step={0.5}
                  value={config.climate.axialTiltDeg}
                  onChange={(e) =>
                    onClimateChange({
                      axialTiltDeg: parseFloat(e.target.value),
                    })
                  }
                  className="studio-slider w-full"
                />
              </div>

              <div className="space-y-1">
                <div className="flex justify-between text-xs">
                  <span className="text-[#B4C4D8]">Solar Flux</span>
                  <span className="font-mono tabular-nums text-[#E6EDF7]">
                    {config.climate.solarFlux.toFixed(2)}×
                  </span>
                </div>
                <input
                  type="range"
                  min={0.65}
                  max={1.45}
                  step={0.02}
                  value={config.climate.solarFlux}
                  onChange={(e) =>
                    onClimateChange({
                      solarFlux: parseFloat(e.target.value),
                    })
                  }
                  className="studio-slider w-full"
                />
              </div>

              <div className="space-y-1">
                <div className="flex justify-between text-xs">
                  <span className="text-[#B4C4D8]">Greenhouse</span>
                  <span className="font-mono tabular-nums text-[#E6EDF7]">
                    {config.climate.greenhouse.toFixed(2)}×
                  </span>
                </div>
                <input
                  type="range"
                  min={0.5}
                  max={1.8}
                  step={0.02}
                  value={config.climate.greenhouse}
                  onChange={(e) =>
                    onClimateChange({
                      greenhouse: parseFloat(e.target.value),
                    })
                  }
                  className="studio-slider w-full"
                />
              </div>

              <div className="space-y-1">
                <div className="flex justify-between text-xs">
                  <span className="text-[#B4C4D8]">Moisture</span>
                  <span className="font-mono tabular-nums text-[#E6EDF7]">
                    {config.climate.moisture.toFixed(2)}×
                  </span>
                </div>
                <input
                  type="range"
                  min={0.3}
                  max={1.8}
                  step={0.02}
                  value={config.climate.moisture}
                  onChange={(e) =>
                    onClimateChange({
                      moisture: parseFloat(e.target.value),
                    })
                  }
                  className="studio-slider w-full"
                />
              </div>
            </div>
          )}
        </section>

        {/* Sculpted Edits & Hotspot Chains Accordion */}
        <section className="border-t border-[#182233] pt-3">
          <button
            type="button"
            onClick={() => setOpenBookmarks((o) => !o)}
            className="flex w-full items-center justify-between text-left"
          >
            <span className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-[#7A8FA9]">
              <Flame className="h-3.5 w-3.5 text-[#E59A3C]" />
              Edits & Hotspots
              {editBookmarks.length > 0 && (
                <span className="font-mono text-[#22B8CF]">
                  ({editBookmarks.length})
                </span>
              )}
            </span>
            {openBookmarks ? (
              <ChevronDown className="h-3.5 w-3.5 text-[#6E829E]" />
            ) : (
              <ChevronRight className="h-3.5 w-3.5 text-[#6E829E]" />
            )}
          </button>

          {openBookmarks && (
            <div className="mt-2.5 space-y-2">
              {edits.length > 0 && (
                <div className="flex items-center justify-between text-[11px]">
                  <span className="text-[#7F94B0]">
                    {editBookmarks.length} sculpted{' '}
                    {editBookmarks.length === 1 ? 'stroke' : 'strokes'}
                  </span>
                  <button
                    type="button"
                    onClick={onClearEdits}
                    className="text-[#D96B6B] hover:text-[#F08888]"
                  >
                    Clear All
                  </button>
                </div>
              )}

              <div className="max-h-40 space-y-1 overflow-y-auto pr-0.5">
                {editBookmarks.map((g) => (
                  <div
                    key={g.id}
                    className="flex items-center justify-between gap-2 rounded border border-[#1B273A] bg-[#0B111C] px-2 py-1 text-xs"
                  >
                    <span className="truncate text-[#DCE6F3]">
                      <span className="capitalize font-medium">
                        {g.label ?? formatEditKindLabel(g.kind)}
                      </span>
                      <span className="mx-1 text-[#495C76]">·</span>
                      <span className="font-mono text-[11px] text-[#22B8CF]">
                        {g.areaKm2
                          ? formatScaleArea(g.areaKm2)
                          : formatScaleDistance(g.radiusKm)}
                      </span>
                    </span>
                    <div className="flex items-center gap-1 shrink-0">
                      <button
                        type="button"
                        onClick={() =>
                          onFlyTo({
                            focusLat: g.latRad,
                            focusLon: g.lonRad,
                            altitudeKm: Math.max(0.35, g.radiusKm * 7.5),
                          })
                        }
                        className="rounded bg-[#16283B] px-1.5 py-0.5 text-[10px] font-medium text-[#70DCF0] hover:bg-[#1F3A52]"
                      >
                        Fly
                      </button>
                      <button
                        type="button"
                        onClick={() => onRemoveEditGroup(g.ids)}
                        className="p-0.5 text-[#7388A4] hover:text-[#EA7676]"
                        title="Delete edit"
                      >
                        <Trash2 className="h-3 w-3" />
                      </button>
                    </div>
                  </div>
                ))}

                {tectonicField.atolls.slice(0, 4).map((at, idx) => {
                  const { latRad, lonRad } = unitToLatLon(at.position);
                  const outerRadiusKm = at.outerRadiusRad * config.radiusKm;
                  return (
                    <div
                      key={at.id}
                      className="flex items-center justify-between gap-2 rounded border border-[#1B273A] bg-[#0B111C] px-2 py-1 text-xs"
                    >
                      <span className="text-[#4EE0D0] truncate text-[11px]">
                        {at.hasCentralPeak ? 'Barrier Reef' : 'Coral Atoll'} #{idx + 1} · {Math.max(4, Math.round(outerRadiusKm * 2))} km
                      </span>
                      <button
                        type="button"
                        onClick={() =>
                          onFlyTo({
                            focusLat: latRad,
                            focusLon: lonRad,
                            altitudeKm: Math.max(18, outerRadiusKm * 4.2),
                          })
                        }
                        className="rounded bg-[#16283B] px-1.5 py-0.5 text-[10px] font-medium text-[#70DCF0] hover:bg-[#1F3A52] shrink-0"
                      >
                        Inspect
                      </button>
                    </div>
                  );
                })}

                {tectonicField.hotspots.slice(0, 6).map((hs) => {
                  const { latRad, lonRad } = unitToLatLon(hs.plumeOrigin);
                  return (
                    <div
                      key={hs.id}
                      className="flex items-center justify-between gap-2 rounded border border-[#1B273A] bg-[#0B111C] px-2 py-1 text-xs"
                    >
                      <span className="text-[#E59A3C] truncate text-[11px]">
                        {hs.name} ({hs.islands.length})
                      </span>
                      <button
                        type="button"
                        onClick={() =>
                          onFlyTo({
                            focusLat: latRad,
                            focusLon: lonRad,
                            altitudeKm: 1100,
                          })
                        }
                        className="rounded bg-[#16283B] px-1.5 py-0.5 text-[10px] font-medium text-[#70DCF0] hover:bg-[#1F3A52] shrink-0"
                      >
                        Inspect
                      </button>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </section>

        {/* Export Accordion */}
        <section className="border-t border-[#182233] pt-3 pb-2">
          <button
            type="button"
            onClick={() => setOpenExport((o) => !o)}
            className="flex w-full items-center justify-between text-left"
          >
            <span className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-[#7A8FA9]">
              <Download className="h-3.5 w-3.5 text-[#22B8CF]" />
              Export Map & Data
            </span>
            {openExport ? (
              <ChevronDown className="h-3.5 w-3.5 text-[#6E829E]" />
            ) : (
              <ChevronRight className="h-3.5 w-3.5 text-[#6E829E]" />
            )}
          </button>

          {openExport && (
            <div className="mt-2.5 flex flex-col gap-1.5">
              <button
                type="button"
                onClick={() => onExportPng('atlas')}
                className="flex items-center justify-center gap-1.5 rounded-md border border-[#24354C] bg-[#131D2D] px-3 py-1.5 text-xs font-medium text-[#D2DFEE] transition-colors hover:border-[#22B8CF] hover:text-white"
              >
                <Download className="h-3.5 w-3.5 text-[#22B8CF]" />
                Export 4K Atlas PNG
              </button>
              <button
                type="button"
                onClick={() => onExportPng('heightmap')}
                className="flex items-center justify-center gap-1.5 rounded-md border border-[#24354C] bg-[#131D2D] px-3 py-1.5 text-xs font-medium text-[#D2DFEE] transition-colors hover:border-[#22B8CF] hover:text-white"
              >
                <Download className="h-3.5 w-3.5 text-[#22B8CF]" />
                Export Heightmap PNG
              </button>
              <button
                type="button"
                onClick={onExportJson}
                className="flex items-center justify-center gap-1.5 rounded-md border border-[#24354C] bg-[#131D2D] px-3 py-1.5 text-xs font-medium text-[#D2DFEE] transition-colors hover:border-[#22B8CF] hover:text-white"
              >
                <Download className="h-3.5 w-3.5 text-[#22B8CF]" />
                Export World JSON
              </button>
            </div>
          )}
        </section>
      </div>
    </aside>
  );
};
