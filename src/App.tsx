import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowLeft,
  Check,
  CircleDot,
  Compass,
  Crosshair,
  Droplets,
  Equal,
  Flame,
  GitBranch,
  Lock,
  Mountain,
  Move,
  PanelLeftOpen,
  RefreshCw,
  RotateCcw,
  Sparkles,
  Trees,
  Undo2,
  Unlock,
  Waves,
  X,
} from 'lucide-react';
import { CityInspectorCard } from './components/CityInspectorCard';
import { EditorSidebar } from './components/EditorSidebar';
import { FormationStudio } from './components/FormationStudio';
import { MainMenu } from './components/MainMenu';
import { MeasureProfileCard } from './components/MeasureProfileCard';
import {
  PlanetViewport,
  type PlanetViewportHandle,
} from './components/PlanetViewport';
import { PlanetLoadingScreen } from './components/PlanetLoadingScreen';
import { TectonicSimPhase } from './components/TectonicSimPhase';
import {
  autoPopulateWorld,
  buildHabitabilityField,
  computeUrbanRadiusKm,
  createDefaultCivilizationState,
  createManualSettlement,
  findNearestHarborAnchor,
  recalibrateEraCivilization,
  routeCivilizationNetworks,
} from './engine/civilization';
import { createDefaultPlanetConfig } from './engine/geophysics';
import {
  altitudeToFlatZoomRad,
  computePolygonMeta,
  computeScaleBar,
  formatScaleArea,
  formatScaleDistance,
  MAX_GPU_POLY_VERTS,
  simplifySphericalPolygon,
  sphericalPolygonAreaKm2,
} from './engine/mathSphere';
import {
  generateLassoFeature,
  LASSO_GENERATE_PRESETS,
} from './engine/lassoGenerator';
import { createReferenceLayerFromFile } from './engine/referenceLayers';
import {
  deleteWorldProject,
  loadAllWorlds,
  saveWorldProject,
} from './engine/storage';
import {
  evaluateSurfaceAtPoint,
  recomputeOceanCurrentsWithEdits,
  unitToLatLon,
} from './engine/tectonics';
import { useTectonicWorker } from './engine/useTectonicWorker';
import type {
  BrushSettings,
  CameraViewState,
  CivilizationEra,
  CivilizationState,
  ClimateConfig,
  EditTool,
  LassoGeneratePreset,
  MapLayerMode,
  MapStylePreset,
  MeasurePoint,
  OverlayToggles,
  PlanetConfig,
  ProjectionMode,
  ReferenceLayer,
  SavedPlanetProject,
  Settlement,
  SurfaceProbe,
  TerrainEditOp,
  Vec3,
} from './types/planet';

type AppStage = 'menu' | 'create' | 'simulate' | 'editor';

const FOV_TAN_HALF = Math.tan(((46 * Math.PI) / 180) * 0.5);

function createStarterWorlds(): SavedPlanetProject[] {
  const now = Date.now();
  const aurelia = createDefaultPlanetConfig({
    id: 'world_aurelia_default',
    name: 'Aurelia',
    archetype: 'terrestrial',
    seed: 4829173,
    plateCount: 16,
    continentalCrustFrac: 0.35,
    oceanCoverage: 0.68,
    hotspotCount: 6,
    tectonicAgeMa: 115,
    notes:
      'Balanced terrestrial world with convergent alpine cordilleras, curved oceanic island arcs, and mantle plume volcanic chains.',
  });

  const pelagia = createDefaultPlanetConfig({
    id: 'world_pelagia_default',
    name: 'Pelagia Prime',
    archetype: 'ocean-archipelago',
    radiusKm: 6850,
    coreMassFraction: 0.28,
    internalHeat: 1.3,
    plateCount: 19,
    continentalCrustFrac: 0.16,
    oceanCoverage: 0.85,
    hotspotCount: 10,
    tectonicAgeMa: 95,
    seed: 7391204,
    notes:
      'Oceanic archipelago world shaped by deep subduction trenches, island arcs, and sweeping hotspot atoll chains.',
  });

  return [
    { config: aurelia, edits: [], createdAt: now, updatedAt: now },
    { config: pelagia, edits: [], createdAt: now - 1000, updatedAt: now - 1000 },
  ];
}

export default function App() {
  const [stage, setStage] = useState<AppStage>('menu');
  const [worlds, setWorlds] = useState<SavedPlanetProject[]>(() =>
    createStarterWorlds(),
  );
  const [config, setConfig] = useState<PlanetConfig>(() => worlds[0].config);
  const [edits, setEdits] = useState<TerrainEditOp[]>([]);
  const [civilization, setCivilization] = useState<CivilizationState>(() =>
    createDefaultCivilizationState(),
  );
  const [referenceLayers, setReferenceLayers] = useState<ReferenceLayer[]>([]);
  const [selectedReferenceId, setSelectedReferenceId] = useState<string | null>(null);
  const [selectedCityId, setSelectedCityId] = useState<string | null>(null);
  const [cityNotice, setCityNotice] = useState<string | null>(null);
  const civSeedSaltRef = useRef(0);
  const [undoStack, setUndoStack] = useState<TerrainEditOp[][]>([]);
  const [redoStack, setRedoStack] = useState<TerrainEditOp[][]>([]);
  const [dirty, setDirty] = useState(false);
  const [savedNotice, setSavedNotice] = useState(false);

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
    plateBoundaries: false,
    hotspots: true,
    hillshade: true,
    rivers: true,
    settlements: true,
    roads: true,
    shipping: true,
    autoSpin: false,
  });

  const [activeTool, setActiveTool] = useState<EditTool>('orbit');
  const [brush, setBrush] = useState<BrushSettings>({
    radiusKm: 280,
    strength: 0.45,
    roughness: 0.55,
    autoScaleWithZoom: true,
  });

  const [cameraState, setCameraState] = useState<CameraViewState>({
    focusLat: 0.22,
    focusLon: 0.52,
    altitudeKm: 13500,
  });
  const [probe, setProbe] = useState<SurfaceProbe | null>(null);
  const [measurePoints, setMeasurePoints] = useState<MeasurePoint[]>([]);
  const [measureClosed, setMeasureClosed] = useState(false);
  const [selectionPoints, setSelectionPoints] = useState<Vec3[]>([]);
  const [selectionClosed, setSelectionClosed] = useState(false);
  const [generateMenuOpen, setGenerateMenuOpen] = useState(false);
  const [generatedPreview, setGeneratedPreview] = useState<{
    groupId: string;
    preset: LassoGeneratePreset;
    label: string;
    seed: number;
    baseEdits: TerrainEditOp[];
  } | null>(null);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [viewportHeight, setViewportHeight] = useState(() =>
    typeof window !== 'undefined' ? window.innerHeight - 54 : 800,
  );

  const viewportRef = useRef<PlanetViewportHandle | null>(null);

  // Hydrate saved worlds on mount
  useEffect(() => {
    let active = true;
    loadAllWorlds().then((stored) => {
      if (!active) return;
      if (stored.length > 0) {
        setWorlds(stored);
        setConfig(stored[0].config);
        setEdits(stored[0].edits);
        setCivilization(stored[0].civilization ?? createDefaultCivilizationState());
      } else {
        const starters = createStarterWorlds();
        setWorlds(starters);
        starters.forEach((s) => {
          void saveWorldProject(s);
        });
      }
    });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    const onResize = () =>
      setViewportHeight(Math.max(300, window.innerHeight - 54));
    window.addEventListener('resize', onResize);
    return () => window.removeEventListener('resize', onResize);
  }, []);

  // Build full-resolution editor planet (tectonics, ocean currents, rivers, atolls) off-thread
  const {
    field: baseTectonicField,
    progressPct: editorProgressPct,
    progressLabel: editorProgressLabel,
  } = useTectonicWorker(stage === 'editor' ? config : null, false);

  // Dynamically re-solve ocean currents whenever landmasses are sculpted/removed or sea level shifts
  const [dynamicCurrentsData, setDynamicCurrentsData] = useState<Float32Array | null>(null);
  useEffect(() => {
    if (stage !== 'editor' || !baseTectonicField) {
      setDynamicCurrentsData(null);
      return;
    }
    const seaOff = config.climate.seaLevelOffsetKm;
    if (edits.length === 0 && Math.abs(seaOff) < 1e-4) {
      setDynamicCurrentsData(null);
      return;
    }
    const timer = window.setTimeout(() => {
      const updated = recomputeOceanCurrentsWithEdits(config, baseTectonicField, edits);
      setDynamicCurrentsData(updated);
    }, 110);
    return () => window.clearTimeout(timer);
  }, [stage, baseTectonicField, edits, config]);

  const tectonicField = useMemo(() => {
    if (!baseTectonicField) return null;
    if (!dynamicCurrentsData) return baseTectonicField;
    return {
      ...baseTectonicField,
      currentsData: dynamicCurrentsData,
    };
  }, [baseTectonicField, dynamicCurrentsData]);

  // Compute geography-driven Habitability & Ocean Navigation field for settlements, roads & sea lanes
  const habitabilityField = useMemo(() => {
    if (stage !== 'editor' || !tectonicField) return null;
    return buildHabitabilityField(config, tectonicField, edits);
  }, [stage, config, tectonicField, edits]);

  const handleSaveWorld = useCallback(async () => {
    const existing = worlds.find((w) => w.config.id === config.id);
    const project: SavedPlanetProject = {
      config,
      edits,
      civilization,
      referenceLayers,
      createdAt: existing?.createdAt ?? Date.now(),
      updatedAt: Date.now(),
    };
    await saveWorldProject(project);
    setWorlds((prev) => [
      project,
      ...prev.filter((w) => w.config.id !== config.id),
    ]);
    setDirty(false);
    setSavedNotice(true);
    window.setTimeout(() => setSavedNotice(false), 1800);
  }, [config, edits, civilization, referenceLayers, worlds]);

  const handleAddEdits = useCallback(
    (ops: TerrainEditOp[], isContinuation: boolean) => {
      setEdits((prev) => {
        if (!isContinuation) {
          setUndoStack((u) => [...u.slice(-39), prev]);
          setRedoStack([]);
        }
        return [...prev, ...ops];
      });
      setDirty(true);
    },
    [],
  );

  const handleUndo = useCallback(() => {
    setGeneratedPreview(null);
    setUndoStack((stack) => {
      if (stack.length === 0) return stack;
      const previous = stack[stack.length - 1];
      setEdits((current) => {
        setRedoStack((r) => [...r, current]);
        return previous;
      });
      setDirty(true);
      return stack.slice(0, -1);
    });
  }, []);

  const handleRedo = useCallback(() => {
    setGeneratedPreview(null);
    setRedoStack((stack) => {
      if (stack.length === 0) return stack;
      const next = stack[stack.length - 1];
      setEdits((current) => {
        setUndoStack((u) => [...u, current]);
        return next;
      });
      setDirty(true);
      return stack.slice(0, -1);
    });
  }, []);

  const handleClearEdits = useCallback(() => {
    setUndoStack((u) => [...u.slice(-39), edits]);
    setRedoStack([]);
    setEdits([]);
    setDirty(true);
  }, [edits]);

  const handleRemoveEditGroup = useCallback(
    (ids: string[]) => {
      const idSet = new Set(ids);
      setUndoStack((u) => [...u.slice(-39), edits]);
      setRedoStack([]);
      setEdits((prev) => prev.filter((op) => !idSet.has(op.id)));
      setDirty(true);
    },
    [edits],
  );

  const handleBrushChange = useCallback((patch: Partial<BrushSettings>) => {
    setBrush((prev) => ({ ...prev, ...patch }));
  }, []);

  const handleBrushAutoScale = useCallback((newRadiusKm: number) => {
    setBrush((prev) =>
      prev.autoScaleWithZoom ? { ...prev, radiusKm: newRadiusKm } : prev,
    );
  }, []);

  const handleClimateChange = useCallback((patch: Partial<ClimateConfig>) => {
    setConfig((prev) => ({
      ...prev,
      climate: { ...prev.climate, ...patch },
    }));
    setDirty(true);
  }, []);

  const handleOverlayToggle = useCallback((key: keyof OverlayToggles) => {
    setOverlays((prev) => ({ ...prev, [key]: !prev[key] }));
  }, []);

  const handleMapStyleChange = useCallback((style: MapStylePreset) => {
    setConfig((prev) => ({ ...prev, mapStyle: style }));
    setOverlays((prev) => (prev.atlas ? { ...prev, atlas: false } : prev));
    setDirty(true);
  }, []);

  const handleMeasureClick = useCallback(
    (pt: MeasurePoint) => {
      if (measureClosed) {
        setMeasureClosed(false);
        setMeasurePoints([pt]);
      } else {
        setMeasurePoints((prev) => [...prev, pt]);
      }
    },
    [measureClosed],
  );

  const handleMeasureClose = useCallback(() => {
    setMeasurePoints((prev) => {
      if (prev.length >= 3) setMeasureClosed(true);
      return prev;
    });
  }, []);

  const handleMeasureUndoPoint = useCallback(() => {
    setMeasurePoints((prev) => {
      const next = prev.slice(0, -1);
      if (next.length < 3) setMeasureClosed(false);
      return next;
    });
  }, []);

  const handleSelectionChange = useCallback((pts: Vec3[], closed: boolean) => {
    setSelectionPoints(pts);
    setSelectionClosed(closed && pts.length >= 3);
    setGeneratedPreview(null);
    if (!(closed && pts.length >= 3)) {
      setGenerateMenuOpen(false);
    }
  }, []);

  const handleGenerateSelection = useCallback(
    (preset: LassoGeneratePreset) => {
      if (selectionPoints.length < 3 || !tectonicField) return;
      const baseEdits = generatedPreview ? generatedPreview.baseEdits : edits;
      const nextSeed = Math.floor(1 + Math.random() * 999999);
      const result = generateLassoFeature({
        preset,
        selectionPoints,
        config,
        tectonicField,
        existingEdits: baseEdits,
        strength: brush.strength,
        roughness: brush.roughness,
        seed: nextSeed,
      });
      if (result.ops.length === 0) return;

      if (!generatedPreview) {
        setUndoStack((prev) => [...prev.slice(-39), baseEdits]);
        setRedoStack([]);
      }
      setEdits([...baseEdits, ...result.ops]);
      setDirty(true);
      setGeneratedPreview({
        groupId: result.groupId,
        preset,
        label: result.label,
        seed: nextSeed,
        baseEdits,
      });
      setGenerateMenuOpen(false);
    },
    [
      selectionPoints,
      tectonicField,
      generatedPreview,
      edits,
      config,
      brush.strength,
      brush.roughness,
    ],
  );

  const handleRevertGeneratedPreview = useCallback(() => {
    if (!generatedPreview) return;
    setEdits(generatedPreview.baseEdits);
    setUndoStack((prev) =>
      prev.length > 0 && prev[prev.length - 1] === generatedPreview.baseEdits
        ? prev.slice(0, -1)
        : prev,
    );
    setGeneratedPreview(null);
    setGenerateMenuOpen(true);
  }, [generatedPreview]);

  const handleCommitGeneratedPreview = useCallback(() => {
    setGeneratedPreview(null);
    setGenerateMenuOpen(false);
    setSelectionPoints([]);
    setSelectionClosed(false);
  }, []);

  const handleApplySelection = useCallback(
    (kind: 'poly_land' | 'poly_sea' | 'poly_mountain' | 'poly_flatten') => {
      if (selectionPoints.length < 3 || !tectonicField) return;
      const simplified = simplifySphericalPolygon(selectionPoints, MAX_GPU_POLY_VERTS);
      if (simplified.length < 3) return;

      const baseEdits = generatedPreview ? generatedPreview.baseEdits : edits;
      const meta = computePolygonMeta(simplified);
      const areaKm2 = sphericalPolygonAreaKm2(simplified, config.radiusKm);
      const radiusKm = Math.max(0.002, meta.boundRad * config.radiusKm);
      const edgeSoftnessRad = Math.max(
        1e-7,
        Math.min(meta.boundRad * 0.14, Math.max(meta.boundRad * 0.06, 1e-6)),
      );

      let strength = Math.max(0.28, brush.strength * 0.85);
      if (kind === 'poly_sea') {
        strength = Math.max(0.32, brush.strength * 0.90);
      } else if (kind === 'poly_mountain') {
        strength = Math.max(0.38, brush.strength * 0.92);
      } else if (kind === 'poly_flatten') {
        const probeCenter = evaluateSurfaceAtPoint(
          meta.center,
          config,
          tectonicField,
          baseEdits,
        );
        strength =
          (probeCenter.elevationKm + config.climate.seaLevelOffsetKm) /
          Math.max(1, tectonicField.maxReliefKm);
      }

      const op: TerrainEditOp = {
        id: `poly_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
        kind,
        p0: { ...meta.center },
        p1: { ...meta.center },
        radiusRad: meta.boundRad,
        radiusKm,
        strength,
        roughness: brush.roughness,
        seed: (Math.random() * 1000) | 0,
        polygon: simplified,
        polyCenter: meta.center,
        polyBoundRad: meta.boundRad,
        edgeSoftnessRad,
        areaKm2,
        createdAt: Date.now(),
      };

      if (generatedPreview) {
        setEdits([...baseEdits, op]);
        setDirty(true);
      } else {
        handleAddEdits([op], false);
      }
      setGeneratedPreview(null);
      setGenerateMenuOpen(false);
      setSelectionPoints([]);
      setSelectionClosed(false);
    },
    [
      selectionPoints,
      tectonicField,
      generatedPreview,
      config,
      brush.strength,
      brush.roughness,
      edits,
      handleAddEdits,
    ],
  );

  const handleFlyTo = useCallback((target: Partial<CameraViewState>) => {
    viewportRef.current?.flyTo(target);
  }, []);

  // Civilization, Settlement, Road & Shipping Handlers
  const flashCityNotice = useCallback((msg: string) => {
    setCityNotice(msg);
    window.setTimeout(() => {
      setCityNotice((cur) => (cur === msg ? null : cur));
    }, 2400);
  }, []);

  const handleAutoPopulate = useCallback(() => {
    if (!tectonicField || !habitabilityField) return;
    civSeedSaltRef.current += 1;
    const manualCities = civilization.settlements.filter((s) => s.foundedMode === 'manual');
    const next = autoPopulateWorld(
      config,
      tectonicField,
      edits,
      habitabilityField,
      civilization.era,
      civilization.density,
      manualCities,
      civSeedSaltRef.current,
    );
    next.autoReroute = civilization.autoReroute;
    setCivilization(next);
    setSelectedCityId(null);
    setOverlays((prev) => ({
      ...prev,
      settlements: true,
      roads: true,
      shipping: true,
    }));
    setDirty(true);
  }, [
    tectonicField,
    habitabilityField,
    civilization.settlements,
    civilization.era,
    civilization.density,
    civilization.autoReroute,
    config,
    edits,
  ]);

  const handleRerouteNetworks = useCallback(() => {
    if (!tectonicField || !habitabilityField) return;
    setCivilization((prev) => {
      if (prev.settlements.length < 2) return prev;
      const { roads, shippingRoutes } = routeCivilizationNetworks(
        prev.settlements,
        prev.era,
        config,
        tectonicField,
        habitabilityField,
        edits,
      );
      return { ...prev, roads, shippingRoutes };
    });
    setDirty(true);
  }, [tectonicField, habitabilityField, config, edits]);

  const handleEraChange = useCallback(
    (nextEra: CivilizationEra) => {
      if (!tectonicField || !habitabilityField) {
        setCivilization((prev) => ({ ...prev, era: nextEra }));
        setDirty(true);
        return;
      }
      setCivilization((prev) => {
        if (prev.era === nextEra) return prev;
        if (prev.settlements.length === 0) return { ...prev, era: nextEra };
        return recalibrateEraCivilization(
          prev,
          nextEra,
          config,
          tectonicField,
          habitabilityField,
          edits,
        );
      });
      setDirty(true);
    },
    [tectonicField, habitabilityField, config, edits],
  );

  const handleDensityChange = useCallback((density: number) => {
    setCivilization((prev) => ({ ...prev, density }));
    setDirty(true);
  }, []);

  const handleToggleAutoReroute = useCallback((enabled: boolean) => {
    setCivilization((prev) => ({ ...prev, autoReroute: enabled }));
    setDirty(true);
  }, []);

  const handleClearCivilization = useCallback(() => {
    setCivilization((prev) => ({
      ...prev,
      settlements: [],
      roads: [],
      shippingRoutes: [],
    }));
    setSelectedCityId(null);
    setDirty(true);
  }, []);

  const handlePlaceCity = useCallback(
    (unitPos: Vec3, overrideElevKm?: number) => {
      if (!tectonicField || !habitabilityField) return;
      const created = createManualSettlement(
        unitPos,
        civilization.era,
        config,
        tectonicField,
        edits,
        habitabilityField,
        civilization.settlements,
        overrideElevKm,
      );
      if (!created) {
        flashCityNotice('Click land above sea level to found a settlement');
        return;
      }
      setCivilization((prev) => {
        const nextSettlements = [...prev.settlements, created];
        if (prev.autoReroute && nextSettlements.length >= 2) {
          const { roads, shippingRoutes } = routeCivilizationNetworks(
            nextSettlements,
            prev.era,
            config,
            tectonicField,
            habitabilityField,
            edits,
          );
          return {
            ...prev,
            settlements: nextSettlements,
            roads,
            shippingRoutes,
          };
        }
        return { ...prev, settlements: nextSettlements };
      });
      setSelectedCityId(created.id);
      setOverlays((prev) => (prev.settlements ? prev : { ...prev, settlements: true }));
      setDirty(true);
    },
    [
      tectonicField,
      habitabilityField,
      civilization.era,
      civilization.settlements,
      config,
      edits,
      flashCityNotice,
    ],
  );

  const handleUpdateCity = useCallback(
    (
      cityId: string,
      patch: Partial<Pick<Settlement, 'name' | 'tier' | 'population' | 'isPort'>>,
    ) => {
      setCivilization((prev) => {
        let shouldReroute = false;
        const nextSettlements = prev.settlements.map((s) => {
          if (s.id !== cityId) return s;
          const nextTier = patch.tier ?? s.tier;
          const nextPop = patch.population ?? s.population;
          let nextIsPort = patch.isPort ?? s.isPort;
          let nextHarborPos = s.harborPos;

          if (patch.isPort !== undefined && patch.isPort !== s.isPort) {
            shouldReroute = true;
            if (nextIsPort && !nextHarborPos && tectonicField && habitabilityField) {
              const anchor = findNearestHarborAnchor(
                s.position,
                config,
                tectonicField,
                edits,
                habitabilityField,
                true,
              );
              if (anchor) {
                nextHarborPos = anchor.harborPos;
              } else {
                nextIsPort = false;
              }
            } else if (!nextIsPort) {
              nextHarborPos = undefined;
            }
          }
          if (patch.tier !== undefined && patch.tier !== s.tier) {
            shouldReroute = true;
          }

          return {
            ...s,
            name: patch.name !== undefined ? patch.name : s.name,
            tier: nextTier,
            population: nextPop,
            isPort: nextIsPort,
            harborPos: nextHarborPos,
            urbanRadiusKm: computeUrbanRadiusKm(nextPop, nextTier, prev.era),
          };
        });

        if (shouldReroute && prev.autoReroute && tectonicField && habitabilityField) {
          const { roads, shippingRoutes } = routeCivilizationNetworks(
            nextSettlements,
            prev.era,
            config,
            tectonicField,
            habitabilityField,
            edits,
          );
          return { ...prev, settlements: nextSettlements, roads, shippingRoutes };
        }
        return { ...prev, settlements: nextSettlements };
      });
      setDirty(true);
    },
    [tectonicField, habitabilityField, config, edits],
  );

  const handleDeleteCity = useCallback(
    (cityId: string) => {
      setCivilization((prev) => {
        const nextSettlements = prev.settlements.filter((s) => s.id !== cityId);
        if (prev.autoReroute && tectonicField && habitabilityField) {
          const { roads, shippingRoutes } =
            nextSettlements.length >= 2
              ? routeCivilizationNetworks(
                  nextSettlements,
                  prev.era,
                  config,
                  tectonicField,
                  habitabilityField,
                  edits,
                )
              : { roads: [], shippingRoutes: [] };
          return { ...prev, settlements: nextSettlements, roads, shippingRoutes };
        }
        return {
          ...prev,
          settlements: nextSettlements,
          roads: prev.roads.filter((r) => r.fromId !== cityId && r.toId !== cityId),
          shippingRoutes: prev.shippingRoutes.filter(
            (sr) => sr.fromId !== cityId && sr.toId !== cityId,
          ),
        };
      });
      setSelectedCityId((cur) => (cur === cityId ? null : cur));
      setDirty(true);
    },
    [tectonicField, habitabilityField, config, edits],
  );

  const handleFocusDirectoryCity = useCallback(
    (city: Settlement) => {
      setSelectedCityId(city.id);
      const { latRad, lonRad } = unitToLatLon(city.position);
      handleFlyTo({
        focusLat: latRad,
        focusLon: lonRad,
        altitudeKm: Math.min(cameraState.altitudeKm, 2200),
      });
    },
    [cameraState.altitudeKm, handleFlyTo],
  );

  const handleFlyToCityLocal = useCallback(
    (city: Settlement) => {
      const { latRad, lonRad } = unitToLatLon(city.position);
      handleFlyTo({
        focusLat: latRad,
        focusLon: lonRad,
        altitudeKm: Math.max(2.4, Math.min(18, city.urbanRadiusKm * 3.8)),
      });
    },
    [handleFlyTo],
  );

  // Reference Layer Handlers (Import, Transform, Opacity, Reorder, Center & Fit World)
  const handleImportReferenceFile = useCallback(
    async (file: File | Blob, fallbackName?: string) => {
      if (!file.type.startsWith('image/')) {
        flashCityNotice('Please select an image file (PNG, JPG, WebP, SVG)');
        return;
      }
      try {
        const layer = await createReferenceLayerFromFile(
          file,
          cameraState,
          config,
          projection,
          FOV_TAN_HALF,
          fallbackName,
        );
        setReferenceLayers((prev) => [...prev, layer]);
        setSelectedReferenceId(layer.id);
        setActiveTool('reference');
        setDirty(true);
      } catch {
        flashCityNotice('Could not read reference image file');
      }
    },
    [cameraState, config, projection, flashCityNotice],
  );

  const handleUpdateReferenceLayer = useCallback(
    (id: string, patch: Partial<ReferenceLayer>) => {
      setReferenceLayers((prev) =>
        prev.map((l) => (l.id === id ? { ...l, ...patch } : l)),
      );
      setDirty(true);
    },
    [],
  );

  const handleDeleteReferenceLayer = useCallback((id: string) => {
    setReferenceLayers((prev) => {
      const next = prev.filter((l) => l.id !== id);
      if (next.length === 0) {
        setActiveTool((cur) => (cur === 'reference' ? 'orbit' : cur));
      }
      return next;
    });
    setSelectedReferenceId((cur) => (cur === id ? null : cur));
    setDirty(true);
  }, []);

  const handleReorderReferenceLayer = useCallback(
    (id: string, direction: 'up' | 'down') => {
      setReferenceLayers((prev) => {
        const idx = prev.findIndex((l) => l.id === id);
        if (idx < 0) return prev;
        const targetIdx = direction === 'up' ? idx + 1 : idx - 1;
        if (targetIdx < 0 || targetIdx >= prev.length) return prev;
        const next = [...prev];
        const [item] = next.splice(idx, 1);
        next.splice(targetIdx, 0, item);
        return next;
      });
      setDirty(true);
    },
    [],
  );

  const handleCenterReferenceHere = useCallback(
    (id: string) => {
      const viewHalfLatRad =
        projection === 'flat2d'
          ? altitudeToFlatZoomRad(cameraState.altitudeKm, config.radiusKm)
          : Math.min(
              Math.PI * 0.45,
              (cameraState.altitudeKm / Math.max(1, config.radiusKm)) * FOV_TAN_HALF,
            );
      const nextSpan = Math.max(0.00025, Math.min(Math.PI * 0.44, viewHalfLatRad * 0.62));
      setReferenceLayers((prev) =>
        prev.map((l) =>
          l.id === id
            ? {
                ...l,
                centerLat: cameraState.focusLat,
                centerLon: cameraState.focusLon,
                spanLatRad: nextSpan,
                visible: true,
              }
            : l,
        ),
      );
      setDirty(true);
    },
    [cameraState, config.radiusKm, projection],
  );

  const handleFitReferenceWorld = useCallback((id: string) => {
    setReferenceLayers((prev) =>
      prev.map((l) =>
        l.id === id
          ? {
              ...l,
              centerLat: 0,
              centerLon: 0,
              spanLatRad: Math.PI * 0.5,
              rotationDeg: 0,
              mapping: 'equirect',
              visible: true,
            }
          : l,
      ),
    );
    setDirty(true);
  }, []);

  const handleExportJson = useCallback(() => {
    const payload: SavedPlanetProject = {
      config,
      edits,
      civilization,
      referenceLayers,
      createdAt: Date.now(),
      updatedAt: Date.now(),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    const slug =
      config.name.toLowerCase().replace(/[^a-z0-9]+/g, '-') || 'world';
    link.download = `${slug}_tectona_world.json`;
    link.href = url;
    link.click();
    URL.revokeObjectURL(url);
  }, [config, edits, civilization, referenceLayers]);

  // Stage Navigation Handlers
  const handleStartNewPlanet = useCallback(() => {
    const fresh = createDefaultPlanetConfig({
      name: `Planet #${worlds.length + 1}`,
      seed: Math.floor(1000000 + Math.random() * 8999999),
      tectonicAgeMa: 0,
    });
    setConfig(fresh);
    setEdits([]);
    setCivilization(createDefaultCivilizationState());
    setReferenceLayers([]);
    setSelectedReferenceId(null);
    setSelectedCityId(null);
    setUndoStack([]);
    setRedoStack([]);
    setStage('create');
  }, [worlds.length]);

  const handleLaunchSimulation = useCallback((draftConfig: PlanetConfig) => {
    setConfig(draftConfig);
    setStage('simulate');
  }, []);

  const handleFreezeEpochAndEdit = useCallback(
    async (frozenConfig: PlanetConfig) => {
      const existing = worlds.find((w) => w.config.id === frozenConfig.id);
      const sameStructure =
        existing &&
        existing.config.seed === frozenConfig.seed &&
        existing.config.plateCount === frozenConfig.plateCount &&
        existing.config.tectonicAgeMa === frozenConfig.tectonicAgeMa;
      const nextEdits = sameStructure ? existing.edits : [];
      const nextCiv = sameStructure
        ? (existing.civilization ?? createDefaultCivilizationState())
        : createDefaultCivilizationState();
      const nextRefs = existing?.referenceLayers ?? [];

      const project: SavedPlanetProject = {
        config: frozenConfig,
        edits: nextEdits,
        civilization: nextCiv,
        referenceLayers: nextRefs,
        createdAt: existing?.createdAt ?? Date.now(),
        updatedAt: Date.now(),
      };
      await saveWorldProject(project);
      setWorlds((prev) => [
        project,
        ...prev.filter((w) => w.config.id !== frozenConfig.id),
      ]);
      setConfig(frozenConfig);
      setEdits(nextEdits);
      setCivilization(nextCiv);
      setReferenceLayers(nextRefs);
      setSelectedReferenceId(nextRefs.length > 0 ? nextRefs[nextRefs.length - 1].id : null);
      setSelectedCityId(null);
      setUndoStack([]);
      setRedoStack([]);
      setMeasurePoints([]);
      setMeasureClosed(false);
      setSelectionPoints([]);
      setSelectionClosed(false);
      setActiveTool('orbit');
      setDirty(false);
      setCameraState({
        focusLat: 0.2,
        focusLon: 0.45,
        altitudeKm: frozenConfig.radiusKm * 2.12,
      });
      setStage('editor');
    },
    [worlds],
  );

  const handleExploreGlobe = useCallback((project: SavedPlanetProject) => {
    const nextRefs = project.referenceLayers ?? [];
    setConfig(project.config);
    setEdits(project.edits);
    setCivilization(project.civilization ?? createDefaultCivilizationState());
    setReferenceLayers(nextRefs);
    setSelectedReferenceId(nextRefs.length > 0 ? nextRefs[nextRefs.length - 1].id : null);
    setSelectedCityId(null);
    setUndoStack([]);
    setRedoStack([]);
    setMeasurePoints([]);
    setMeasureClosed(false);
    setSelectionPoints([]);
    setSelectionClosed(false);
    setActiveTool('orbit');
    setDirty(false);
    setCameraState({
      focusLat: 0.2,
      focusLon: 0.45,
      altitudeKm: project.config.radiusKm * 2.12,
    });
    setStage('editor');
  }, []);

  const handleOpenSimulation = useCallback((project: SavedPlanetProject) => {
    setConfig(project.config);
    setEdits(project.edits);
    setCivilization(project.civilization ?? createDefaultCivilizationState());
    setReferenceLayers(project.referenceLayers ?? []);
    setSelectedReferenceId(null);
    setSelectedCityId(null);
    setStage('simulate');
  }, []);

  const handleDuplicateWorld = useCallback(
    async (project: SavedPlanetProject) => {
      const copy: SavedPlanetProject = {
        config: {
          ...project.config,
          id: `world_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
          name: `${project.config.name} Copy`,
        },
        edits: project.edits.map((e) => ({ ...e })),
        civilization: project.civilization
          ? {
              ...project.civilization,
              settlements: project.civilization.settlements.map((s) => ({ ...s })),
              roads: project.civilization.roads.map((r) => ({ ...r })),
              shippingRoutes: project.civilization.shippingRoutes.map((sr) => ({ ...sr })),
            }
          : undefined,
        referenceLayers: project.referenceLayers?.map((rl) => ({ ...rl })),
        createdAt: Date.now(),
        updatedAt: Date.now(),
      };
      await saveWorldProject(copy);
      setWorlds((prev) => [copy, ...prev]);
    },
    [],
  );

  const handleDeleteWorld = useCallback(
    async (worldId: string) => {
      if (worlds.length <= 1) return;
      await deleteWorldProject(worldId);
      setWorlds((prev) => prev.filter((w) => w.config.id !== worldId));
    },
    [worlds.length],
  );

  const handleImportJson = useCallback(
    async (project: SavedPlanetProject) => {
      await saveWorldProject(project);
      setWorlds((prev) => [project, ...prev]);
      handleExploreGlobe(project);
    },
    [handleExploreGlobe],
  );

  // Keyboard shortcuts inside Globe Editor
  useEffect(() => {
    if (stage !== 'editor') return;
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;

      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        if (e.shiftKey) handleRedo();
        else handleUndo();
        return;
      }
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'y') {
        e.preventDefault();
        handleRedo();
        return;
      }
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 's') {
        e.preventDefault();
        void handleSaveWorld();
        return;
      }

      const key = e.key.toLowerCase();
      if (key === 'v') setActiveTool('orbit');
      else if (key === 'c') setActiveTool('city');
      else if (key === 'a') setActiveTool('select');
      else if (key === 'r') setActiveTool('raise');
      else if (key === 'l') setActiveTool('lower');
      else if (key === 'm') setActiveTool('mountain');
      else if (key === 'i') setActiveTool('island');
      else if (key === 'w') setActiveTool('river');
      else if (key === 'f') setActiveTool('flatten');
      else if (key === 's') setActiveTool('smooth');
      else if (key === 'k') setActiveTool('crater');
      else if (key === 'u') setActiveTool('measure');
      else if (key === 't' && referenceLayers.length > 0) {
        setActiveTool((cur) => (cur === 'reference' ? 'orbit' : 'reference'));
      } else if (key === 'h') setSidebarCollapsed((c) => !c);
      else if (key === 'escape') {
        if (activeTool === 'reference') {
          setActiveTool('orbit');
        } else if (generatedPreview) {
          handleRevertGeneratedPreview();
        } else if (generateMenuOpen) {
          setGenerateMenuOpen(false);
        } else if (selectionPoints.length > 0) {
          setSelectionPoints([]);
          setSelectionClosed(false);
        } else if (measurePoints.length > 0) {
          setMeasurePoints([]);
          setMeasureClosed(false);
        } else if (selectedCityId) {
          setSelectedCityId(null);
        }
      } else if (key === 'backspace') {
        if (activeTool === 'select' && selectionPoints.length > 0 && !generatedPreview) {
          e.preventDefault();
          setSelectionPoints((prev) => {
            const next = prev.slice(0, -1);
            if (next.length < 3) setSelectionClosed(false);
            return next;
          });
        } else if (activeTool === 'measure' && measurePoints.length > 0) {
          e.preventDefault();
          handleMeasureUndoPoint();
        }
      } else if (key === 'enter') {
        if (generatedPreview) {
          e.preventDefault();
          handleCommitGeneratedPreview();
        } else if (selectionPoints.length >= 3) {
          e.preventDefault();
          if (selectionClosed) {
            handleApplySelection('poly_land');
          } else {
            setSelectionClosed(true);
          }
        } else if (measurePoints.length >= 3 && !measureClosed) {
          e.preventDefault();
          setMeasureClosed(true);
        }
      } else if (key === '[') {
        setBrush((b) => ({
          ...b,
          autoScaleWithZoom: false,
          radiusKm: Math.max(0.05, b.radiusKm * 0.78),
        }));
      } else if (key === ']') {
        setBrush((b) => ({
          ...b,
          autoScaleWithZoom: false,
          radiusKm: Math.min(2400, b.radiusKm * 1.28),
        }));
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [
    stage,
    activeTool,
    referenceLayers.length,
    selectionPoints.length,
    selectionClosed,
    generatedPreview,
    generateMenuOpen,
    measurePoints.length,
    measureClosed,
    selectedCityId,
    handleUndo,
    handleRedo,
    handleSaveWorld,
    handleApplySelection,
    handleRevertGeneratedPreview,
    handleCommitGeneratedPreview,
    handleMeasureUndoPoint,
  ]);

  // Ctrl+V / Cmd+V clipboard image paste directly onto the map as a Reference Layer!
  useEffect(() => {
    if (stage !== 'editor') return;
    const onPaste = (e: ClipboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      const items = e.clipboardData?.items;
      if (!items) return;
      for (let i = 0; i < items.length; i++) {
        const item = items[i];
        if (item.type.startsWith('image/')) {
          const blob = item.getAsFile();
          if (blob) {
            e.preventDefault();
            void handleImportReferenceFile(blob, 'Pasted Reference');
            break;
          }
        }
      }
    };
    window.addEventListener('paste', onPaste);
    return () => window.removeEventListener('paste', onPaste);
  }, [stage, handleImportReferenceFile]);

  const selectedRefLayer = useMemo(() => {
    if (referenceLayers.length === 0) return null;
    if (selectedReferenceId) {
      const found = referenceLayers.find((l) => l.id === selectedReferenceId);
      if (found) return found;
    }
    return referenceLayers[referenceLayers.length - 1];
  }, [referenceLayers, selectedReferenceId]);

  const selectedCity = useMemo(
    () => civilization.settlements.find((s) => s.id === selectedCityId) ?? null,
    [civilization.settlements, selectedCityId],
  );

  const selectedCityMeta = useMemo(() => {
    if (!selectedCity) return { canBePort: false, roads: 0, seaLanes: 0 };
    const roads = civilization.roads.filter(
      (r) => r.fromId === selectedCity.id || r.toId === selectedCity.id,
    ).length;
    const seaLanes = civilization.shippingRoutes.filter(
      (sr) => sr.fromId === selectedCity.id || sr.toId === selectedCity.id,
    ).length;
    let canBePort = selectedCity.isPort || selectedCity.harborScore >= 0.2;
    if (!canBePort && tectonicField && habitabilityField) {
      canBePort = Boolean(
        findNearestHarborAnchor(
          selectedCity.position,
          config,
          tectonicField,
          edits,
          habitabilityField,
        ),
      );
    }
    return { canBePort, roads, seaLanes };
  }, [
    selectedCity,
    civilization.roads,
    civilization.shippingRoutes,
    tectonicField,
    habitabilityField,
    config,
    edits,
  ]);

  const selectionAreaKm2 = useMemo(() => {
    if (selectionPoints.length < 3) return 0;
    return sphericalPolygonAreaKm2(selectionPoints, config.radiusKm);
  }, [selectionPoints, config.radiusKm]);

  const scaleBar = useMemo(
    () =>
      computeScaleBar(
        cameraState.altitudeKm,
        config.radiusKm,
        projection,
        FOV_TAN_HALF,
        viewportHeight,
      ),
    [cameraState.altitudeKm, config.radiusKm, projection, viewportHeight],
  );

  // Stage 0: Main Menu
  if (stage === 'menu') {
    return (
      <MainMenu
        worlds={worlds}
        onNewPlanet={handleStartNewPlanet}
        onExploreGlobe={handleExploreGlobe}
        onOpenSimulation={handleOpenSimulation}
        onDuplicateWorld={(p) => void handleDuplicateWorld(p)}
        onDeleteWorld={(id) => void handleDeleteWorld(id)}
        onImportJson={(p) => void handleImportJson(p)}
      />
    );
  }

  // Stage 1: Planetary Creation Screen
  if (stage === 'create') {
    return (
      <FormationStudio
        initialConfig={config}
        onLaunchSimulation={handleLaunchSimulation}
        onOpenBlankEditor={(blankCfg) => void handleFreezeEpochAndEdit(blankCfg)}
        onBackToMenu={() => setStage('menu')}
      />
    );
  }

  // Stage 2: Interactive 3D Globe Tectonic Simulation Phase
  if (stage === 'simulate') {
    return (
      <TectonicSimPhase
        config={config}
        onBackToCreate={(draft) => {
          setConfig(draft);
          setStage('create');
        }}
        onFreezeEpochAndEdit={(frozen) => void handleFreezeEpochAndEdit(frozen)}
      />
    );
  }

  // Stage 3: Globe Editor (Frozen Epoch)
  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-[#080B11] text-[#E6EDF7]">
      {/* Simple Distraction-Free Editor Header */}
      <header className="z-30 flex h-[54px] shrink-0 items-center justify-between gap-6 border-b border-[#192334] bg-[#0B1018] px-6">
        <button
          type="button"
          onClick={() => {
            if (dirty) void handleSaveWorld();
            setStage('menu');
          }}
          className="flex items-center gap-1.5 text-xs font-medium text-[#95A9C4] hover:text-white transition-colors whitespace-nowrap shrink-0"
        >
          <ArrowLeft className="h-3.5 w-3.5" />
          Main Menu
        </button>

        <div className="flex items-center gap-2.5 text-sm font-semibold text-white whitespace-nowrap">
          <span>{config.name}</span>
          <span className="text-[#3C4F69]">·</span>
          <span className="font-mono text-xs font-normal text-[#8EA3BE] tabular-nums">
            {config.archetype === 'blank-ocean'
              ? 'Blank Ocean Canvas'
              : `Frozen at ${config.tectonicAgeMa} Ma`}
          </span>
          <span className="hidden sm:inline text-[#3C4F69]">·</span>
          <span className="hidden sm:inline font-mono text-xs font-normal text-[#788EA9] tabular-nums">
            R {Math.round(config.radiusKm).toLocaleString()} km
          </span>
        </div>

        <button
          type="button"
          onClick={() => void handleSaveWorld()}
          className="rounded-lg bg-[#22B8CF] px-4 py-1.5 text-xs font-semibold text-[#06131A] transition-colors hover:bg-[#38CBE0] whitespace-nowrap shrink-0"
        >
          {savedNotice ? 'Saved' : dirty ? 'Save World' : 'Saved'}
        </button>
      </header>

      {/* Editor Workspace: Collapsible Left Sidebar + Full Viewport (or Loading Screen) */}
      <main className="flex flex-1 min-h-0 w-full overflow-hidden">
        {!tectonicField ? (
          <PlanetLoadingScreen
            config={config}
            title="Generating World Atlas & Rivers"
            progressPct={editorProgressPct}
            progressLabel={editorProgressLabel}
          />
        ) : (
          <>
            <EditorSidebar
              config={config}
              tectonicField={tectonicField}
              edits={edits}
              civilization={civilization}
              selectedCityId={selectedCityId}
              canUndo={undoStack.length > 0}
              canRedo={redoStack.length > 0}
              activeTool={activeTool}
              brush={brush}
              layerMode={layerMode}
              mapStyle={config.mapStyle ?? 'realistic'}
              projection={projection}
              overlays={overlays}
              cameraState={cameraState}
              collapsed={sidebarCollapsed}
              onToggleCollapse={() => setSidebarCollapsed((c) => !c)}
              onSelectTool={(tool) => {
                setActiveTool(tool);
                if (tool !== 'measure') {
                  setMeasurePoints([]);
                  setMeasureClosed(false);
                }
                if (tool !== 'select') {
                  setSelectionPoints([]);
                  setSelectionClosed(false);
                  setGeneratedPreview(null);
                  setGenerateMenuOpen(false);
                }
              }}
              onBrushChange={handleBrushChange}
              onLayerChange={setLayerMode}
              onMapStyleChange={handleMapStyleChange}
              onProjectionChange={setProjection}
              onOverlayToggle={handleOverlayToggle}
              onClimateChange={handleClimateChange}
              onEraChange={handleEraChange}
              onDensityChange={handleDensityChange}
              onToggleAutoReroute={handleToggleAutoReroute}
              onAutoPopulate={handleAutoPopulate}
              onRerouteNetworks={handleRerouteNetworks}
              onClearCivilization={handleClearCivilization}
              onSelectCity={handleFocusDirectoryCity}
              onUndo={handleUndo}
              onRedo={handleRedo}
              onClearEdits={handleClearEdits}
              onRemoveEditGroup={handleRemoveEditGroup}
              onFlyTo={handleFlyTo}
              onExportPng={(kind) => viewportRef.current?.exportMapPng(kind)}
              onExportJson={handleExportJson}
              referenceLayers={referenceLayers}
              selectedReferenceId={selectedReferenceId}
              onImportReferenceFile={(file) => void handleImportReferenceFile(file)}
              onSelectReferenceLayer={setSelectedReferenceId}
              onUpdateReferenceLayer={handleUpdateReferenceLayer}
              onDeleteReferenceLayer={handleDeleteReferenceLayer}
              onReorderReferenceLayer={handleReorderReferenceLayer}
              onCenterReferenceHere={handleCenterReferenceHere}
              onFitReferenceWorld={handleFitReferenceWorld}
            />

            <div className="relative flex-1 min-w-0 h-full overflow-hidden">
              <PlanetViewport
                ref={viewportRef}
                config={config}
                tectonicField={tectonicField}
                edits={edits}
                civilization={civilization}
                habitabilityField={habitabilityField}
                selectedCityId={selectedCityId}
                referenceLayers={referenceLayers}
                selectedReferenceId={selectedReferenceId}
                layerMode={layerMode}
                mapStyle={config.mapStyle ?? 'realistic'}
                projection={projection}
                overlays={overlays}
                activeTool={activeTool}
                brush={brush}
                cameraState={cameraState}
                measurePoints={measurePoints}
                measureClosed={measureClosed}
                selectionPoints={selectionPoints}
                selectionClosed={selectionClosed}
                onCameraChange={setCameraState}
                onProbeUpdate={setProbe}
                onAddEdits={handleAddEdits}
                onBrushAutoScale={handleBrushAutoScale}
                onMeasureClick={handleMeasureClick}
                onMeasureClose={handleMeasureClose}
                onSelectionChange={handleSelectionChange}
                onPlaceCity={handlePlaceCity}
                onSelectCity={setSelectedCityId}
                onSelectReferenceLayer={setSelectedReferenceId}
                onUpdateReferenceLayer={handleUpdateReferenceLayer}
                onImportReferenceFile={(file) => void handleImportReferenceFile(file)}
              />

              {/* Re-open Sidebar Button when Collapsed */}
              {sidebarCollapsed && (
                <button
                  type="button"
                  onClick={() => setSidebarCollapsed(false)}
                  title="Show Editing Sidebar (H)"
                  className="absolute left-4 top-4 z-20 flex items-center gap-1.5 rounded-md border border-[#233146] bg-[#0C121C] px-3 py-1.5 text-xs font-medium text-[#C8D7EA] shadow-lg transition-colors hover:border-[#22B8CF] hover:text-white"
                >
                  <PanelLeftOpen className="h-3.5 w-3.5 text-[#22B8CF]" />
                  Tools
                </button>
              )}

              {/* Minimal Top-Left Cartographic Scale & Altitude HUD */}
              <div
                className={`pointer-events-none absolute left-4 z-20 flex flex-col gap-1.5 transition-all ${
                  sidebarCollapsed ? 'top-14' : 'top-4'
                }`}
              >
                <div className="flex items-baseline gap-2 font-mono text-[11px] tabular-nums text-[#C8D8EC] drop-shadow-[0_1px_2px_rgba(0,0,0,0.85)]">
                  <span>Alt {formatScaleDistance(cameraState.altitudeKm)}</span>
                  <span className="text-[#566C88]">·</span>
                  <span className="text-[#9AB1CC]">
                    {scaleBar.metersPerPixel >= 1000
                      ? `${(scaleBar.metersPerPixel / 1000).toFixed(2)} km/px`
                      : `${scaleBar.metersPerPixel.toFixed(1)} m/px`}
                  </span>
                </div>

                <div className="flex items-center gap-2">
                  <div
                    className="h-1.5 border-b border-l border-r border-[#D4E3F5]/90 drop-shadow-[0_1px_2px_rgba(0,0,0,0.85)] transition-all duration-150"
                    style={{ width: `${scaleBar.widthPx}px` }}
                  />
                  <span className="font-mono text-[11px] tabular-nums text-[#D4E3F5] drop-shadow-[0_1px_2px_rgba(0,0,0,0.85)]">
                    {scaleBar.label}
                  </span>
                </div>
              </div>

              {/* Geodesic Multi-Point Distance, Area & Elevation Profile Card */}
              <MeasureProfileCard
                points={measurePoints}
                closed={measureClosed}
                config={config}
                tectonicField={tectonicField}
                edits={edits}
                onToggleClosed={() => setMeasureClosed((c) => !c)}
                onUndoPoint={handleMeasureUndoPoint}
                onClear={() => {
                  setMeasurePoints([]);
                  setMeasureClosed(false);
                }}
              />

              {/* Active Reference Layer Quick Transform & Opacity Bar */}
              {activeTool === 'reference' && selectedRefLayer && (
                <div className="pointer-events-none absolute inset-x-0 bottom-14 z-20 flex justify-center px-4">
                  <div className="pointer-events-auto flex flex-wrap items-center gap-2.5 rounded-lg border border-[#22B8CF]/50 bg-[#0B121D]/96 px-3 py-2 shadow-2xl">
                    <div className="flex items-center gap-1.5 border-r border-[#1F2E44] pr-2.5">
                      <Move className="h-3.5 w-3.5 text-[#5CE1F5]" />
                      <span className="max-w-[140px] truncate text-xs font-semibold text-white">
                        {selectedRefLayer.name}
                      </span>
                    </div>

                    <label className="flex items-center gap-2 text-[11px] text-[#B5C7DC]">
                      <span>Opacity</span>
                      <input
                        type="range"
                        min={0}
                        max={1}
                        step={0.01}
                        value={selectedRefLayer.opacity}
                        onChange={(e) =>
                          handleUpdateReferenceLayer(selectedRefLayer.id, {
                            opacity: parseFloat(e.target.value),
                          })
                        }
                        className="studio-slider w-24"
                      />
                      <span className="w-8 font-mono text-[11px] tabular-nums text-[#6CEEFF]">
                        {Math.round(selectedRefLayer.opacity * 100)}%
                      </span>
                    </label>

                    <button
                      type="button"
                      disabled={selectedRefLayer.locked}
                      onClick={() => handleCenterReferenceHere(selectedRefLayer.id)}
                      title="Center & size layer to current camera view"
                      className="flex items-center gap-1 rounded-md border border-[#24364E] bg-[#101A2B] px-2 py-1 text-[11px] font-medium text-[#C5D5E8] hover:border-[#22B8CF] hover:text-white disabled:opacity-35"
                    >
                      <Crosshair className="h-3 w-3" />
                      Center
                    </button>

                    <button
                      type="button"
                      onClick={() =>
                        handleUpdateReferenceLayer(selectedRefLayer.id, {
                          locked: !selectedRefLayer.locked,
                        })
                      }
                      title={selectedRefLayer.locked ? 'Unlock transform' : 'Lock layer while tracing'}
                      className={`flex items-center gap-1 rounded-md border px-2 py-1 text-[11px] font-medium transition-colors ${
                        selectedRefLayer.locked
                          ? 'border-[#F5B84B]/70 bg-[#2C2314] text-[#F7C96B]'
                          : 'border-[#24364E] bg-[#101A2B] text-[#C5D5E8] hover:border-[#22B8CF] hover:text-white'
                      }`}
                    >
                      {selectedRefLayer.locked ? (
                        <Lock className="h-3 w-3" />
                      ) : (
                        <Unlock className="h-3 w-3" />
                      )}
                      {selectedRefLayer.locked ? 'Locked' : 'Lock'}
                    </button>

                    <button
                      type="button"
                      onClick={() => setActiveTool('orbit')}
                      className="flex items-center gap-1 rounded-md bg-[#22B8CF] px-2.5 py-1 text-xs font-semibold text-[#06131A] transition-colors hover:bg-[#3CE0F6]"
                      title="Finish moving reference layer (Esc)"
                    >
                      <Check className="h-3.5 w-3.5" />
                      Done
                    </button>
                  </div>
                </div>
              )}

              {/* Krita-Style Lasso Selection Fill & Procedural Feature Generator Bar */}
              {selectionPoints.length > 0 && (
                <div className="pointer-events-none absolute inset-x-0 bottom-14 z-20 flex flex-col items-center gap-2 px-4">
                  {/* Procedural Feature Preset Popover Shelf */}
                  {selectionClosed && selectionPoints.length >= 3 && generateMenuOpen && (
                    <div className="pointer-events-auto w-full max-w-[600px] rounded-lg border border-[#22B8CF]/45 bg-[#0A111C]/97 p-3 shadow-2xl backdrop-blur-md">
                      <div className="mb-2 flex items-center justify-between">
                        <div className="flex items-center gap-1.5">
                          <Sparkles className="h-3.5 w-3.5 text-[#5CE1F5]" />
                          <span className="text-[11px] font-semibold uppercase tracking-wider text-[#E6F2FF]">
                            Generate Feature Inside Selection
                          </span>
                        </div>
                        <span className="text-[10px] text-[#7D94B0]">
                          Uses Strength ({Math.round(brush.strength * 100)}%) &amp; Detail ({Math.round(brush.roughness * 100)}%)
                        </span>
                      </div>
                      <div className="grid grid-cols-3 gap-1.5">
                        {LASSO_GENERATE_PRESETS.map((preset) => {
                          const isActive = generatedPreview?.preset === preset.id;
                          const Icon =
                            preset.id === 'island'
                              ? Trees
                              : preset.id === 'archipelago'
                                ? Compass
                                : preset.id === 'atoll'
                                  ? CircleDot
                                  : preset.id === 'volcano'
                                    ? Flame
                                    : preset.id === 'mountain_range'
                                      ? Mountain
                                      : preset.id === 'fjord_coast'
                                        ? Waves
                                        : preset.id === 'lake_basin'
                                          ? Droplets
                                          : preset.id === 'canyon_rift'
                                            ? GitBranch
                                            : CircleDot;
                          return (
                            <button
                              key={preset.id}
                              type="button"
                              onClick={() => handleGenerateSelection(preset.id)}
                              className={`flex flex-col items-start gap-0.5 rounded-md border px-2.5 py-2 text-left transition-colors ${
                                isActive
                                  ? 'border-[#22B8CF] bg-[#123042] text-white'
                                  : 'border-[#1E2E44] bg-[#0F1827] text-[#D2E0F0] hover:border-[#36577B] hover:bg-[#152236] hover:text-white'
                              }`}
                            >
                              <div className="flex items-center gap-1.5">
                                <Icon className="h-3.5 w-3.5 shrink-0 text-[#5CE1F5]" />
                                <span className="text-xs font-semibold leading-tight">
                                  {preset.label}
                                </span>
                              </div>
                              <span className="text-[10px] leading-snug text-[#839BB8]">
                                {preset.shortDesc}
                              </span>
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  )}

                  <div className="pointer-events-auto flex flex-wrap items-center gap-2 rounded-lg border border-[#22B8CF]/50 bg-[#0B121D]/96 px-3 py-2 shadow-2xl">
                    {selectionClosed && selectionPoints.length >= 3 ? (
                      generatedPreview ? (
                        <>
                          <div className="mr-1 flex items-baseline gap-2 border-r border-[#1F2E44] pr-3">
                            <span className="text-[11px] font-semibold uppercase tracking-wider text-[#6CEEFF]">
                              {generatedPreview.label}
                            </span>
                            <span className="font-mono text-xs font-semibold tabular-nums text-white">
                              {formatScaleArea(selectionAreaKm2)}
                            </span>
                          </div>
                          <button
                            type="button"
                            onClick={() => handleGenerateSelection(generatedPreview.preset)}
                            className="flex items-center gap-1.5 rounded-md border border-[#22B8CF]/60 bg-[#102636] px-2.5 py-1.5 text-xs font-semibold text-[#7CEBFF] transition-colors hover:border-[#3CE0F6] hover:bg-[#153449] hover:text-white whitespace-nowrap"
                            title="Generate a new procedural seed variation inside the same selection"
                          >
                            <RefreshCw className="h-3.5 w-3.5" />
                            Re-roll
                          </button>
                          <button
                            type="button"
                            onClick={() => setGenerateMenuOpen((o) => !o)}
                            className={`flex items-center gap-1.5 rounded-md border px-2.5 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                              generateMenuOpen
                                ? 'border-[#22B8CF] bg-[#143043] text-white'
                                : 'border-[#253852] bg-[#111C2D] text-[#C8D5E6] hover:border-[#3A5A82] hover:text-white'
                            }`}
                          >
                            <Sparkles className="h-3.5 w-3.5 text-[#5CE1F5]" />
                            Change Type
                          </button>
                          <button
                            type="button"
                            onClick={handleRevertGeneratedPreview}
                            className="flex items-center gap-1.5 rounded-md border border-[#253852] bg-[#111C2D] px-2.5 py-1.5 text-xs font-medium text-[#C8D5E6] transition-colors hover:border-[#3A5A82] hover:text-white whitespace-nowrap"
                            title="Revert generated preview (Esc)"
                          >
                            <RotateCcw className="h-3.5 w-3.5 text-[#9AB0CA]" />
                            Revert
                          </button>
                          <button
                            type="button"
                            onClick={handleCommitGeneratedPreview}
                            className="flex items-center gap-1.5 rounded-md bg-[#22B8CF] px-3 py-1.5 text-xs font-semibold text-[#06131A] transition-colors hover:bg-[#3CE0F6] whitespace-nowrap"
                            title="Keep generated feature and finish selection (Enter)"
                          >
                            <Check className="h-3.5 w-3.5" />
                            Keep
                          </button>
                        </>
                      ) : (
                        <>
                          <div className="mr-1 flex items-baseline gap-2 border-r border-[#1F2E44] pr-3">
                            <span className="text-[11px] font-semibold uppercase tracking-wider text-[#6CEEFF]">
                              Selection
                            </span>
                            <span className="font-mono text-xs font-semibold tabular-nums text-white">
                              {formatScaleArea(selectionAreaKm2)}
                            </span>
                          </div>
                          <button
                            type="button"
                            onClick={() => setGenerateMenuOpen((o) => !o)}
                            className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold transition-colors whitespace-nowrap ${
                              generateMenuOpen
                                ? 'bg-[#3CE0F6] text-[#06131A]'
                                : 'bg-[#22B8CF] text-[#06131A] hover:bg-[#3CE0F6]'
                            }`}
                            title="Generate realistic islands, archipelagos, atolls, fjords, mountains, and more"
                          >
                            <Sparkles className="h-3.5 w-3.5" />
                            Generate
                          </button>
                          <button
                            type="button"
                            onClick={() => handleApplySelection('poly_land')}
                            className="flex items-center gap-1.5 rounded-md border border-[#253852] bg-[#111C2D] px-2.5 py-1.5 text-xs font-medium text-[#D6E6F5] transition-colors hover:border-[#3A5A82] hover:text-white whitespace-nowrap"
                            title="Fill landmass inside selection (Enter)"
                          >
                            <Check className="h-3.5 w-3.5 text-[#5CE1F5]" />
                            Fill Land
                          </button>
                          <button
                            type="button"
                            onClick={() => handleApplySelection('poly_sea')}
                            className="flex items-center gap-1.5 rounded-md border border-[#253852] bg-[#111C2D] px-2.5 py-1.5 text-xs font-medium text-[#B8D4EE] transition-colors hover:border-[#3A5A82] hover:text-white whitespace-nowrap"
                          >
                            <Waves className="h-3.5 w-3.5 text-[#4FD1E8]" />
                            Carve Sea
                          </button>
                          <button
                            type="button"
                            onClick={() => handleApplySelection('poly_mountain')}
                            className="flex items-center gap-1.5 rounded-md border border-[#253852] bg-[#111C2D] px-2.5 py-1.5 text-xs font-medium text-[#C8D5E6] transition-colors hover:border-[#3A5A82] hover:text-white whitespace-nowrap"
                          >
                            <Mountain className="h-3.5 w-3.5 text-[#D8B474]" />
                            Mountains
                          </button>
                          <button
                            type="button"
                            onClick={() => handleApplySelection('poly_flatten')}
                            className="flex items-center gap-1.5 rounded-md border border-[#253852] bg-[#111C2D] px-2.5 py-1.5 text-xs font-medium text-[#C8D5E6] transition-colors hover:border-[#3A5A82] hover:text-white whitespace-nowrap"
                          >
                            <Equal className="h-3.5 w-3.5 text-[#8FA4BE]" />
                            Flatten
                          </button>
                          <button
                            type="button"
                            onClick={() => {
                              setSelectionPoints([]);
                              setSelectionClosed(false);
                              setGenerateMenuOpen(false);
                              setGeneratedPreview(null);
                            }}
                            className="rounded-md p-1.5 text-[#7F95B2] hover:bg-[#192538] hover:text-white"
                            title="Cancel selection (Esc)"
                          >
                            <X className="h-3.5 w-3.5" />
                          </button>
                        </>
                      )
                    ) : (
                      <>
                        <span className="text-xs text-[#A9BED6]">
                          Outline:{' '}
                          <span className="font-mono font-semibold text-white">
                            {selectionPoints.length}
                          </span>{' '}
                          {selectionPoints.length === 1 ? 'corner' : 'corners'}
                          {selectionPoints.length < 3
                            ? ' — click to add corners or drag freehand'
                            : ' — click Point 1 or Close Outline'}
                        </span>
                        {selectionPoints.length >= 3 && (
                          <button
                            type="button"
                            onClick={() => setSelectionClosed(true)}
                            className="flex items-center gap-1 rounded-md bg-[#22B8CF] px-2.5 py-1 text-xs font-semibold text-[#06131A] hover:bg-[#3CE0F6]"
                          >
                            <Check className="h-3.5 w-3.5" />
                            Close Outline
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() =>
                            setSelectionPoints((prev) => prev.slice(0, -1))
                          }
                          className="rounded-md p-1 text-[#7F95B2] hover:bg-[#192538] hover:text-white"
                          title="Undo corner (Backspace)"
                        >
                          <Undo2 className="h-3.5 w-3.5" />
                        </button>
                        <button
                          type="button"
                          onClick={() => {
                            setSelectionPoints([]);
                            setSelectionClosed(false);
                          }}
                          className="rounded-md p-1 text-[#7F95B2] hover:bg-[#192538] hover:text-white"
                          title="Cancel (Esc)"
                        >
                          <X className="h-3.5 w-3.5" />
                        </button>
                      </>
                    )}
                  </div>
                </div>
              )}

              {/* Brief Placement Feedback Notice */}
              {cityNotice && (
                <div className="pointer-events-none absolute inset-x-0 top-4 z-20 flex justify-center px-4">
                  <div className="rounded-md border border-[#243850] bg-[#0B121D] px-3 py-1.5 text-xs text-[#C8D8EC] shadow-lg">
                    {cityNotice}
                  </div>
                </div>
              )}

              {/* Selected Settlement Inspector */}
              {selectedCity && measurePoints.length === 0 && (
                <CityInspectorCard
                  city={selectedCity}
                  era={civilization.era}
                  canBePort={selectedCityMeta.canBePort}
                  connectedRoads={selectedCityMeta.roads}
                  connectedSeaLanes={selectedCityMeta.seaLanes}
                  onUpdate={handleUpdateCity}
                  onFlyToLocal={handleFlyToCityLocal}
                  onDelete={handleDeleteCity}
                  onClose={() => setSelectedCityId(null)}
                />
              )}

              {/* Live Bottom-Left Surface Probe Readout */}
              {probe && (
                <div className="pointer-events-none absolute bottom-4 left-4 z-20 hidden sm:flex items-center gap-2 rounded-md border border-[#1B2638] bg-[#0B1019]/92 px-3 py-1.5 font-mono text-[11px] tabular-nums text-[#C8D5E6] whitespace-nowrap">
                  <span>
                    {probe.latDeg >= 0
                      ? `${probe.latDeg.toFixed(3)}°N`
                      : `${Math.abs(probe.latDeg).toFixed(3)}°S`}
                    ,{' '}
                    {probe.lonDeg >= 0
                      ? `${probe.lonDeg.toFixed(3)}°E`
                      : `${Math.abs(probe.lonDeg).toFixed(3)}°W`}
                  </span>
                  <span className="text-[#4B5F7A]">·</span>
                  <span
                    className={
                      probe.elevationKm >= 0 ? 'text-[#E6EDF7]' : 'text-[#5BC0DE]'
                    }
                  >
                    {Math.abs(probe.elevationKm) < 1.0
                      ? `${Math.round(probe.elevationKm * 1000)} m`
                      : `${probe.elevationKm >= 0 ? '+' : ''}${probe.elevationKm.toFixed(2)} km`}
                  </span>
                  <span className="text-[#4B5F7A]">·</span>
                  <span>{probe.temperatureC.toFixed(1)}°C</span>
                  <span className="text-[#4B5F7A]">·</span>
                  <span>{probe.precipitationMm} mm</span>
                  <span className="text-[#4B5F7A]">·</span>
                  <span className="font-sans text-[#9EB2CC]">{probe.biome}</span>
                  {probe.elevationKm >= 0 && probe.habitability !== undefined && (
                    <>
                      <span className="text-[#4B5F7A]">·</span>
                      <span className="text-[#6CE3B5]">
                        Hab {Math.round(probe.habitability * 100)}%
                      </span>
                      {probe.canBePort &&
                        (activeTool === 'city' || overlays.habitability) && (
                          <>
                            <span className="text-[#4B5F7A]">·</span>
                            <span className="font-sans text-[#55D8EA]">
                              Harbor Site
                            </span>
                          </>
                        )}
                    </>
                  )}
                </div>
              )}
            </div>
          </>
        )}
      </main>
    </div>
  );
}
