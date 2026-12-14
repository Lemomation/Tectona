import React, { useEffect, useImperativeHandle, useRef, useState } from 'react';
import * as THREE from 'three';
import {
  altitudeToFlatZoomRad,
  buildTangentBasis,
  clampLat,
  MAX_ACTIVE_GPU_ATOLLS,
  MAX_ACTIVE_GPU_CITIES,
  MAX_ACTIVE_GPU_EDITS,
  MAX_ACTIVE_GPU_POLYS,
  MAX_ACTIVE_GPU_RIVERS,
  MAX_GPU_POLY_EDGES,
  normalizeLon,
  packVisibleAtollsToTexture,
  packVisibleCitiesToTexture,
  packVisibleEditsToTexture,
  packVisiblePolygonsToTexture,
  packVisibleRiversToTexture,
  screenNdcToSurface,
  slerpUnit,
  unitPosToScreenPx,
  worldToRelLocal,
} from '../engine/mathSphere';
import {
  HAB_GRID_H,
  HAB_GRID_W,
  type HabitabilityField,
} from '../engine/civilization';
import {
  PLANET_CIV_OVERLAY_FRAGMENT_SHADER,
  PLANET_ELEVATION_FRAGMENT_SHADER,
  PLANET_SURFACE_FRAGMENT_SHADER,
  PLANET_VERTEX_SHADER,
} from '../engine/planetShader';
import {
  drawReferenceLayerCanvas,
  loadHtmlImage,
  projectReferenceTransformHandles,
  unitSphereToReferenceUv,
  type ProjectedRefHandles,
} from '../engine/referenceLayers';
import { SoftwarePlanetRenderer } from '../engine/softwareRenderer';
import {
  classifyBiome,
  evaluateSurfaceAtPoint,
  type TectonicField,
} from '../engine/tectonics';
import type {
  BrushSettings,
  CameraViewState,
  CivilizationState,
  EditOpKind,
  EditTool,
  MapLayerMode,
  MapStylePreset,
  MeasurePoint,
  OverlayToggles,
  PlanetConfig,
  ProjectionMode,
  ReferenceLayer,
  SettlementTier,
  SurfaceProbe,
  TerrainEditOp,
  Vec3,
} from '../types/planet';

export interface PlanetViewportHandle {
  flyTo: (target: Partial<CameraViewState>) => void;
  exportMapPng: (kind: 'atlas' | 'heightmap') => void;
}

interface PlanetViewportProps {
  config: PlanetConfig;
  tectonicField: TectonicField;
  edits: TerrainEditOp[];
  layerMode: MapLayerMode;
  mapStyle?: MapStylePreset;
  projection: ProjectionMode;
  overlays: OverlayToggles;
  activeTool: EditTool;
  brush: BrushSettings;
  cameraState: CameraViewState;
  measurePoints: MeasurePoint[];
  measureClosed?: boolean;
  selectionPoints?: Vec3[];
  selectionClosed?: boolean;
  civilization?: CivilizationState;
  habitabilityField?: HabitabilityField | null;
  selectedCityId?: string | null;
  referenceLayers?: ReferenceLayer[];
  selectedReferenceId?: string | null;
  onCameraChange: (next: CameraViewState) => void;
  onProbeUpdate: (probe: SurfaceProbe | null) => void;
  onAddEdits: (ops: TerrainEditOp[], isContinuation: boolean) => void;
  onBrushAutoScale: (newRadiusKm: number) => void;
  onMeasureClick: (pt: MeasurePoint) => void;
  onMeasureClose?: () => void;
  onSelectionChange?: (points: Vec3[], closed: boolean) => void;
  onPlaceCity?: (unitPos: Vec3, overrideElevKm?: number) => void;
  onSelectCity?: (cityId: string | null) => void;
  onSelectReferenceLayer?: (id: string | null) => void;
  onUpdateReferenceLayer?: (id: string, patch: Partial<ReferenceLayer>) => void;
  onImportReferenceFile?: (file: File) => void;
}

const LAYER_TO_INT: Record<MapLayerMode, number> = {
  terrain: 0,
  atlas: 1,
  temperature: 2,
  precipitation: 3,
  currents: 4,
  plates: 5,
  stress: 6,
  habitability: 7,
};

const STYLE_TO_INT: Record<MapStylePreset, number> = {
  realistic: 0,
  flat: 1,
  anime: 2,
  strategy: 3,
  medieval: 4,
  blueprint: 5,
};

const TOOL_TO_INT: Record<EditTool, number> = {
  orbit: 0,
  select: 0,
  city: 0,
  raise: 1,
  lower: 2,
  mountain: 3,
  island: 4,
  river: 5,
  flatten: 6,
  smooth: 7,
  crater: 8,
  measure: 0,
  reference: 0,
};

const TIER_PRIORITY: Record<SettlementTier, number> = {
  capital: 5,
  metropolis: 4,
  city: 3,
  town: 2,
  hamlet: 1,
};

const FOV_DEG = 46;
const TAN_HALF_FOV = Math.tan(((FOV_DEG * Math.PI) / 180) * 0.5);
const SVG_NS = 'http://www.w3.org/2000/svg';

function buildProjectedGeodesicPath(
  points: Vec3[],
  closed: boolean,
  cam: CameraViewState,
  radiusKm: number,
  projection: ProjectionMode,
  widthPx: number,
  heightPx: number,
): {
  strokeD: string;
  fillD: string;
  vertices: { visible: boolean; x: number; y: number }[];
} {
  const n = points.length;
  const vertices = points.map((pt) =>
    unitPosToScreenPx(pt, cam, radiusKm, projection, widthPx, heightPx, TAN_HALF_FOV),
  );
  if (n < 2) return { strokeD: '', fillD: '', vertices };

  const segCount = closed && n >= 3 ? n : n - 1;
  const strokeCmds: string[] = [];
  const fillCoords: { x: number; y: number }[] = [];
  let canFill = closed && n >= 3;
  let prevX = 0;
  let prevY = 0;
  let penDown = false;

  for (let i = 0; i < segCount; i++) {
    const a = points[i];
    const b = points[(i + 1) % n];
    const chord = Math.hypot(b.x - a.x, b.y - a.y, b.z - a.z);
    const steps = Math.max(2, Math.min(18, Math.ceil(chord * 26)));

    for (let s = 0; s <= steps; s++) {
      if (i > 0 && s === 0) continue;
      const t = s / steps;
      const p = s === 0 ? a : s === steps ? b : slerpUnit(a, b, t);
      const pr = unitPosToScreenPx(p, cam, radiusKm, projection, widthPx, heightPx, TAN_HALF_FOV);

      if (!pr.visible) {
        penDown = false;
        canFill = false;
        continue;
      }

      const wrapped =
        penDown &&
        projection === 'flat2d' &&
        Math.abs(pr.x - prevX) > widthPx * 0.42;

      if (!penDown || wrapped) {
        if (wrapped) canFill = false;
        strokeCmds.push(`M${pr.x.toFixed(1)},${pr.y.toFixed(1)}`);
        penDown = true;
      } else {
        strokeCmds.push(`L${pr.x.toFixed(1)},${pr.y.toFixed(1)}`);
      }
      if (canFill) {
        fillCoords.push({ x: pr.x, y: pr.y });
      }
      prevX = pr.x;
      prevY = pr.y;
    }
  }

  let fillD = '';
  if (canFill && fillCoords.length >= 3) {
    fillD =
      fillCoords
        .map((c, idx) => `${idx === 0 ? 'M' : 'L'}${c.x.toFixed(1)},${c.y.toFixed(1)}`)
        .join(' ') + ' Z';
  }

  return { strokeD: strokeCmds.join(' '), fillD, vertices };
}

function detectSoftwareGlFromContext(gl: WebGLRenderingContext | WebGL2RenderingContext): boolean {
  try {
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
    const gpu = String(gl.getParameter(param) || '');
    return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
  } catch {
    return true;
  }
}

function acquireWebGL2Context(canvas: HTMLCanvasElement): WebGL2RenderingContext | null {
  const attempts: WebGLContextAttributes[] = [
    {
      antialias: false,
      alpha: false,
      depth: false,
      stencil: false,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: false,
      failIfMajorPerformanceCaveat: false,
    },
    {
      antialias: false,
      depth: false,
      stencil: false,
      failIfMajorPerformanceCaveat: false,
    },
    {},
  ];

  const absorbCreationError = (ev: Event) => {
    ev.preventDefault();
  };
  canvas.addEventListener('webglcontextcreationerror', absorbCreationError);
  try {
    for (const attrs of attempts) {
      try {
        const ctx = canvas.getContext('webgl2', attrs);
        if (ctx && !ctx.isContextLost()) {
          return ctx;
        }
      } catch {
        // Try next attribute combination
      }
    }
    return null;
  } finally {
    canvas.removeEventListener('webglcontextcreationerror', absorbCreationError);
  }
}

function posMod(v: number, m: number): number {
  return ((v % m) + m) % m;
}

export const PlanetViewport = React.forwardRef<
  PlanetViewportHandle,
  PlanetViewportProps
>(function PlanetViewport(props, ref) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const overlaySvgRef = useRef<SVGSVGElement | null>(null);
  const [webglError, setWebglError] = useState<string | null>(null);
  const [renderBackend, setRenderBackend] = useState<'webgl' | 'software2d'>('webgl');
  const [retryNonce, setRetryNonce] = useState(0);
  const [isDragOverFile, setIsDragOverFile] = useState(false);
  const propsRef = useRef(props);
  propsRef.current = props;

  // Reference layer decoded HTMLImageElement cache, per-layer canvas map, and live drag draft
  const refImageCacheRef = useRef<Map<string, HTMLImageElement>>(new Map());
  const refCanvasMapRef = useRef<Map<string, HTMLCanvasElement>>(new Map());
  const draftRefLayerRef = useRef<ReferenceLayer | null>(null);
  const refHandlesRef = useRef<ProjectedRefHandles | null>(null);

  // Mutable camera state inside ref so smooth wheel/drag updates never thrash React mounts
  const camRef = useRef<CameraViewState>({ ...props.cameraState });
  const lastEmittedCamRef = useRef<CameraViewState>({ ...props.cameraState });
  const targetCamRef = useRef<CameraViewState | null>(null);
  const targetCamModeRef = useRef<'fly' | 'wheel' | 'drag'>('fly');
  const velRef = useRef<{ lon: number; lat: number }>({ lon: 0, lat: 0 });
  const requestRenderRef = useRef<() => void>(() => {});
  const syncTectonicTexturesRef = useRef<() => void>(() => {});
  const syncHabitabilityTextureRef = useRef<() => void>(() => {});
  const exportFnRef = useRef<(kind: 'atlas' | 'heightmap') => void>(() => {});

  // Keep camRef synced ONLY on genuine external camera jumps (never fight our own echoed state!)
  useEffect(() => {
    const emitted = lastEmittedCamRef.current;
    const next = props.cameraState;
    const isOwnEcho =
      Math.abs(emitted.focusLat - next.focusLat) < 1e-6 &&
      Math.abs(emitted.focusLon - next.focusLon) < 1e-6 &&
      Math.abs(emitted.altitudeKm - next.altitudeKm) < 1e-3;
    if (isOwnEcho) return;

    const cur = camRef.current;
    const changed =
      Math.abs(cur.focusLat - next.focusLat) > 1e-7 ||
      Math.abs(cur.focusLon - next.focusLon) > 1e-7 ||
      Math.abs(cur.altitudeKm - next.altitudeKm) > 1e-4;
    if (changed) {
      camRef.current = { ...next };
      lastEmittedCamRef.current = { ...next };
      targetCamRef.current = null;
      velRef.current.lon = 0;
      velRef.current.lat = 0;
      requestRenderRef.current();
    }
  }, [props.cameraState]);

  useImperativeHandle(ref, () => ({
    flyTo: (target) => {
      velRef.current.lon = 0;
      velRef.current.lat = 0;
      targetCamModeRef.current = 'fly';
      targetCamRef.current = {
        focusLat: target.focusLat ?? camRef.current.focusLat,
        focusLon: target.focusLon ?? camRef.current.focusLon,
        altitudeKm: target.altitudeKm ?? camRef.current.altitudeKm,
      };
      requestRenderRef.current();
    },
    exportMapPng: (kind) => {
      exportFnRef.current(kind);
    },
  }));

  // Trigger re-render when visual props change
  useEffect(() => {
    requestRenderRef.current();
  }, [
    props.layerMode,
    props.mapStyle,
    props.projection,
    props.overlays,
    props.activeTool,
    props.brush,
    props.edits,
    props.config,
    props.measurePoints,
    props.measureClosed,
    props.selectionPoints,
    props.selectionClosed,
    props.civilization,
    props.selectedCityId,
    props.referenceLayers,
    props.selectedReferenceId,
  ]);

  // Decode & cache ReferenceLayer images whenever referenceLayers changes
  useEffect(() => {
    const layers = props.referenceLayers ?? [];
    const cache = refImageCacheRef.current;
    const activeIds = new Set(layers.map((l) => l.id));
    for (const id of Array.from(cache.keys())) {
      if (!activeIds.has(id)) cache.delete(id);
    }
    let cancelled = false;
    for (const layer of layers) {
      const existing = cache.get(layer.id);
      if (existing && existing.src === layer.dataUrl) continue;
      loadHtmlImage(layer.dataUrl)
        .then((img) => {
          if (cancelled) return;
          cache.set(layer.id, img);
          requestRenderRef.current();
        })
        .catch(() => {
          // Ignore corrupt image entries gracefully
        });
    }
    requestRenderRef.current();
    return () => {
      cancelled = true;
    };
  }, [props.referenceLayers]);

  // Upload new tectonic textures whenever tectonicField changes
  useEffect(() => {
    syncTectonicTexturesRef.current();
    requestRenderRef.current();
  }, [props.tectonicField]);

  // Upload updated habitability DataTexture whenever habitabilityField recomputes
  useEffect(() => {
    syncHabitabilityTextureRef.current();
    requestRenderRef.current();
  }, [props.habitabilityField]);

  useEffect(() => {
    const mount = containerRef.current;
    if (!mount) return;

    const initW = mount.clientWidth || 1;
    const initH = mount.clientHeight || 1;

    let dom = document.createElement('canvas');
    dom.style.display = 'block';
    dom.style.width = '100%';
    dom.style.height = '100%';

    let renderer: THREE.WebGLRenderer | null = null;
    let softwareRenderer: SoftwarePlanetRenderer | null = null;
    let isSoftwareGl = false;

    const acquiredGl = acquireWebGL2Context(dom);
    if (acquiredGl) {
      try {
        renderer = new THREE.WebGLRenderer({
          canvas: dom,
          context: acquiredGl,
          antialias: false,
          depth: false,
          stencil: false,
          preserveDrawingBuffer: false,
        });
      } catch {
        renderer = null;
      }
    }

    let elevRT: THREE.WebGLRenderTarget | null = null;
    let elevRtType: THREE.TextureDataType = THREE.FloatType;
    let elevScene: THREE.Scene | null = null;
    let surfaceScene: THREE.Scene | null = null;
    let civScene: THREE.Scene | null = null;
    let orthoCam: THREE.OrthographicCamera | null = null;
    const gpuElevPixelBuf = new Float32Array(4);

    if (renderer && acquiredGl) {
      mount.insertBefore(dom, mount.firstChild);
      setWebglError(null);
      setRenderBackend('webgl');
      isSoftwareGl = detectSoftwareGlFromContext(acquiredGl);
      renderer.outputColorSpace = THREE.SRGBColorSpace;
      const pixelRatio = isSoftwareGl ? 1 : Math.min(window.devicePixelRatio || 1, 2);
      renderer.setPixelRatio(pixelRatio);
      renderer.setSize(initW, initH, false);

      // Enable floating-point render targets (standard on WebGL2 Chrome/Edge/Firefox/Safari)
      const hasFloatRT = Boolean(
        acquiredGl.getExtension('EXT_color_buffer_float') ||
          acquiredGl.getExtension('WEBGL_color_buffer_float'),
      );
      const hasHalfFloatRT = Boolean(
        hasFloatRT || acquiredGl.getExtension('EXT_color_buffer_half_float'),
      );
      elevRtType = hasFloatRT
        ? THREE.FloatType
        : hasHalfFloatRT
          ? THREE.HalfFloatType
          : THREE.UnsignedByteType;

      elevRT = new THREE.WebGLRenderTarget(
        Math.max(1, Math.round(initW * pixelRatio)),
        Math.max(1, Math.round(initH * pixelRatio)),
        {
          type: elevRtType,
          format: THREE.RGBAFormat,
          minFilter: THREE.NearestFilter,
          magFilter: THREE.NearestFilter,
          depthBuffer: false,
          stencilBuffer: false,
          generateMipmaps: false,
        },
      );

      elevScene = new THREE.Scene();
      surfaceScene = new THREE.Scene();
      civScene = new THREE.Scene();
      orthoCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    } else {
      // Browser has WebGL disabled (e.g. GL_VENDOR = Disabled) — mount a pristine 2D canvas
      dom = document.createElement('canvas');
      dom.style.display = 'block';
      dom.style.width = '100%';
      dom.style.height = '100%';
      mount.insertBefore(dom, mount.firstChild);
      setWebglError(null);
      setRenderBackend('software2d');
      isSoftwareGl = true;
      softwareRenderer = new SoftwarePlanetRenderer(dom);
      softwareRenderer.setSize(initW, initH);
    }

    // Allocate GPU edit DataTexture (256 x 3 RGBA32F, NearestFilter)
    const editBuf = new Float32Array(MAX_ACTIVE_GPU_EDITS * 3 * 4);
    const editsTex = new THREE.DataTexture(
      editBuf,
      MAX_ACTIVE_GPU_EDITS,
      3,
      THREE.RGBAFormat,
      THREE.FloatType,
    );
    editsTex.minFilter = THREE.NearestFilter;
    editsTex.magFilter = THREE.NearestFilter;
    editsTex.generateMipmaps = false;
    editsTex.needsUpdate = true;

    // Allocate GPU analytical polygon landmass header (16 x 3) & flat edge (192 x 2) DataTextures
    const polyHeaderBuf = new Float32Array(MAX_ACTIVE_GPU_POLYS * 3 * 4);
    const polysTex = new THREE.DataTexture(
      polyHeaderBuf,
      MAX_ACTIVE_GPU_POLYS,
      3,
      THREE.RGBAFormat,
      THREE.FloatType,
    );
    polysTex.minFilter = THREE.NearestFilter;
    polysTex.magFilter = THREE.NearestFilter;
    polysTex.generateMipmaps = false;
    polysTex.needsUpdate = true;

    const polyEdgeBuf = new Float32Array(MAX_GPU_POLY_EDGES * 2 * 4);
    const polyEdgesTex = new THREE.DataTexture(
      polyEdgeBuf,
      MAX_GPU_POLY_EDGES,
      2,
      THREE.RGBAFormat,
      THREE.FloatType,
    );
    polyEdgesTex.minFilter = THREE.NearestFilter;
    polyEdgesTex.magFilter = THREE.NearestFilter;
    polyEdgesTex.generateMipmaps = false;
    polyEdgesTex.needsUpdate = true;

    // Allocate GPU river segment DataTexture (512 x 2 RGBA32F, NearestFilter)
    const riverBuf = new Float32Array(MAX_ACTIVE_GPU_RIVERS * 2 * 4);
    const riversTex = new THREE.DataTexture(
      riverBuf,
      MAX_ACTIVE_GPU_RIVERS,
      2,
      THREE.RGBAFormat,
      THREE.FloatType,
    );
    riversTex.minFilter = THREE.NearestFilter;
    riversTex.magFilter = THREE.NearestFilter;
    riversTex.generateMipmaps = false;
    riversTex.needsUpdate = true;

    // Allocate GPU coral atoll DataTexture (64 x 3 RGBA32F, NearestFilter)
    const atollBuf = new Float32Array(MAX_ACTIVE_GPU_ATOLLS * 3 * 4);
    const atollsTex = new THREE.DataTexture(
      atollBuf,
      MAX_ACTIVE_GPU_ATOLLS,
      3,
      THREE.RGBAFormat,
      THREE.FloatType,
    );
    atollsTex.minFilter = THREE.NearestFilter;
    atollsTex.magFilter = THREE.NearestFilter;
    atollsTex.generateMipmaps = false;
    atollsTex.needsUpdate = true;

    // Allocate GPU procedural urban city footprint DataTexture (32 x 3 RGBA32F, NearestFilter)
    const citiesBuf = new Float32Array(MAX_ACTIVE_GPU_CITIES * 3 * 4);
    const citiesTex = new THREE.DataTexture(
      citiesBuf,
      MAX_ACTIVE_GPU_CITIES,
      3,
      THREE.RGBAFormat,
      THREE.FloatType,
    );
    citiesTex.minFilter = THREE.NearestFilter;
    citiesTex.magFilter = THREE.NearestFilter;
    citiesTex.generateMipmaps = false;
    citiesTex.needsUpdate = true;

    // Allocate GPU Habitability DataTexture (256 x 128 RGBA32F, NearestFilter)
    const habPlaceholderBuf = new Float32Array(HAB_GRID_W * HAB_GRID_H * 4);
    let habTex = new THREE.DataTexture(
      habPlaceholderBuf,
      HAB_GRID_W,
      HAB_GRID_H,
      THREE.RGBAFormat,
      THREE.FloatType,
    );
    habTex.wrapS = THREE.RepeatWrapping;
    habTex.wrapT = THREE.ClampToEdgeWrapping;
    habTex.minFilter = THREE.NearestFilter;
    habTex.magFilter = THREE.NearestFilter;
    habTex.generateMipmaps = false;
    habTex.needsUpdate = true;

    // Placeholder tectonic & currents textures (immediately populated by syncTectonicTextures)
    let tectonicTex: THREE.DataTexture | null = null;
    let plateColorTex: THREE.DataTexture | null = null;
    let boundaryTex: THREE.DataTexture | null = null;
    let currentsTex: THREE.DataTexture | null = null;

    const hotspotUniformArr = Array.from({ length: 12 }, () => new THREE.Vector3());

    const uniforms: Record<string, THREE.IUniform> = {
      uResolution: { value: new THREE.Vector2(mount.clientWidth || 1, mount.clientHeight || 1) },
      uAspect: { value: (mount.clientWidth || 1) / Math.max(1, mount.clientHeight || 1) },
      uTanHalfFov: { value: TAN_HALF_FOV },
      uTime: { value: 0 },

      uBasisEast: { value: new THREE.Vector3(0, 0, 1) },
      uBasisNorth: { value: new THREE.Vector3(0, 1, 0) },
      uBasisUp: { value: new THREE.Vector3(1, 0, 0) },
      uAltNorm: { value: 1.8 },
      uProjectionMode: { value: 0 },
      uFocusLat: { value: 0 },
      uFocusLon: { value: 0 },
      uFlatZoomRad: { value: 1.4 },

      uRadiusKm: { value: 6371 },
      uMaxReliefKm: { value: 10 },
      uSeaShiftNorm: { value: 0 },
      uSeedOffset: { value: new THREE.Vector3(0, 0, 0) },
      uAxialTiltDeg: { value: 23.4 },
      uSolarFlux: { value: 1.0 },
      uGreenhouse: { value: 1.0 },
      uMoisture: { value: 1.0 },

      uMicroPhaseA: { value: new THREE.Vector3(0, 0, 0) },
      uMicroPhaseB: { value: new THREE.Vector3(0, 0, 0) },
      uMicroPhaseC: { value: new THREE.Vector3(0, 0, 0) },
      uMicroPhaseD: { value: new THREE.Vector3(0, 0, 0) },

      uTectonicTex: { value: null },
      uTectonicSize: { value: new THREE.Vector2(512, 256) },
      uPlateColorTex: { value: null },
      uBoundaryTex: { value: null },
      uCurrentsTex: { value: null },
      uCurrentsSize: { value: new THREE.Vector2(128, 64) },
      uHabitabilityTex: { value: habTex },
      uHabitabilitySize: { value: new THREE.Vector2(HAB_GRID_W, HAB_GRID_H) },

      uEditsTex: { value: editsTex },
      uEditCount: { value: 0 },
      uPolysTex: { value: polysTex },
      uPolyEdgesTex: { value: polyEdgesTex },
      uPolyEdgeCount: { value: 0 },
      uRiversTex: { value: riversTex },
      uRiverCount: { value: 0 },
      uAtollsTex: { value: atollsTex },
      uAtollCount: { value: 0 },
      uCitiesTex: { value: citiesTex },
      uCityCount: { value: 0 },

      uHotspotRel: { value: hotspotUniformArr },
      uHotspotCount: { value: 0 },

      uLayerMode: { value: 0 },
      uStylePreset: { value: 0 },
      uShowAtlas: { value: 0 },
      uShowTemp: { value: 0 },
      uShowPrecip: { value: 0 },
      uShowCurrents: { value: 0 },
      uShowPlatesTint: { value: 0 },
      uShowStress: { value: 0 },
      uShowHabitability: { value: 0 },
      uShowContours: { value: 0 },
      uShowGraticule: { value: 0 },
      uShowPlates: { value: 0 },
      uShowHotspots: { value: 0 },
      uShowHillshade: { value: 1 },
      uShowRivers: { value: 1 },
      uShowCities: { value: 1 },

      uCursorRel: { value: new THREE.Vector3(0, 0, 0) },
      uCursorActive: { value: 0 },
      uBrushRadiusRad: { value: 0.02 },
      uBrushToolCode: { value: 0 },
    };

    // Separate uniform maps so Pass 1 never binds uElevTex while writing to elevRT (zero feedback loop!)
    const elevUniforms: Record<string, THREE.IUniform> = {
      uResolution: uniforms.uResolution,
      uAspect: uniforms.uAspect,
      uTanHalfFov: uniforms.uTanHalfFov,
      uBasisEast: uniforms.uBasisEast,
      uBasisNorth: uniforms.uBasisNorth,
      uBasisUp: uniforms.uBasisUp,
      uAltNorm: uniforms.uAltNorm,
      uProjectionMode: uniforms.uProjectionMode,
      uFocusLat: uniforms.uFocusLat,
      uFocusLon: uniforms.uFocusLon,
      uFlatZoomRad: uniforms.uFlatZoomRad,
      uSeaShiftNorm: uniforms.uSeaShiftNorm,
      uSeedOffset: uniforms.uSeedOffset,
      uMicroPhaseA: uniforms.uMicroPhaseA,
      uMicroPhaseB: uniforms.uMicroPhaseB,
      uMicroPhaseC: uniforms.uMicroPhaseC,
      uMicroPhaseD: uniforms.uMicroPhaseD,
      uTectonicTex: uniforms.uTectonicTex,
      uTectonicSize: uniforms.uTectonicSize,
      uEditsTex: uniforms.uEditsTex,
      uEditCount: uniforms.uEditCount,
      uPolysTex: uniforms.uPolysTex,
      uPolyEdgesTex: uniforms.uPolyEdgesTex,
      uPolyEdgeCount: uniforms.uPolyEdgeCount,
      uAtollsTex: uniforms.uAtollsTex,
      uAtollCount: uniforms.uAtollCount,
    };

    const elevTexUniform: THREE.IUniform = { value: elevRT ? elevRT.texture : null };

    const surfaceUniforms: Record<string, THREE.IUniform> = {
      uResolution: uniforms.uResolution,
      uAspect: uniforms.uAspect,
      uTanHalfFov: uniforms.uTanHalfFov,
      uTime: uniforms.uTime,
      uBasisEast: uniforms.uBasisEast,
      uBasisNorth: uniforms.uBasisNorth,
      uBasisUp: uniforms.uBasisUp,
      uAltNorm: uniforms.uAltNorm,
      uProjectionMode: uniforms.uProjectionMode,
      uFocusLat: uniforms.uFocusLat,
      uFocusLon: uniforms.uFocusLon,
      uFlatZoomRad: uniforms.uFlatZoomRad,
      uRadiusKm: uniforms.uRadiusKm,
      uMaxReliefKm: uniforms.uMaxReliefKm,
      uSeaShiftNorm: uniforms.uSeaShiftNorm,
      uSeedOffset: uniforms.uSeedOffset,
      uAxialTiltDeg: uniforms.uAxialTiltDeg,
      uSolarFlux: uniforms.uSolarFlux,
      uGreenhouse: uniforms.uGreenhouse,
      uMoisture: uniforms.uMoisture,
      uMicroPhaseA: uniforms.uMicroPhaseA,
      uMicroPhaseB: uniforms.uMicroPhaseB,
      uMicroPhaseC: uniforms.uMicroPhaseC,
      uMicroPhaseD: uniforms.uMicroPhaseD,
      uElevTex: elevTexUniform,
      uTectonicTex: uniforms.uTectonicTex,
      uTectonicSize: uniforms.uTectonicSize,
      uPlateColorTex: uniforms.uPlateColorTex,
      uBoundaryTex: uniforms.uBoundaryTex,
      uRiversTex: uniforms.uRiversTex,
      uRiverCount: uniforms.uRiverCount,
      uCurrentsTex: uniforms.uCurrentsTex,
      uCurrentsSize: uniforms.uCurrentsSize,
      uHotspotRel: uniforms.uHotspotRel,
      uHotspotCount: uniforms.uHotspotCount,
      uLayerMode: uniforms.uLayerMode,
      uStylePreset: uniforms.uStylePreset,
      uShowAtlas: uniforms.uShowAtlas,
      uShowTemp: uniforms.uShowTemp,
      uShowPrecip: uniforms.uShowPrecip,
      uShowCurrents: uniforms.uShowCurrents,
      uShowPlatesTint: uniforms.uShowPlatesTint,
      uShowStress: uniforms.uShowStress,
      uShowRivers: uniforms.uShowRivers,
      uShowContours: uniforms.uShowContours,
      uShowGraticule: uniforms.uShowGraticule,
      uShowPlates: uniforms.uShowPlates,
      uShowHotspots: uniforms.uShowHotspots,
      uShowHillshade: uniforms.uShowHillshade,
      uCursorRel: uniforms.uCursorRel,
      uCursorActive: uniforms.uCursorActive,
      uBrushRadiusRad: uniforms.uBrushRadiusRad,
      uBrushToolCode: uniforms.uBrushToolCode,
    };

    const civUniforms: Record<string, THREE.IUniform> = {
      uResolution: uniforms.uResolution,
      uAspect: uniforms.uAspect,
      uTanHalfFov: uniforms.uTanHalfFov,
      uBasisEast: uniforms.uBasisEast,
      uBasisNorth: uniforms.uBasisNorth,
      uBasisUp: uniforms.uBasisUp,
      uAltNorm: uniforms.uAltNorm,
      uProjectionMode: uniforms.uProjectionMode,
      uFocusLat: uniforms.uFocusLat,
      uFocusLon: uniforms.uFocusLon,
      uFlatZoomRad: uniforms.uFlatZoomRad,
      uRadiusKm: uniforms.uRadiusKm,
      uMaxReliefKm: uniforms.uMaxReliefKm,
      uAxialTiltDeg: uniforms.uAxialTiltDeg,
      uSolarFlux: uniforms.uSolarFlux,
      uGreenhouse: uniforms.uGreenhouse,
      uMoisture: uniforms.uMoisture,
      uStylePreset: uniforms.uStylePreset,
      uShowAtlas: uniforms.uShowAtlas,
      uElevTex: elevTexUniform,
      uHabitabilityTex: uniforms.uHabitabilityTex,
      uHabitabilitySize: uniforms.uHabitabilitySize,
      uShowHabitability: uniforms.uShowHabitability,
      uCitiesTex: uniforms.uCitiesTex,
      uCityCount: uniforms.uCityCount,
      uShowCities: uniforms.uShowCities,
    };

    let elevMaterial: THREE.ShaderMaterial | null = null;
    let surfaceMaterial: THREE.ShaderMaterial | null = null;
    let civMaterial: THREE.ShaderMaterial | null = null;
    let quadGeo: THREE.PlaneGeometry | null = null;

    if (renderer && elevScene && surfaceScene && civScene) {
      elevMaterial = new THREE.ShaderMaterial({
        glslVersion: THREE.GLSL3,
        uniforms: elevUniforms,
        vertexShader: PLANET_VERTEX_SHADER,
        fragmentShader: PLANET_ELEVATION_FRAGMENT_SHADER,
        depthTest: false,
        depthWrite: false,
      });

      surfaceMaterial = new THREE.ShaderMaterial({
        glslVersion: THREE.GLSL3,
        uniforms: surfaceUniforms,
        vertexShader: PLANET_VERTEX_SHADER,
        fragmentShader: PLANET_SURFACE_FRAGMENT_SHADER,
        depthTest: false,
        depthWrite: false,
      });

      civMaterial = new THREE.ShaderMaterial({
        glslVersion: THREE.GLSL3,
        uniforms: civUniforms,
        vertexShader: PLANET_VERTEX_SHADER,
        fragmentShader: PLANET_CIV_OVERLAY_FRAGMENT_SHADER,
        transparent: true,
        blending: THREE.NormalBlending,
        depthTest: false,
        depthWrite: false,
      });

      quadGeo = new THREE.PlaneGeometry(2, 2);
      elevScene.add(new THREE.Mesh(quadGeo, elevMaterial));
      surfaceScene.add(new THREE.Mesh(quadGeo, surfaceMaterial));
      civScene.add(new THREE.Mesh(quadGeo, civMaterial));
    }

    let lastUploadedRgba: Float32Array | null = null;
    let lastUploadedCurrents: Float32Array | null = null;

    const syncTectonicTextures = (forceAll = false) => {
      if (!renderer) return;
      const field = propsRef.current.tectonicField;
      const W = field.width;
      const H = field.height;

      if (forceAll || field.rgbaData !== lastUploadedRgba) {
        lastUploadedRgba = field.rgbaData;

        // Upload full 32-bit RGBAFloat with NearestFilter -> shader performs exact C2 Float32 Bicubic B-Spline!
        if (tectonicTex) tectonicTex.dispose();
        tectonicTex = new THREE.DataTexture(
          field.rgbaData,
          W,
          H,
          THREE.RGBAFormat,
          THREE.FloatType,
        );
        tectonicTex.wrapS = THREE.RepeatWrapping;
        tectonicTex.wrapT = THREE.ClampToEdgeWrapping;
        tectonicTex.minFilter = THREE.NearestFilter;
        tectonicTex.magFilter = THREE.NearestFilter;
        tectonicTex.generateMipmaps = false;
        tectonicTex.needsUpdate = true;

        uniforms.uTectonicSize.value.set(W, H);

        // Crisp Plate Color Map (NearestFilter RGBA8)
        const plateBytes = new Uint8Array(W * H * 4);
        for (let i = 0; i < W * H; i++) {
          const plate = field.plates[field.plateIds[i]] ?? field.plates[0];
          const o = i * 4;
          plateBytes[o] = Math.round(plate.color[0] * 255);
          plateBytes[o + 1] = Math.round(plate.color[1] * 255);
          plateBytes[o + 2] = Math.round(plate.color[2] * 255);
          plateBytes[o + 3] = 255;
        }
        if (plateColorTex) plateColorTex.dispose();
        plateColorTex = new THREE.DataTexture(
          plateBytes,
          W,
          H,
          THREE.RGBAFormat,
          THREE.UnsignedByteType,
        );
        plateColorTex.wrapS = THREE.RepeatWrapping;
        plateColorTex.wrapT = THREE.ClampToEdgeWrapping;
        plateColorTex.minFilter = THREE.NearestFilter;
        plateColorTex.magFilter = THREE.NearestFilter;
        plateColorTex.generateMipmaps = false;
        plateColorTex.needsUpdate = true;

        // Boundary Mask Texture (NearestFilter RGBA8 -> manual Float32 smooth interpolation in shader!)
        const boundBytes = new Uint8Array(W * H * 4);
        for (let i = 0; i < W * H; i++) {
          const v = Math.max(0, Math.min(255, Math.round(field.boundaryData[i] * 255)));
          const o = i * 4;
          boundBytes[o] = v;
          boundBytes[o + 1] = v;
          boundBytes[o + 2] = v;
          boundBytes[o + 3] = 255;
        }
        if (boundaryTex) boundaryTex.dispose();
        boundaryTex = new THREE.DataTexture(
          boundBytes,
          W,
          H,
          THREE.RGBAFormat,
          THREE.UnsignedByteType,
        );
        boundaryTex.wrapS = THREE.RepeatWrapping;
        boundaryTex.wrapT = THREE.ClampToEdgeWrapping;
        boundaryTex.minFilter = THREE.NearestFilter;
        boundaryTex.magFilter = THREE.NearestFilter;
        boundaryTex.generateMipmaps = false;
        boundaryTex.needsUpdate = true;

        uniforms.uTectonicTex.value = tectonicTex;
        uniforms.uPlateColorTex.value = plateColorTex;
        uniforms.uBoundaryTex.value = boundaryTex;
      }

      if (forceAll || field.currentsData !== lastUploadedCurrents) {
        lastUploadedCurrents = field.currentsData;
        // Barotropic Land-Aware Ocean Currents Texture (RGBA32F NearestFilter -> manual smooth interp in shader)
        if (currentsTex) currentsTex.dispose();
        currentsTex = new THREE.DataTexture(
          field.currentsData,
          field.currentsW,
          field.currentsH,
          THREE.RGBAFormat,
          THREE.FloatType,
        );
        currentsTex.wrapS = THREE.RepeatWrapping;
        currentsTex.wrapT = THREE.ClampToEdgeWrapping;
        currentsTex.minFilter = THREE.NearestFilter;
        currentsTex.magFilter = THREE.NearestFilter;
        currentsTex.generateMipmaps = false;
        currentsTex.needsUpdate = true;

        uniforms.uCurrentsTex.value = currentsTex;
        uniforms.uCurrentsSize.value.set(field.currentsW, field.currentsH);
      }
    };

    syncTectonicTexturesRef.current = () => syncTectonicTextures(false);
    syncTectonicTextures(true);

    const syncHabitabilityTexture = () => {
      if (!renderer) return;
      const hab = propsRef.current.habitabilityField;
      if (!hab) return;
      if (habTex) habTex.dispose();
      habTex = new THREE.DataTexture(
        hab.rgbaData,
        hab.width,
        hab.height,
        THREE.RGBAFormat,
        THREE.FloatType,
      );
      habTex.wrapS = THREE.RepeatWrapping;
      habTex.wrapT = THREE.ClampToEdgeWrapping;
      habTex.minFilter = THREE.NearestFilter;
      habTex.magFilter = THREE.NearestFilter;
      habTex.generateMipmaps = false;
      habTex.needsUpdate = true;
      uniforms.uHabitabilityTex.value = habTex;
      uniforms.uHabitabilitySize.value.set(hab.width, hab.height);
    };

    syncHabitabilityTextureRef.current = syncHabitabilityTexture;
    syncHabitabilityTexture();

    // Pointer interaction state
    let pointerMode:
      | 'none'
      | 'orbit'
      | 'sculpt'
      | 'lasso'
      | 'cityPending'
      | 'refMove'
      | 'refScale'
      | 'refRotate' = 'none';
    let lastClientX = 0;
    let lastClientY = 0;
    let pointerDownClientX = 0;
    let pointerDownClientY = 0;
    let pointerDragged = false;
    let pendingCityUnit: Vec3 | null = null;
    let lassoStartX = 0;
    let lassoStartY = 0;
    let lassoLastSampleX = 0;
    let lassoLastSampleY = 0;
    let lassoDragged = false;
    let draftSelectPts: Vec3[] | null = null;
    let lastStrokeUnit: Vec3 | null = null;
    let flattenTargetNorm = 0;
    let cursorUnitPos: Vec3 | null = null;
    let cursorScreenX = -9999;
    let cursorScreenY = -9999;
    let cursorHovering = false;
    let lastProbeTime = 0;
    let lastCamSyncTime = 0;
    let lastBrushSyncTime = 0;
    let lastDragMoveTime = 0;
    let lastRefSyncTime = 0;

    // Active reference layer drag/scale/rotate anchor state
    let refStartLat = 0;
    let refStartLon = 0;
    let refStartPickLat = 0;
    let refStartPickLon = 0;
    let refStartSpanRad = 0.2;
    let refStartDistPx = 1;
    let refStartRotDeg = 0;
    let refStartAngleRad = 0;
    let refCenterScreenX = 0;
    let refCenterScreenY = 0;
    // Projected visible settlement markers for crisp click hit-testing
    const projectedCities: { id: string; x: number; y: number; r: number }[] = [];

    const emitCameraChange = (nextCam: CameraViewState) => {
      const snapshot = { ...nextCam };
      lastEmittedCamRef.current = snapshot;
      propsRef.current.onCameraChange(snapshot);
    };

    const sampleGpuElevationKm = (localX: number, localY: number): number | null => {
      if (!renderer || !elevRT || elevRtType !== THREE.FloatType) return null;
      if (renderer.getContext().isContextLost()) return null;
      const pr = renderer.getPixelRatio();
      const bufW = elevRT.width;
      const bufH = elevRT.height;
      if (bufW <= 0 || bufH <= 0) return null;
      const px = Math.max(0, Math.min(bufW - 1, Math.round(localX * pr)));
      const py = Math.max(0, Math.min(bufH - 1, Math.round(bufH - 1 - localY * pr)));
      try {
        renderer.readRenderTargetPixels(elevRT, px, py, 1, 1, gpuElevPixelBuf);
        const elevNorm = gpuElevPixelBuf[0];
        if (!Number.isFinite(elevNorm) || elevNorm < -500) return null;
        return elevNorm * propsRef.current.tectonicField.maxReliefKm;
      } catch {
        return null;
      }
    };

    const getCanvasNdc = (clientX: number, clientY: number) => {
      const rect = dom.getBoundingClientRect();
      const x = ((clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1;
      const y = -(((clientY - rect.top) / Math.max(1, rect.height)) * 2 - 1);
      const aspect = Math.max(0.2, rect.width / Math.max(1, rect.height));
      return { x, y, aspect };
    };

    const syncUniformsForRender = (
      elapsedSec: number,
      overrideBufW?: number,
      overrideBufH?: number,
    ) => {
      if (!renderer || !elevRT) return;
      const p = propsRef.current;
      const cam = camRef.current;
      const basis = buildTangentBasis(cam.focusLat, cam.focusLon);
      const w = mount.clientWidth || 1;
      const h = mount.clientHeight || 1;
      const pr = renderer.getPixelRatio();
      const bufW = overrideBufW ?? Math.max(1, Math.round(w * pr));
      const bufH = overrideBufH ?? Math.max(1, Math.round(h * pr));
      const aspect = bufW / Math.max(1, bufH);

      if (elevRT.width !== bufW || elevRT.height !== bufH) {
        elevRT.setSize(bufW, bufH);
      }
      uniforms.uResolution.value.set(bufW, bufH);
      uniforms.uAspect.value = aspect;
      uniforms.uTime.value = elapsedSec;

      uniforms.uBasisEast.value.set(basis.east.x, basis.east.y, basis.east.z);
      uniforms.uBasisNorth.value.set(basis.north.x, basis.north.y, basis.north.z);
      uniforms.uBasisUp.value.set(basis.up.x, basis.up.y, basis.up.z);
      uniforms.uAltNorm.value = Math.max(1e-6, cam.altitudeKm / p.config.radiusKm);
      uniforms.uProjectionMode.value = p.projection === 'flat2d' ? 1 : 0;
      uniforms.uFocusLat.value = cam.focusLat;
      uniforms.uFocusLon.value = cam.focusLon;
      uniforms.uFlatZoomRad.value = altitudeToFlatZoomRad(cam.altitudeKm, p.config.radiusKm);

      uniforms.uRadiusKm.value = p.config.radiusKm;
      uniforms.uMaxReliefKm.value = p.tectonicField.maxReliefKm;
      uniforms.uSeaShiftNorm.value =
        p.config.climate.seaLevelOffsetKm / Math.max(1, p.tectonicField.maxReliefKm);
      const [ox, oy, oz] = p.tectonicField.seedOff;
      uniforms.uSeedOffset.value.set(ox, oy, oz);
      uniforms.uAxialTiltDeg.value = p.config.climate.axialTiltDeg;
      uniforms.uSolarFlux.value = p.config.climate.solarFlux;
      uniforms.uGreenhouse.value = p.config.climate.greenhouse;
      uniforms.uMoisture.value = p.config.climate.moisture;

      // Exact Float64 modular phase for ultra-high-frequency Simplex micro octaves (mod 289 matches Simplex period!)
      uniforms.uMicroPhaseA.value.set(
        posMod(basis.up.x * 512.0, 289.0),
        posMod(basis.up.y * 512.0, 289.0),
        posMod(basis.up.z * 512.0, 289.0),
      );
      uniforms.uMicroPhaseB.value.set(
        posMod(basis.up.x * 4096.0, 289.0),
        posMod(basis.up.y * 4096.0, 289.0),
        posMod(basis.up.z * 4096.0, 289.0),
      );
      uniforms.uMicroPhaseC.value.set(
        posMod(basis.up.x * 32768.0, 289.0),
        posMod(basis.up.y * 32768.0, 289.0),
        posMod(basis.up.z * 32768.0, 289.0),
      );
      uniforms.uMicroPhaseD.value.set(
        posMod(basis.up.x * 262144.0, 289.0),
        posMod(basis.up.y * 262144.0, 289.0),
        posMod(basis.up.z * 262144.0, 289.0),
      );

      // Pack frustum-culled active brush edits in Float64-recentered local coordinates
      const activeCount = packVisibleEditsToTexture(
        p.edits,
        cam,
        p.config.radiusKm,
        p.projection,
        aspect,
        TAN_HALF_FOV,
        editBuf,
      );
      uniforms.uEditCount.value = activeCount;
      editsTex.needsUpdate = true;

      // Pack frustum-culled analytical Krita-style selection polygon landmasses (flat zero-nesting layout)
      const polyPacked = packVisiblePolygonsToTexture(
        p.edits,
        cam,
        p.config.radiusKm,
        p.projection,
        aspect,
        TAN_HALF_FOV,
        polyHeaderBuf,
        polyEdgeBuf,
      );
      uniforms.uPolyEdgeCount.value = polyPacked.edgeCount;
      if (polyPacked.edgeCount > 0) {
        polysTex.needsUpdate = true;
        polyEdgesTex.needsUpdate = true;
      }

      // Pack frustum-culled dendritic & meandering river segments
      const activeRivers = p.overlays.rivers
        ? packVisibleRiversToTexture(
            p.tectonicField.rivers,
            cam,
            p.config.radiusKm,
            p.projection,
            aspect,
            TAN_HALF_FOV,
            riverBuf,
          )
        : 0;
      uniforms.uRiverCount.value = activeRivers;
      if (activeRivers > 0) riversTex.needsUpdate = true;

      // Pack frustum-culled analytical Darwinian coral atolls (natural + user-generated true-scale atolls)
      const userAtolls: typeof p.tectonicField.atolls = [];
      for (let i = 0; i < p.edits.length; i++) {
        const at = p.edits[i].atoll;
        if (at) userAtolls.push(at);
      }
      const allAtolls =
        userAtolls.length > 0
          ? [...userAtolls, ...p.tectonicField.atolls]
          : p.tectonicField.atolls;
      const activeAtolls = packVisibleAtollsToTexture(
        allAtolls,
        cam,
        p.config.radiusKm,
        p.projection,
        aspect,
        TAN_HALF_FOV,
        atollBuf,
      );
      uniforms.uAtollCount.value = activeAtolls;
      if (activeAtolls > 0) atollsTex.needsUpdate = true;

      // Pack frustum-culled settlements for zoomed-in GPU procedural urban footprints
      const civ = p.civilization;
      const showCities = Boolean(p.overlays.settlements && civ && civ.settlements.length > 0);
      const activeCities = showCities
        ? packVisibleCitiesToTexture(
            civ!.settlements,
            civ!.era,
            cam,
            p.config.radiusKm,
            p.projection,
            aspect,
            TAN_HALF_FOV,
            citiesBuf,
          )
        : 0;
      uniforms.uCityCount.value = activeCities;
      uniforms.uShowCities.value = showCities ? 1 : 0;
      if (activeCities > 0) citiesTex.needsUpdate = true;

      // Active hotspot markers
      const hsCount = Math.min(12, p.tectonicField.hotspots.length);
      uniforms.uHotspotCount.value = hsCount;
      for (let i = 0; i < hsCount; i++) {
        const rel = worldToRelLocal(p.tectonicField.hotspots[i].plumeOrigin, basis);
        hotspotUniformArr[i].set(rel.x, rel.y, rel.z);
      }

      uniforms.uLayerMode.value = 0;
      uniforms.uStylePreset.value = STYLE_TO_INT[p.mapStyle ?? p.config.mapStyle ?? 'realistic'];
      uniforms.uShowAtlas.value = p.overlays.atlas ? 1 : 0;
      uniforms.uShowTemp.value = p.overlays.temperature ? 1 : 0;
      uniforms.uShowPrecip.value = p.overlays.precipitation ? 1 : 0;
      uniforms.uShowCurrents.value = p.overlays.currents ? 1 : 0;
      uniforms.uShowPlatesTint.value = p.overlays.plates ? 1 : 0;
      uniforms.uShowStress.value = p.overlays.stress ? 1 : 0;
      uniforms.uShowHabitability.value = p.overlays.habitability && p.habitabilityField ? 1 : 0;
      uniforms.uShowContours.value = p.overlays.contours ? 1 : 0;
      uniforms.uShowGraticule.value = p.overlays.graticule ? 1 : 0;
      uniforms.uShowPlates.value = p.overlays.plateBoundaries ? 1 : 0;
      uniforms.uShowHotspots.value = p.overlays.hotspots ? 1 : 0;
      uniforms.uShowHillshade.value = p.overlays.hillshade ? 1 : 0;
      uniforms.uShowRivers.value = p.overlays.rivers ? 1 : 0;

      // Live Brush Cursor
      const toolCode = TOOL_TO_INT[p.activeTool];
      uniforms.uBrushToolCode.value = toolCode;
      uniforms.uBrushRadiusRad.value = Math.max(
        1e-6,
        p.brush.radiusKm / p.config.radiusKm,
      );
      if (cursorHovering && cursorUnitPos && toolCode > 0) {
        const relC = worldToRelLocal(cursorUnitPos, basis);
        uniforms.uCursorRel.value.set(relC.x, relC.y, relC.z);
        uniforms.uCursorActive.value = 1;
      } else {
        uniforms.uCursorActive.value = 0;
      }
    };

    // High-resolution 2D Equirectangular PNG / Heightmap Exporter
    exportFnRef.current = (kind) => {
      const p = propsRef.current;
      const exportW = 2048;
      const exportH = 1024;
      const prevW = mount.clientWidth || 1;
      const prevH = mount.clientHeight || 1;
      let dataUrl = '';

      if (renderer && elevRT && elevScene && surfaceScene && civScene && orthoCam) {
        const prevPR = renderer.getPixelRatio();
        renderer.setPixelRatio(1);
        renderer.setSize(exportW, exportH, false);
        elevRT.setSize(exportW, exportH);

        const savedCam = { ...camRef.current };
        camRef.current = {
          focusLat: 0,
          focusLon: 0,
          altitudeKm: p.config.radiusKm * 3.2,
        };
        syncUniformsForRender(performance.now() * 0.001, exportW, exportH);
        uniforms.uResolution.value.set(exportW, exportH);
        uniforms.uAspect.value = 2.0;
        uniforms.uProjectionMode.value = 1;
        uniforms.uFlatZoomRad.value = Math.PI * 0.5;
        uniforms.uCursorActive.value = 0;
        uniforms.uLayerMode.value = kind === 'heightmap' ? 7 : 0;

        renderer.setRenderTarget(elevRT);
        renderer.render(elevScene, orthoCam);
        renderer.setRenderTarget(null);
        renderer.render(surfaceScene, orthoCam);
        if (kind !== 'heightmap' && uniforms.uShowHabitability.value > 0.5) {
          renderer.autoClear = false;
          renderer.render(civScene, orthoCam);
          renderer.autoClear = true;
        }
        dataUrl = dom.toDataURL('image/png');

        camRef.current = savedCam;
        renderer.setPixelRatio(prevPR);
        renderer.setSize(prevW, prevH, false);
        elevRT.setSize(
          Math.max(1, Math.round(prevW * prevPR)),
          Math.max(1, Math.round(prevH * prevPR)),
        );
        requestRenderRef.current();
      } else {
        const off = document.createElement('canvas');
        off.width = exportW;
        off.height = exportH;
        const swExp = new SoftwarePlanetRenderer(off);
        swExp.setSize(exportW, exportH);
        swExp.render(
          {
            config: p.config,
            tectonicField: p.tectonicField,
            habitabilityField: p.habitabilityField ?? null,
            edits: p.edits,
            cam: { focusLat: 0, focusLon: 0, altitudeKm: p.config.radiusKm * 3.2 },
            projection: 'flat2d',
            overlays: p.overlays,
            mapStyle: p.mapStyle ?? p.config.mapStyle ?? 'realistic',
            tanHalfFov: TAN_HALF_FOV,
            heightmapOnly: kind === 'heightmap',
          },
          exportW,
        );
        dataUrl = off.toDataURL('image/png');
      }

      const link = document.createElement('a');
      const slug = p.config.name.toLowerCase().replace(/[^a-z0-9]+/g, '-') || 'planet';
      const styleTag = p.mapStyle ?? p.config.mapStyle ?? 'realistic';
      link.download = `${slug}_${kind === 'heightmap' ? 'heightmap' : `${styleTag}_map`}_2048x1024.png`;
      link.href = dataUrl;
      link.click();
    };

    // Render-on-demand + Software-WebGL fence pacing (per Three.js skill)
    let disposed = false;
    let frameId = 0;
    let renderBusy = false;
    let renderDirty = false;
    let lastFrameTime = performance.now();

    const afterDraw = (cb: () => void) => {
      if (!renderer) {
        frameId = window.setTimeout(cb, 24);
        return;
      }
      const glCtx = renderer.getContext() as WebGL2RenderingContext;
      if (typeof glCtx.fenceSync === 'function') {
        const sync = glCtx.fenceSync(glCtx.SYNC_GPU_COMMANDS_COMPLETE, 0);
        glCtx.flush();
        const poll = () => {
          if (disposed) return;
          const state = sync ? glCtx.getSyncParameter(sync, glCtx.SYNC_STATUS) : glCtx.SIGNALED;
          if (state === glCtx.UNSIGNALED) {
            frameId = window.setTimeout(poll, 6);
          } else {
            if (sync) glCtx.deleteSync(sync);
            frameId = window.setTimeout(cb, 70);
          }
        };
        frameId = window.setTimeout(poll, 6);
      } else {
        frameId = window.setTimeout(cb, 80);
      }
    };

    const requestRender = () => {
      if (disposed) return;
      if (renderBusy) {
        renderDirty = true;
        return;
      }
      renderBusy = true;
      frameId = requestAnimationFrame((now) => {
        if (disposed) return;
        renderDirty = false;
        const dt = Math.min(0.05, Math.max(0.001, (now - lastFrameTime) * 0.001));
        lastFrameTime = now;

        const p = propsRef.current;
        let needsContinuous = false;

        // Smooth camera damping for fly-to, logarithmic wheel zoom, and buttery drag follow
        if (targetCamRef.current) {
          const tgt = targetCamRef.current;
          const cur = camRef.current;
          const mode = targetCamModeRef.current;
          const dampSpeed = mode === 'drag' ? 28.0 : mode === 'wheel' ? 14.5 : 8.5;
          const k = 1 - Math.exp(-dampSpeed * dt);
          const dLon = normalizeLon(tgt.focusLon - cur.focusLon);
          const logCur = Math.log(Math.max(0.2, cur.altitudeKm));
          const logTgt = Math.log(Math.max(0.2, tgt.altitudeKm));

          cur.focusLat = clampLat(cur.focusLat + (tgt.focusLat - cur.focusLat) * k);
          cur.focusLon = normalizeLon(cur.focusLon + dLon * k);
          cur.altitudeKm = Math.exp(logCur + (logTgt - logCur) * k);

          const settled =
            Math.abs(tgt.focusLat - cur.focusLat) < 1e-6 &&
            Math.abs(dLon) < 1e-6 &&
            Math.abs(logTgt - logCur) < 0.0008;

          if (settled && pointerMode !== 'orbit') {
            cur.focusLat = tgt.focusLat;
            cur.focusLon = tgt.focusLon;
            cur.altitudeKm = tgt.altitudeKm;
            targetCamRef.current = null;
          } else if (!settled) {
            needsContinuous = true;
          }

          if (now - lastCamSyncTime > 110 || !targetCamRef.current) {
            lastCamSyncTime = now;
            emitCameraChange(cur);
          }
          if (
            p.brush.autoScaleWithZoom &&
            mode !== 'drag' &&
            (now - lastBrushSyncTime > 120 || !targetCamRef.current)
          ) {
            lastBrushSyncTime = now;
            const idealBrushKm = Math.max(0.05, Math.min(2500, cur.altitudeKm * 0.095));
            p.onBrushAutoScale(idealBrushKm);
          }
        } else if (
          pointerMode !== 'orbit' &&
          (Math.abs(velRef.current.lon) > 1e-5 || Math.abs(velRef.current.lat) > 1e-5)
        ) {
          // Gentle post-drag release momentum glide
          const cur = camRef.current;
          cur.focusLon = normalizeLon(cur.focusLon + velRef.current.lon * dt);
          cur.focusLat = clampLat(cur.focusLat + velRef.current.lat * dt);
          const decay = Math.exp(-9.5 * dt);
          velRef.current.lon *= decay;
          velRef.current.lat *= decay;
          if (Math.abs(velRef.current.lon) < 1e-5 && Math.abs(velRef.current.lat) < 1e-5) {
            velRef.current.lon = 0;
            velRef.current.lat = 0;
            emitCameraChange(cur);
          } else {
            needsContinuous = true;
            if (now - lastCamSyncTime > 110) {
              lastCamSyncTime = now;
              emitCameraChange(cur);
            }
          }
        }

        // Gentle auto-spin (disabled automatically while dragging, gliding, or zoomed close)
        if (
          p.overlays.autoSpin &&
          pointerMode === 'none' &&
          !targetCamRef.current &&
          Math.abs(velRef.current.lon) < 1e-5 &&
          p.projection === 'globe' &&
          !isSoftwareGl
        ) {
          camRef.current.focusLon = normalizeLon(camRef.current.focusLon + dt * 0.14);
          needsContinuous = true;
        }

        // Smooth animated directional current arrows OR marching-ants lasso outline (GPU only)
        const hasLiveSelection =
          (draftSelectPts && draftSelectPts.length >= 2) ||
          ((p.selectionPoints?.length ?? 0) >= 2);
        if ((p.overlays.currents || hasLiveSelection) && !isSoftwareGl) {
          needsContinuous = true;
        }

        if (renderer && elevRT && elevScene && surfaceScene && civScene && orthoCam) {
          if (renderer.getContext().isContextLost()) {
            renderBusy = false;
            return;
          }

          syncUniformsForRender(now * 0.001);
          renderer.setRenderTarget(elevRT);
          renderer.render(elevScene, orthoCam);
          renderer.setRenderTarget(null);
          renderer.render(surfaceScene, orthoCam);

          const viewSpanKm =
            p.projection === 'flat2d'
              ? uniforms.uFlatZoomRad.value * 2 * p.config.radiusKm
              : camRef.current.altitudeKm * 2 * TAN_HALF_FOV;
          const needsCivPass =
            uniforms.uShowHabitability.value > 0.5 ||
            (uniforms.uShowCities.value > 0.5 &&
              uniforms.uCityCount.value > 0 &&
              uniforms.uShowAtlas.value < 0.5 &&
              viewSpanKm < 820);
          if (needsCivPass) {
            renderer.autoClear = false;
            renderer.render(civScene, orthoCam);
            renderer.autoClear = true;
          }
        } else if (softwareRenderer) {
          const isInteractive = pointerMode !== 'none' || Boolean(targetCamRef.current);
          softwareRenderer.render(
            {
              config: p.config,
              tectonicField: p.tectonicField,
              habitabilityField: p.habitabilityField ?? null,
              edits: p.edits,
              cam: camRef.current,
              projection: p.projection,
              overlays: p.overlays,
              mapStyle: p.mapStyle ?? p.config.mapStyle ?? 'realistic',
              tanHalfFov: TAN_HALF_FOV,
            },
            isInteractive ? 420 : 680,
          );
        }
        syncReferenceCanvases();
        syncOverlaySvg(now * 0.001);

        const done = () => {
          renderBusy = false;
          if (renderDirty || needsContinuous) {
            requestRender();
          }
        };

        if (isSoftwareGl) afterDraw(done);
        else done();
      });
    };

    // Imperative 60 FPS projected 2D Canvas renderer for Reference Layers (supports blend modes & opacity!)
    const syncReferenceCanvases = () => {
      const p = propsRef.current;
      const layers = p.referenceLayers;
      if (!layers || layers.length === 0) return;
      const w = mount.clientWidth || 1;
      const h = mount.clientHeight || 1;
      const cam = camRef.current;
      const draft = draftRefLayerRef.current;

      for (let i = 0; i < layers.length; i++) {
        const base = layers[i];
        const layer = draft && draft.id === base.id ? draft : base;
        if (!layer.visible) continue;
        const canvas = refCanvasMapRef.current.get(layer.id);
        if (!canvas) continue;
        const img = refImageCacheRef.current.get(layer.id);
        if (!img) {
          const ctx = canvas.getContext('2d');
          ctx?.clearRect(0, 0, canvas.width, canvas.height);
          continue;
        }
        drawReferenceLayerCanvas(
          canvas,
          layer,
          img,
          cam,
          p.config.radiusKm,
          p.projection,
          w,
          h,
          TAN_HALF_FOV,
        );
      }
    };

    const getActiveEditableRefLayer = (): ReferenceLayer | null => {
      const p = propsRef.current;
      const layers = p.referenceLayers;
      if (!layers || layers.length === 0) return null;
      const draft = draftRefLayerRef.current;
      if (draft) return draft;
      if (p.selectedReferenceId) {
        const found = layers.find((l) => l.id === p.selectedReferenceId);
        if (found && found.visible && !found.locked) return found;
      }
      for (let i = layers.length - 1; i >= 0; i--) {
        if (layers[i].visible && !layers[i].locked) return layers[i];
      }
      return null;
    };

    // Imperative 60 FPS projected SVG overlay for Shipping Lanes, Natural Roads, Settlements, Measure, Lasso & Reference Handles
    const syncOverlaySvg = (elapsedSec: number) => {
      const svg = overlaySvgRef.current;
      if (!svg) return;
      const p = propsRef.current;
      const w = mount.clientWidth || 1;
      const h = mount.clientHeight || 1;
      const cam = camRef.current;

      const mPts = p.measurePoints;
      const mClosed = Boolean(p.measureClosed && mPts.length >= 3);
      const sPts = draftSelectPts ?? p.selectionPoints ?? [];
      const sClosed = draftSelectPts
        ? lassoDragged && draftSelectPts.length >= 3
        : Boolean(p.selectionClosed && sPts.length >= 3);

      const civ = p.civilization;
      const hasShipping = Boolean(p.overlays.shipping && civ && civ.shippingRoutes.length > 0);
      const hasRoads = Boolean(p.overlays.roads && civ && civ.roads.length > 0);
      const hasSettlements = Boolean(p.overlays.settlements && civ && civ.settlements.length > 0);
      const activeRef = p.activeTool === 'reference' ? getActiveEditableRefLayer() : null;

      // Clear previous vector nodes quickly
      projectedCities.length = 0;
      refHandlesRef.current = null;
      while (svg.firstChild) svg.removeChild(svg.firstChild);
      if (
        mPts.length === 0 &&
        sPts.length === 0 &&
        !hasShipping &&
        !hasRoads &&
        !hasSettlements &&
        !activeRef
      ) {
        return;
      }

      const mk = (tag: string, attrs: Record<string, string>) => {
        const el = document.createElementNS(SVG_NS, tag);
        for (const k in attrs) el.setAttribute(k, attrs[k]);
        svg.appendChild(el);
        return el;
      };

      const stylePreset = p.mapStyle ?? p.config.mapStyle ?? 'realistic';
      const isMedieval = stylePreset === 'medieval';
      const isBlueprint = stylePreset === 'blueprint';

      // 0A. Current-Aware Maritime Shipping Lanes (drawn underneath roads & cities)
      if (hasShipping && civ) {
        const trunkStroke = isMedieval
          ? '#2D5270'
          : isBlueprint
            ? '#64E3FF'
            : '#4FD6E8';
        const coastalStroke = isMedieval
          ? '#4D6C82'
          : isBlueprint
            ? '#47B8D6'
            : '#68BDD1';
        const haloStroke = isMedieval ? '#D8C7A2' : '#05101B';

        const orderedSea = [...civ.shippingRoutes].sort((a, b) =>
          a.tier === b.tier ? 0 : a.tier === 'coastal' ? -1 : 1,
        );

        for (const route of orderedSea) {
          if (route.waypoints.length < 2) continue;
          const isTrunk = route.tier === 'trunk';
          const geo = buildProjectedGeodesicPath(
            route.waypoints,
            false,
            cam,
            p.config.radiusKm,
            p.projection,
            w,
            h,
          );
          if (!geo.strokeD) continue;

          if (!isMedieval) {
            mk('path', {
              d: geo.strokeD,
              fill: 'none',
              stroke: haloStroke,
              'stroke-opacity': isTrunk ? '0.46' : '0.32',
              'stroke-width': isTrunk ? '3.4' : '2.2',
              'stroke-linecap': 'round',
              'stroke-linejoin': 'round',
            });
          }

          mk('path', {
            d: geo.strokeD,
            fill: 'none',
            stroke: isTrunk ? trunkStroke : coastalStroke,
            'stroke-opacity': isTrunk ? '0.84' : '0.62',
            'stroke-width': isTrunk ? '1.65' : '1.1',
            'stroke-dasharray': isTrunk ? '7 5' : '3.5 4.5',
            'stroke-linecap': 'round',
            'stroke-linejoin': 'round',
          });

          // Directional chevron(s) along visible midpoints so gyre-following loops read clearly
          const verts = geo.vertices;
          const sampleIndices =
            verts.length >= 10
              ? [Math.floor(verts.length * 0.35), Math.floor(verts.length * 0.68)]
              : [Math.floor(verts.length * 0.5)];
          for (const idx of sampleIndices) {
            const a = verts[Math.max(0, idx - 1)];
            const b = verts[Math.min(verts.length - 1, idx + 1)];
            if (!a?.visible || !b?.visible) continue;
            if (p.projection === 'flat2d' && Math.abs(b.x - a.x) > w * 0.35) continue;
            const dx = b.x - a.x;
            const dy = b.y - a.y;
            const len = Math.hypot(dx, dy);
            if (len < 10) continue;
            const mx = (a.x + b.x) * 0.5;
            const my = (a.y + b.y) * 0.5;
            if (mx < -10 || mx > w + 10 || my < -10 || my > h + 10) continue;
            const ux = dx / len;
            const uy = dy / len;
            const px = -uy;
            const py = ux;
            const sz = isTrunk ? 4.4 : 3.3;
            const tipX = mx + ux * sz;
            const tipY = my + uy * sz;
            const lX = mx - ux * sz * 0.7 + px * sz * 0.65;
            const lY = my - uy * sz * 0.7 + py * sz * 0.65;
            const rX = mx - ux * sz * 0.7 - px * sz * 0.65;
            const rY = my - uy * sz * 0.7 - py * sz * 0.65;
            mk('path', {
              d: `M${lX.toFixed(1)},${lY.toFixed(1)} L${tipX.toFixed(1)},${tipY.toFixed(1)} L${rX.toFixed(1)},${rY.toFixed(1)}`,
              fill: 'none',
              stroke: isTrunk ? trunkStroke : coastalStroke,
              'stroke-opacity': isTrunk ? '0.92' : '0.72',
              'stroke-width': isTrunk ? '1.5' : '1.15',
              'stroke-linecap': 'round',
              'stroke-linejoin': 'round',
            });
          }
        }
      }

      // 0B. Natural Terrain-Aware Land Roads
      if (hasRoads && civ) {
        const isModernEra = civ.era === 'modern' || civ.era === 'industrial';
        const primaryStroke = isMedieval
          ? '#7B3E1D'
          : isBlueprint
            ? '#E6F6FF'
            : isModernEra
              ? '#F3BC5C'
              : '#E4AA56';
        const secondaryStroke = isMedieval
          ? '#9A5B32'
          : isBlueprint
            ? '#9BD5F2'
            : '#CCA063';
        const trackStroke = isMedieval
          ? '#A8744B'
          : isBlueprint
            ? '#74B2D1'
            : '#AE8D64';
        const roadHalo = isMedieval ? '#E7D8B6' : '#080D15';

        const zoomScale =
          cam.altitudeKm < 60
            ? 1.35
            : cam.altitudeKm < 500
              ? 1.15
              : cam.altitudeKm > 5500
                ? 0.85
                : 1.0;

        const orderedRoads = [...civ.roads].sort((a, b) => {
          const rank = (t: string) => (t === 'primary' ? 2 : t === 'secondary' ? 1 : 0);
          return rank(a.tier) - rank(b.tier);
        });

        for (const road of orderedRoads) {
          if (road.waypoints.length < 2) continue;
          if (road.tier === 'track' && cam.altitudeKm > 2800) continue;
          if (road.tier === 'secondary' && cam.altitudeKm > 10500) continue;

          const geo = buildProjectedGeodesicPath(
            road.waypoints,
            false,
            cam,
            p.config.radiusKm,
            p.projection,
            w,
            h,
          );
          if (!geo.strokeD) continue;

          const isPrimary = road.tier === 'primary';
          const isSecondary = road.tier === 'secondary';
          const strokeW = (isPrimary ? 2.1 : isSecondary ? 1.35 : 0.95) * zoomScale;

          mk('path', {
            d: geo.strokeD,
            fill: 'none',
            stroke: roadHalo,
            'stroke-opacity': isPrimary ? '0.68' : isSecondary ? '0.52' : '0.38',
            'stroke-width': (strokeW + (isPrimary ? 2.0 : 1.3)).toFixed(2),
            'stroke-linecap': 'round',
            'stroke-linejoin': 'round',
          });

          const roadAttrs: Record<string, string> = {
            d: geo.strokeD,
            fill: 'none',
            stroke: isPrimary ? primaryStroke : isSecondary ? secondaryStroke : trackStroke,
            'stroke-opacity': isPrimary ? '0.94' : isSecondary ? '0.82' : '0.68',
            'stroke-width': strokeW.toFixed(2),
            'stroke-linecap': 'round',
            'stroke-linejoin': 'round',
          };
          if (road.tier === 'track') {
            roadAttrs['stroke-dasharray'] = '3.2 3.2';
          }
          mk('path', roadAttrs);
        }
      }

      // 0C. Tiered Settlement Markers, Port Anchors & Collision-Avoided Labels
      if (hasSettlements && civ) {
        const totalCount = civ.settlements.length;
        const localFootprintFade = cam.altitudeKm < 26 ? 0.56 : 1.0;
        const selectedId = p.selectedCityId ?? null;

        // Sort so selected city and major tiers win label collision boxes
        const sortedCities = [...civ.settlements].sort((a, b) => {
          if (a.id === selectedId) return -1;
          if (b.id === selectedId) return 1;
          const dp = TIER_PRIORITY[b.tier] - TIER_PRIORITY[a.tier];
          if (dp !== 0) return dp;
          return b.population - a.population;
        });

        const labelBoxes: { x0: number; y0: number; x1: number; y1: number }[] = [];
        const overlapsLabel = (x0: number, y0: number, x1: number, y1: number) => {
          for (let i = 0; i < labelBoxes.length; i++) {
            const b = labelBoxes[i];
            if (!(x1 < b.x0 || x0 > b.x1 || y1 < b.y0 || y0 > b.y1)) return true;
          }
          return false;
        };

        for (const city of sortedCities) {
          const isSelected = city.id === selectedId;
          // Progressive zoom-level clutter filtering
          if (!isSelected) {
            if (city.tier === 'hamlet' && cam.altitudeKm > 1500 && totalCount > 16) continue;
            if (city.tier === 'town' && cam.altitudeKm > 3800 && totalCount > 20) continue;
            if (city.tier === 'city' && cam.altitudeKm > 9200 && totalCount > 26) continue;
          }

          const pr = unitPosToScreenPx(
            city.position,
            cam,
            p.config.radiusKm,
            p.projection,
            w,
            h,
            TAN_HALF_FOV,
          );
          if (!pr.visible || pr.x < -30 || pr.x > w + 30 || pr.y < -30 || pr.y > h + 30) {
            continue;
          }

          const baseR =
            city.tier === 'capital'
              ? 5.2
              : city.tier === 'metropolis'
                ? 4.4
                : city.tier === 'city'
                  ? 3.4
                  : city.tier === 'town'
                    ? 2.6
                    : 2.0;

          projectedCities.push({
            id: city.id,
            x: pr.x,
            y: pr.y,
            r: Math.max(9, baseR + 6),
          });

          const markerOpacity = isSelected ? '1' : localFootprintFade.toFixed(2);
          const inkDark = isMedieval ? '#24180F' : '#070C14';
          const capitalColor = isMedieval ? '#A8381E' : isBlueprint ? '#7CEBFF' : '#F5B84B';
          const cityFill = isMedieval ? '#3A2616' : isBlueprint ? '#E2F7FF' : '#EEF4FC';
          const portRingColor = isMedieval ? '#2A5B7B' : '#38D6EA';

          // Selected target halo
          if (isSelected) {
            mk('circle', {
              cx: pr.x.toFixed(1),
              cy: pr.y.toFixed(1),
              r: (baseR + 5.2).toFixed(1),
              fill: '#38BDF8',
              'fill-opacity': '0.18',
              stroke: '#38BDF8',
              'stroke-width': '1.6',
            });
          }

          // Port harbor accent ring
          if (city.isPort) {
            mk('circle', {
              cx: pr.x.toFixed(1),
              cy: pr.y.toFixed(1),
              r: (baseR + 2.4).toFixed(1),
              fill: 'none',
              stroke: portRingColor,
              'stroke-opacity': isSelected ? '0.96' : (0.82 * localFootprintFade).toFixed(2),
              'stroke-width': '1.35',
              'stroke-dasharray': '3.4 2.2',
            });
          }

          // Tiered city glyph
          if (city.tier === 'capital') {
            mk('circle', {
              cx: pr.x.toFixed(1),
              cy: pr.y.toFixed(1),
              r: baseR.toFixed(1),
              fill: inkDark,
              'fill-opacity': markerOpacity,
              stroke: capitalColor,
              'stroke-opacity': markerOpacity,
              'stroke-width': '1.8',
            });
            mk('circle', {
              cx: pr.x.toFixed(1),
              cy: pr.y.toFixed(1),
              r: '2.1',
              fill: capitalColor,
              'fill-opacity': markerOpacity,
            });
          } else if (city.tier === 'metropolis') {
            mk('circle', {
              cx: pr.x.toFixed(1),
              cy: pr.y.toFixed(1),
              r: baseR.toFixed(1),
              fill: inkDark,
              'fill-opacity': markerOpacity,
              stroke: cityFill,
              'stroke-opacity': markerOpacity,
              'stroke-width': '1.6',
            });
            mk('circle', {
              cx: pr.x.toFixed(1),
              cy: pr.y.toFixed(1),
              r: '1.7',
              fill: cityFill,
              'fill-opacity': markerOpacity,
            });
          } else {
            mk('circle', {
              cx: pr.x.toFixed(1),
              cy: pr.y.toFixed(1),
              r: baseR.toFixed(1),
              fill: cityFill,
              'fill-opacity': markerOpacity,
              stroke: inkDark,
              'stroke-opacity': markerOpacity,
              'stroke-width': '1.3',
            });
          }

          // Collision-avoided label
          const fontSize =
            city.tier === 'capital'
              ? 11.5
              : city.tier === 'metropolis'
                ? 10.5
                : city.tier === 'city'
                  ? 9.8
                  : 9.0;
          const displayName = city.tier === 'capital' ? city.name.toUpperCase() : city.name;
          const estW = displayName.length * fontSize * 0.62 + 8;
          const lx = pr.x + baseR + 5;
          const ly = pr.y + fontSize * 0.34;
          const bx0 = lx - 2;
          const by0 = ly - fontSize;
          const bx1 = lx + estW;
          const by1 = ly + 3;

          if (isSelected || !overlapsLabel(bx0, by0, bx1, by1)) {
            labelBoxes.push({ x0: bx0, y0: by0, x1: bx1, y1: by1 });
            const labelColor = isSelected
              ? '#7DD3FC'
              : isMedieval
                ? '#2B1B10'
                : city.tier === 'capital'
                  ? '#FDE09B'
                  : city.tier === 'metropolis'
                    ? '#F4F8FD'
                    : '#D8E3F2';
            const labelHalo = isMedieval ? '#E8D9B8' : '#060A11';
            const txt = mk('text', {
              x: lx.toFixed(1),
              y: ly.toFixed(1),
              fill: labelColor,
              'font-size': fontSize.toFixed(1),
              'font-family': isMedieval
                ? 'Georgia, Cambria, serif'
                : 'Inter, system-ui, -apple-system, sans-serif',
              'font-weight':
                city.tier === 'capital' || city.tier === 'metropolis' || isSelected ? '600' : '500',
              'letter-spacing': city.tier === 'capital' ? '0.06em' : '0.01em',
              stroke: labelHalo,
              'stroke-width': isMedieval ? '2.6' : '3.0',
              'stroke-linejoin': 'round',
              'paint-order': 'stroke',
            });
            txt.textContent = displayName;
          }
        }
      }

      // 1. Multi-Point Geodesic Measure Polylines & Closed Area Polygon
      if (mPts.length > 0) {
        const unitArr = mPts.map((pt) => pt.unitPos);
        const geo = buildProjectedGeodesicPath(
          unitArr,
          mClosed,
          cam,
          p.config.radiusKm,
          p.projection,
          w,
          h,
        );

        if (mClosed && geo.fillD) {
          mk('path', {
            d: geo.fillD,
            fill: '#F4B44B',
            'fill-opacity': '0.18',
            stroke: 'none',
          });
        }

        if (geo.strokeD) {
          mk('path', {
            d: geo.strokeD,
            fill: 'none',
            stroke: '#060B12',
            'stroke-opacity': '0.72',
            'stroke-width': '4.4',
            'stroke-linecap': 'round',
            'stroke-linejoin': 'round',
          });
          mk('path', {
            d: geo.strokeD,
            fill: 'none',
            stroke: '#F6BE4F',
            'stroke-width': '2.2',
            'stroke-linecap': 'round',
            'stroke-linejoin': 'round',
          });
        }

        // Dashed live rubber-band preview line to cursor while adding measure points
        if (!mClosed && p.activeTool === 'measure' && cursorHovering && cursorUnitPos) {
          const preview = buildProjectedGeodesicPath(
            [unitArr[unitArr.length - 1], cursorUnitPos],
            false,
            cam,
            p.config.radiusKm,
            p.projection,
            w,
            h,
          );
          if (preview.strokeD) {
            mk('path', {
              d: preview.strokeD,
              fill: 'none',
              stroke: '#F6BE4F',
              'stroke-opacity': '0.68',
              'stroke-width': '1.6',
              'stroke-dasharray': '5 4',
            });
          }
        }

        // Magnetic close-snap highlight around Point 1 when >= 3 points
        const v0 = geo.vertices[0];
        if (!mClosed && mPts.length >= 3 && v0?.visible && p.activeTool === 'measure' && cursorHovering) {
          const snapD = Math.hypot(cursorScreenX - v0.x, cursorScreenY - v0.y);
          if (snapD <= 16) {
            mk('circle', {
              cx: v0.x.toFixed(1),
              cy: v0.y.toFixed(1),
              r: '11',
              fill: '#34D399',
              'fill-opacity': '0.24',
              stroke: '#34D399',
              'stroke-width': '2',
            });
          }
        }

        // Numbered vertex handles
        for (let i = 0; i < geo.vertices.length; i++) {
          const v = geo.vertices[i];
          if (!v.visible) continue;
          mk('circle', {
            cx: v.x.toFixed(1),
            cy: v.y.toFixed(1),
            r: i === 0 ? '6.5' : '5.2',
            fill: '#0A1019',
            stroke: '#F6BE4F',
            'stroke-width': '2',
          });
          if (geo.vertices.length <= 18) {
            const txt = mk('text', {
              x: (v.x + 9).toFixed(1),
              y: (v.y - 7).toFixed(1),
              fill: '#FDE6A8',
              'font-size': '10',
              'font-family': 'ui-monospace, monospace',
              'font-weight': '600',
              stroke: '#060A11',
              'stroke-width': '2.4',
              'paint-order': 'stroke',
            });
            txt.textContent = String(i + 1);
          }
        }
      }

      // 2. Krita-Style Lasso Selection Outline (Animated Marching Ants + Translucent Cyan Fill)
      if (sPts.length > 0) {
        const geo = buildProjectedGeodesicPath(
          sPts,
          sClosed,
          cam,
          p.config.radiusKm,
          p.projection,
          w,
          h,
        );

        if (sClosed && geo.fillD) {
          mk('path', {
            d: geo.fillD,
            fill: '#22B8CF',
            'fill-opacity': '0.18',
            stroke: 'none',
          });
        }

        if (geo.strokeD) {
          mk('path', {
            d: geo.strokeD,
            fill: 'none',
            stroke: '#050C14',
            'stroke-opacity': '0.88',
            'stroke-width': '3.0',
            'stroke-linecap': 'round',
            'stroke-linejoin': 'round',
          });
          mk('path', {
            d: geo.strokeD,
            fill: 'none',
            stroke: '#6CEEFF',
            'stroke-width': '1.8',
            'stroke-dasharray': '6 5',
            'stroke-dashoffset': (-(elapsedSec * 26)).toFixed(1),
            'stroke-linecap': 'round',
            'stroke-linejoin': 'round',
          });
        }

        // Rubber-band line during click-to-place polygonal selection
        if (!sClosed && !lassoDragged && p.activeTool === 'select' && cursorHovering && cursorUnitPos) {
          const preview = buildProjectedGeodesicPath(
            [sPts[sPts.length - 1], cursorUnitPos],
            false,
            cam,
            p.config.radiusKm,
            p.projection,
            w,
            h,
          );
          if (preview.strokeD) {
            mk('path', {
              d: preview.strokeD,
              fill: 'none',
              stroke: '#6CEEFF',
              'stroke-opacity': '0.72',
              'stroke-width': '1.5',
              'stroke-dasharray': '4 4',
            });
          }
        }

        // Snap ring on Vertex 1 for polygonal selection closing
        const v0 = geo.vertices[0];
        if (!sClosed && !lassoDragged && sPts.length >= 3 && v0?.visible && p.activeTool === 'select' && cursorHovering) {
          const snapD = Math.hypot(cursorScreenX - v0.x, cursorScreenY - v0.y);
          if (snapD <= 16) {
            mk('circle', {
              cx: v0.x.toFixed(1),
              cy: v0.y.toFixed(1),
              r: '11',
              fill: '#34D399',
              'fill-opacity': '0.24',
              stroke: '#34D399',
              'stroke-width': '2',
            });
          }
        }

        // Corner dots (shown for polygonal selections; omitted for dense freehand strokes so outline stays crisp!)
        if (geo.vertices.length <= 28) {
          for (let i = 0; i < geo.vertices.length; i++) {
            const v = geo.vertices[i];
            if (!v.visible) continue;
            mk('circle', {
              cx: v.x.toFixed(1),
              cy: v.y.toFixed(1),
              r: i === 0 ? '5.2' : '3.8',
              fill: i === 0 ? '#6CEEFF' : '#0A1320',
              stroke: '#6CEEFF',
              'stroke-width': '1.6',
            });
          }
        }
      }

      // 3. Interactive Reference Layer Transform Box, Corner Scale Handles & Rotation Knob
      if (activeRef) {
        const handles = projectReferenceTransformHandles(
          activeRef,
          cam,
          p.config.radiusKm,
          p.projection,
          w,
          h,
          TAN_HALF_FOV,
        );
        refHandlesRef.current = handles;

        for (const d of handles.borderPaths) {
          mk('path', {
            d,
            fill: 'none',
            stroke: '#040912',
            'stroke-opacity': '0.82',
            'stroke-width': '3.0',
          });
          mk('path', {
            d,
            fill: 'none',
            stroke: '#38BDF8',
            'stroke-width': '1.6',
            'stroke-dasharray': '6 4',
          });
        }

        // Center crosshair
        if (handles.center.visible) {
          const cx = handles.center.x;
          const cy = handles.center.y;
          mk('line', {
            x1: (cx - 7).toFixed(1),
            y1: cy.toFixed(1),
            x2: (cx + 7).toFixed(1),
            y2: cy.toFixed(1),
            stroke: '#38BDF8',
            'stroke-width': '1.6',
          });
          mk('line', {
            x1: cx.toFixed(1),
            y1: (cy - 7).toFixed(1),
            x2: cx.toFixed(1),
            y2: (cy + 7).toFixed(1),
            stroke: '#38BDF8',
            'stroke-width': '1.6',
          });
          mk('circle', {
            cx: cx.toFixed(1),
            cy: cy.toFixed(1),
            r: '2.4',
            fill: '#0A1320',
            stroke: '#38BDF8',
            'stroke-width': '1.4',
          });
        }

        // Top rotation stem & knob
        if (handles.rotateKnob.visible) {
          mk('line', {
            x1: handles.rotateKnob.stemX.toFixed(1),
            y1: handles.rotateKnob.stemY.toFixed(1),
            x2: handles.rotateKnob.x.toFixed(1),
            y2: handles.rotateKnob.y.toFixed(1),
            stroke: '#38BDF8',
            'stroke-width': '1.6',
          });
          mk('circle', {
            cx: handles.rotateKnob.x.toFixed(1),
            cy: handles.rotateKnob.y.toFixed(1),
            r: '6.2',
            fill: '#0A1320',
            stroke: '#38BDF8',
            'stroke-width': '2.0',
          });
          mk('circle', {
            cx: handles.rotateKnob.x.toFixed(1),
            cy: handles.rotateKnob.y.toFixed(1),
            r: '2.0',
            fill: '#7DD3FC',
          });
        }

        // 4 corner scale handles
        for (const c of handles.corners) {
          if (!c.visible) continue;
          mk('rect', {
            x: (c.x - 5).toFixed(1),
            y: (c.y - 5).toFixed(1),
            width: '10',
            height: '10',
            rx: '2',
            fill: '#0A1320',
            stroke: '#38BDF8',
            'stroke-width': '1.9',
          });
        }
      }
    };

    requestRenderRef.current = requestRender;

    // Sculpting stamp helper
    const applySculptSample = (unitPos: Vec3, isStart: boolean) => {
      const p = propsRef.current;
      const tool = p.activeTool;
      if (
        tool === 'orbit' ||
        tool === 'measure' ||
        tool === 'select' ||
        tool === 'city' ||
        tool === 'reference'
      ) {
        return;
      }

      const radiusRad = Math.max(1e-6, p.brush.radiusKm / p.config.radiusKm);
      const p0 = isStart || !lastStrokeUnit ? unitPos : lastStrokeUnit;
      const p1 = unitPos;

      // Throttle tiny micro-jitter movements so edit stack stays clean & continuous
      if (!isStart && lastStrokeUnit) {
        const moved = Math.hypot(
          p1.x - p0.x,
          p1.y - p0.y,
          p1.z - p0.z,
        );
        if (moved < radiusRad * 0.24) return;
      }

      // Scale physical delta gracefully with brush size so a 200m brush carves realistic 20-120m valleys
      // instead of 6km vertical spikes, while a 1000km brush builds true continental mountain ranges!
      const scaleReliefFactor = Math.max(
        0.008,
        Math.min(1.0, Math.pow(p.brush.radiusKm / 260, 0.42)),
      );

      let strength = p.brush.strength * 0.28 * scaleReliefFactor;
      if (tool === 'mountain') strength = p.brush.strength * 0.42 * scaleReliefFactor;
      if (tool === 'island') strength = p.brush.strength * 0.48 * Math.max(0.18, scaleReliefFactor);
      if (tool === 'river') strength = p.brush.strength * 0.24 * scaleReliefFactor;
      if (tool === 'crater') strength = p.brush.strength * 0.34 * scaleReliefFactor;
      if (tool === 'smooth') strength = p.brush.strength * 0.45;
      if (tool === 'flatten') {
        if (isStart) {
          const probe = evaluateSurfaceAtPoint(unitPos, p.config, p.tectonicField, p.edits);
          flattenTargetNorm =
            (probe.elevationKm + p.config.climate.seaLevelOffsetKm) /
            Math.max(1, p.tectonicField.maxReliefKm);
        }
        strength = flattenTargetNorm;
      }

      const op: TerrainEditOp = {
        id: `op_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
        kind: tool as EditOpKind,
        p0: { ...p0 },
        p1: { ...p1 },
        radiusRad,
        radiusKm: p.brush.radiusKm,
        strength,
        roughness: p.brush.roughness,
        seed: (Math.random() * 1000) | 0,
        createdAt: Date.now(),
      };

      lastStrokeUnit = { ...unitPos };
      p.onAddEdits([op], !isStart);
      requestRender();
    };

    const handlePointerDown = (e: PointerEvent) => {
      if (e.button === 1) e.preventDefault();
      targetCamRef.current = null;
      velRef.current.lon = 0;
      velRef.current.lat = 0;
      lastDragMoveTime = performance.now();
      const p = propsRef.current;
      const rect = dom.getBoundingClientRect();
      const localX = e.clientX - rect.left;
      const localY = e.clientY - rect.top;
      cursorScreenX = localX;
      cursorScreenY = localY;

      const { x, y, aspect } = getCanvasNdc(e.clientX, e.clientY);
      const pick = screenNdcToSurface(
        x,
        y,
        aspect,
        TAN_HALF_FOV,
        camRef.current,
        p.config.radiusKm,
        p.projection,
      );

      lastClientX = e.clientX;
      lastClientY = e.clientY;
      pointerDownClientX = e.clientX;
      pointerDownClientY = e.clientY;
      pointerDragged = false;
      pendingCityUnit = null;
      dom.setPointerCapture(e.pointerId);

      // Middle-click, Right-click, or Shift+drag always orbits/pans cleanly even while sculpting/selecting!
      const forceOrbit =
        e.button === 1 || e.button === 2 || e.shiftKey || p.activeTool === 'orbit';
      if (forceOrbit) {
        pointerMode = 'orbit';
        return;
      }

      if (p.activeTool === 'city') {
        pendingCityUnit = pick.hit ? pick.unitPos : null;
        pointerMode = 'cityPending';
        return;
      }

      // Direct On-Canvas Reference Layer Transform Tool (Drag to Move, Corners to Scale, Top Knob to Rotate!)
      if (p.activeTool === 'reference') {
        const activeRef = getActiveEditableRefLayer();
        const handles = refHandlesRef.current;

        if (activeRef && handles && handles.layerId === activeRef.id) {
          // 1. Rotation knob hit
          if (
            handles.rotateKnob.visible &&
            handles.center.visible &&
            Math.hypot(localX - handles.rotateKnob.x, localY - handles.rotateKnob.y) <= 15
          ) {
            pointerMode = 'refRotate';
            draftRefLayerRef.current = { ...activeRef };
            refCenterScreenX = handles.center.x;
            refCenterScreenY = handles.center.y;
            refStartRotDeg = activeRef.rotationDeg;
            refStartAngleRad = Math.atan2(
              localY - refCenterScreenY,
              localX - refCenterScreenX,
            );
            lastRefSyncTime = performance.now();
            requestRender();
            return;
          }

          // 2. Corner scale handle hit
          if (handles.center.visible) {
            for (const c of handles.corners) {
              if (c.visible && Math.hypot(localX - c.x, localY - c.y) <= 14) {
                pointerMode = 'refScale';
                draftRefLayerRef.current = { ...activeRef };
                refCenterScreenX = handles.center.x;
                refCenterScreenY = handles.center.y;
                refStartSpanRad = activeRef.spanLatRad;
                refStartDistPx = Math.max(
                  10,
                  Math.hypot(localX - refCenterScreenX, localY - refCenterScreenY),
                );
                lastRefSyncTime = performance.now();
                requestRender();
                return;
              }
            }
          }
        }

        // 3. Click inside active layer or any visible unlocked reference layer to move it
        if (pick.hit && p.referenceLayers && p.referenceLayers.length > 0) {
          let hitLayer: ReferenceLayer | null = null;
          if (activeRef && unitSphereToReferenceUv(activeRef, pick.unitPos).inside) {
            hitLayer = activeRef;
          } else {
            for (let i = p.referenceLayers.length - 1; i >= 0; i--) {
              const cand = p.referenceLayers[i];
              if (!cand.visible || cand.locked) continue;
              if (unitSphereToReferenceUv(cand, pick.unitPos).inside) {
                hitLayer = cand;
                break;
              }
            }
          }

          if (hitLayer) {
            if (p.selectedReferenceId !== hitLayer.id) {
              p.onSelectReferenceLayer?.(hitLayer.id);
            }
            pointerMode = 'refMove';
            draftRefLayerRef.current = { ...hitLayer };
            refStartLat = hitLayer.centerLat;
            refStartLon = hitLayer.centerLon;
            refStartPickLat = Math.asin(Math.max(-1, Math.min(1, pick.unitPos.y)));
            refStartPickLon = Math.atan2(pick.unitPos.z, pick.unitPos.x);
            lastRefSyncTime = performance.now();
            requestRender();
            return;
          }
        }

        // Dragging empty map outside any reference image naturally pans/orbits the planet
        pointerMode = 'orbit';
        return;
      }

      if (p.activeTool === 'measure') {
        if (pick.hit) {
          // Magnetic snap-to-close if clicking near Point 1 with >= 3 points!
          if (!p.measureClosed && p.measurePoints.length >= 3) {
            const p0Px = unitPosToScreenPx(
              p.measurePoints[0].unitPos,
              camRef.current,
              p.config.radiusKm,
              p.projection,
              rect.width || 1,
              rect.height || 1,
              TAN_HALF_FOV,
            );
            if (p0Px.visible && Math.hypot(localX - p0Px.x, localY - p0Px.y) <= 16) {
              p.onMeasureClose?.();
              requestRender();
              return;
            }
          }

          const probe = evaluateSurfaceAtPoint(
            pick.unitPos,
            p.config,
            p.tectonicField,
            p.edits,
          );
          p.onMeasureClick({
            unitPos: pick.unitPos,
            latDeg: probe.latDeg,
            lonDeg: probe.lonDeg,
            elevationKm: probe.elevationKm,
          });
          requestRender();
        }
        return;
      }

      // Krita-Style Lasso Selection Tool (Drag = Freehand Lasso, Click = Polygonal Corners!)
      if (p.activeTool === 'select') {
        if (!pick.hit) {
          pointerMode = 'orbit';
          return;
        }
        const existingPts = p.selectionPoints ?? [];
        const alreadyClosed = Boolean(p.selectionClosed);

        // Snap-to-close polygonal outline if clicking near Vertex 1
        if (!alreadyClosed && existingPts.length >= 3) {
          const p0Px = unitPosToScreenPx(
            existingPts[0],
            camRef.current,
            p.config.radiusKm,
            p.projection,
            rect.width || 1,
            rect.height || 1,
            TAN_HALF_FOV,
          );
          if (p0Px.visible && Math.hypot(localX - p0Px.x, localY - p0Px.y) <= 16) {
            p.onSelectionChange?.(existingPts, true);
            requestRender();
            return;
          }
        }

        pointerMode = 'lasso';
        lassoStartX = localX;
        lassoStartY = localY;
        lassoLastSampleX = localX;
        lassoLastSampleY = localY;
        lassoDragged = false;
        draftSelectPts = alreadyClosed
          ? [pick.unitPos]
          : [...existingPts, pick.unitPos];
        requestRender();
        return;
      }

      // Sculpt mode
      if (pick.hit) {
        pointerMode = 'sculpt';
        lastStrokeUnit = null;
        cursorUnitPos = pick.unitPos;
        cursorHovering = true;
        applySculptSample(pick.unitPos, true);
      } else {
        pointerMode = 'orbit';
      }
    };

    const handlePointerMove = (e: PointerEvent) => {
      const p = propsRef.current;
      const rect = dom.getBoundingClientRect();
      const localX = e.clientX - rect.left;
      const localY = e.clientY - rect.top;
      cursorScreenX = localX;
      cursorScreenY = localY;
      const { x, y, aspect } = getCanvasNdc(e.clientX, e.clientY);

      if (pointerMode === 'cityPending') {
        if (Math.hypot(e.clientX - pointerDownClientX, e.clientY - pointerDownClientY) > 5) {
          pointerMode = 'orbit';
          pointerDragged = true;
          pendingCityUnit = null;
        }
      }

      if (pointerMode === 'orbit') {
        if (Math.hypot(e.clientX - pointerDownClientX, e.clientY - pointerDownClientY) > 5) {
          pointerDragged = true;
        }
        const dxPx = e.clientX - lastClientX;
        const dyPx = e.clientY - lastClientY;
        lastClientX = e.clientX;
        lastClientY = e.clientY;

        const baseCam = targetCamRef.current ?? camRef.current;
        const pixelRad =
          p.projection === 'globe'
            ? ((baseCam.altitudeKm / p.config.radiusKm) * 2 * TAN_HALF_FOV) /
              Math.max(1, rect.height)
            : (2 * altitudeToFlatZoomRad(baseCam.altitudeKm, p.config.radiusKm)) /
              Math.max(1, rect.height);

        const cosLat = Math.max(0.18, Math.cos(baseCam.focusLat));
        const dragGain = p.projection === 'globe' ? 1.12 : 1.0;
        const dLonStep = -(dxPx * pixelRad * dragGain) / cosLat;
        const dLatStep = dyPx * pixelRad * dragGain;

        const nextTarget: CameraViewState = {
          focusLon: normalizeLon(baseCam.focusLon + dLonStep),
          focusLat: clampLat(baseCam.focusLat + dLatStep),
          altitudeKm: baseCam.altitudeKm,
        };
        targetCamRef.current = nextTarget;
        targetCamModeRef.current = 'drag';

        const now = performance.now();
        const moveDt = Math.max(0.008, Math.min(0.08, (now - lastDragMoveTime) * 0.001));
        lastDragMoveTime = now;
        velRef.current.lon = velRef.current.lon * 0.55 + (dLonStep / moveDt) * 0.45;
        velRef.current.lat = velRef.current.lat * 0.55 + (dLatStep / moveDt) * 0.45;

        requestRender();
        return;
      }

      if (
        (pointerMode === 'refScale' || pointerMode === 'refRotate') &&
        draftRefLayerRef.current
      ) {
        const draft = draftRefLayerRef.current;
        if (pointerMode === 'refScale') {
          const curDist = Math.max(
            6,
            Math.hypot(localX - refCenterScreenX, localY - refCenterScreenY),
          );
          const ratio = curDist / Math.max(10, refStartDistPx);
          draft.spanLatRad = Math.max(
            0.00015,
            Math.min(Math.PI * 0.5, refStartSpanRad * ratio),
          );
        } else {
          const curAngle = Math.atan2(
            localY - refCenterScreenY,
            localX - refCenterScreenX,
          );
          let deltaDeg = ((curAngle - refStartAngleRad) * 180) / Math.PI;
          let nextDeg = ((refStartRotDeg + deltaDeg + 540) % 360) - 180;
          // Gentle magnetic snap near cardinal angles (0, ±90, ±180)
          for (const snap of [-180, -90, 0, 90, 180]) {
            if (Math.abs(nextDeg - snap) < 2.2) {
              nextDeg = snap === -180 ? 180 : snap;
              break;
            }
          }
          draft.rotationDeg = Math.round(nextDeg * 10) / 10;
        }
        const now = performance.now();
        if (now - lastRefSyncTime > 85) {
          lastRefSyncTime = now;
          p.onUpdateReferenceLayer?.(draft.id, {
            spanLatRad: draft.spanLatRad,
            rotationDeg: draft.rotationDeg,
          });
        }
        requestRender();
        return;
      }

      const pick = screenNdcToSurface(
        x,
        y,
        aspect,
        TAN_HALF_FOV,
        camRef.current,
        p.config.radiusKm,
        p.projection,
      );

      if (pointerMode === 'refMove' && draftRefLayerRef.current) {
        if (pick.hit) {
          const curLat = Math.asin(Math.max(-1, Math.min(1, pick.unitPos.y)));
          const curLon = Math.atan2(pick.unitPos.z, pick.unitPos.x);
          const dLat = curLat - refStartPickLat;
          const dLon = normalizeLon(curLon - refStartPickLon);
          const draft = draftRefLayerRef.current;
          draft.centerLat = clampLat(refStartLat + dLat);
          draft.centerLon = normalizeLon(refStartLon + dLon);
          const now = performance.now();
          if (now - lastRefSyncTime > 85) {
            lastRefSyncTime = now;
            p.onUpdateReferenceLayer?.(draft.id, {
              centerLat: draft.centerLat,
              centerLon: draft.centerLon,
            });
          }
          requestRender();
        }
        return;
      }

      // Dynamic hover cursor when Reference Transform tool is active
      if (p.activeTool === 'reference' && pointerMode === 'none') {
        const handles = refHandlesRef.current;
        let nextCursor = 'grab';
        if (handles) {
          if (
            handles.rotateKnob.visible &&
            Math.hypot(localX - handles.rotateKnob.x, localY - handles.rotateKnob.y) <= 15
          ) {
            nextCursor = 'grab';
          } else {
            let cornerHit = false;
            for (const c of handles.corners) {
              if (c.visible && Math.hypot(localX - c.x, localY - c.y) <= 14) {
                nextCursor = c.id === 'nw' || c.id === 'se' ? 'nwse-resize' : 'nesw-resize';
                cornerHit = true;
                break;
              }
            }
            if (!cornerHit && pick.hit) {
              const activeRef = getActiveEditableRefLayer();
              if (activeRef && unitSphereToReferenceUv(activeRef, pick.unitPos).inside) {
                nextCursor = 'move';
              }
            }
          }
        }
        dom.style.cursor = nextCursor;
      } else if (dom.style.cursor) {
        dom.style.cursor = '';
      }

      cursorHovering = pick.hit;
      cursorUnitPos = pick.hit ? pick.unitPos : null;

      if (pointerMode === 'lasso' && pick.hit && draftSelectPts) {
        const movedFromStart = Math.hypot(localX - lassoStartX, localY - lassoStartY);
        if (!lassoDragged && movedFromStart > 4) {
          lassoDragged = true;
          // Freehand drag starts a clean continuous freehand loop from the drag origin
          const startOrigin = draftSelectPts[draftSelectPts.length - 1];
          draftSelectPts = [startOrigin, pick.unitPos];
          lassoLastSampleX = localX;
          lassoLastSampleY = localY;
        } else if (lassoDragged) {
          const stepPx = Math.hypot(localX - lassoLastSampleX, localY - lassoLastSampleY);
          if (stepPx >= 3.5) {
            draftSelectPts.push(pick.unitPos);
            lassoLastSampleX = localX;
            lassoLastSampleY = localY;
          }
        }
        requestRender();
      } else if (pointerMode === 'sculpt' && pick.hit) {
        applySculptSample(pick.unitPos, false);
      } else if (
        TOOL_TO_INT[p.activeTool] > 0 ||
        (p.activeTool === 'measure' && p.measurePoints.length > 0 && !p.measureClosed) ||
        (p.activeTool === 'select' && (p.selectionPoints?.length ?? 0) > 0 && !p.selectionClosed)
      ) {
        requestRender();
      }

      // Throttled live surface probe (coordinates, exact GPU elevation, temp, precip, biome, plate, habitability)
      const now = performance.now();
      if (now - lastProbeTime > 55) {
        lastProbeTime = now;
        if (pick.hit) {
          const probe = evaluateSurfaceAtPoint(
            pick.unitPos,
            p.config,
            p.tectonicField,
            p.edits,
          );
          // Match exact GPU elevation when idle so small procedural islands show true land elevation & biome
          if (pointerMode === 'none' && !targetCamRef.current && !isSoftwareGl) {
            const gpuElevKm = sampleGpuElevationKm(localX, localY);
            if (gpuElevKm !== null) {
              const baseTemp = probe.temperatureC + (probe.elevationKm > 0 ? probe.elevationKm * 6.4 : 0);
              probe.elevationKm = gpuElevKm;
              probe.temperatureC = baseTemp - (gpuElevKm > 0 ? gpuElevKm * 6.4 : 0);
              probe.biome = classifyBiome(
                gpuElevKm,
                probe.temperatureC,
                probe.precipitationMm,
                p.tectonicField.maxReliefKm,
              );
            }
          }
          if (p.habitabilityField && probe.elevationKm >= 0) {
            const hf = p.habitabilityField;
            const u = ((probe.lonDeg + 180) / 360) % 1;
            const v = Math.max(0, Math.min(0.9999, (90 - probe.latDeg) / 180));
            const gx = Math.floor((u < 0 ? u + 1 : u) * hf.width) % hf.width;
            const gy = Math.max(0, Math.min(hf.height - 1, Math.floor(v * hf.height)));
            const gi = gy * hf.width + gx;
            probe.habitability = hf.habitability[gi];
            probe.canBePort = hf.isCoast[gi] === 1 || hf.harborScore[gi] > 0.25;
          }
          p.onProbeUpdate(probe);
        } else {
          p.onProbeUpdate(null);
        }
      }
    };

    const findHitCityId = (localX: number, localY: number): string | null => {
      let bestId: string | null = null;
      let bestDist = Infinity;
      for (let i = 0; i < projectedCities.length; i++) {
        const c = projectedCities[i];
        const d = Math.hypot(localX - c.x, localY - c.y);
        if (d <= c.r && d < bestDist) {
          bestDist = d;
          bestId = c.id;
        }
      }
      return bestId;
    };

    const handlePointerUp = (e: PointerEvent) => {
      const p = propsRef.current;
      const rect = dom.getBoundingClientRect();
      const localX = e.clientX - rect.left;
      const localY = e.clientY - rect.top;

      if (pointerMode === 'cityPending') {
        const hitId = findHitCityId(localX, localY);
        if (hitId) {
          p.onSelectCity?.(hitId);
        } else if (pendingCityUnit) {
          // Sample exact pixel elevation from Pass 1 GPU buffer so every visible island/atoll works!
          const gpuElevKm = sampleGpuElevationKm(localX, localY);
          p.onPlaceCity?.(pendingCityUnit, gpuElevKm ?? undefined);
        }
        pendingCityUnit = null;
      } else if (pointerMode === 'orbit') {
        if (!pointerDragged && e.button === 0 && p.activeTool === 'orbit') {
          const hitId = findHitCityId(localX, localY);
          if (hitId) {
            p.onSelectCity?.(hitId);
          } else if (p.selectedCityId) {
            p.onSelectCity?.(null);
          }
          velRef.current.lon = 0;
          velRef.current.lat = 0;
        } else if (pointerDragged) {
          const sinceMoveMs = performance.now() - lastDragMoveTime;
          if (sinceMoveMs > 75 || isSoftwareGl) {
            velRef.current.lon = 0;
            velRef.current.lat = 0;
          } else {
            // Subtle, crisp momentum glide on flick release
            targetCamRef.current = null;
            velRef.current.lon = Math.max(-2.6, Math.min(2.6, velRef.current.lon * 0.42));
            velRef.current.lat = Math.max(-1.8, Math.min(1.8, velRef.current.lat * 0.42));
            requestRender();
          }
        }
        emitCameraChange(camRef.current);
      } else if (
        (pointerMode === 'refMove' ||
          pointerMode === 'refScale' ||
          pointerMode === 'refRotate') &&
        draftRefLayerRef.current
      ) {
        const committed = draftRefLayerRef.current;
        draftRefLayerRef.current = null;
        p.onUpdateReferenceLayer?.(committed.id, {
          centerLat: committed.centerLat,
          centerLon: committed.centerLon,
          spanLatRad: committed.spanLatRad,
          rotationDeg: committed.rotationDeg,
        });
        requestRender();
      } else if (pointerMode === 'lasso' && draftSelectPts) {
        const committed = draftSelectPts;
        const wasFreehand = lassoDragged && committed.length >= 3;
        draftSelectPts = null;
        lassoDragged = false;
        p.onSelectionChange?.(committed, wasFreehand);
        requestRender();
      }
      pointerMode = 'none';
      pointerDragged = false;
      lastStrokeUnit = null;
      try {
        dom.releasePointerCapture(e.pointerId);
      } catch {
        // ignore if not captured
      }
    };

    const handleDoubleClick = () => {
      const p = propsRef.current;
      if (p.activeTool === 'measure' && p.measurePoints.length >= 3 && !p.measureClosed) {
        p.onMeasureClose?.();
        requestRender();
      } else if (
        p.activeTool === 'select' &&
        (p.selectionPoints?.length ?? 0) >= 3 &&
        !p.selectionClosed
      ) {
        p.onSelectionChange?.(p.selectionPoints ?? [], true);
        requestRender();
      }
    };

    const handlePointerLeave = () => {
      if (pointerMode === 'none') {
        cursorHovering = false;
        propsRef.current.onProbeUpdate(null);
        requestRender();
      }
    };

    const handleWheel = (e: WheelEvent) => {
      e.preventDefault();
      velRef.current.lon = 0;
      velRef.current.lat = 0;
      const p = propsRef.current;
      const baseCam =
        targetCamRef.current && targetCamModeRef.current === 'wheel'
          ? { ...targetCamRef.current }
          : { ...camRef.current };

      // Smooth logarithmic zoom across 5 orders of magnitude: 0.22 km (220 m!) up to 3.6 * radiusKm
      const delta = Math.max(-180, Math.min(180, e.deltaY));
      const factor = Math.exp(delta * 0.00145);
      const minAltKm = 0.22;
      const maxAltKm = p.config.radiusKm * 3.6;

      const nextAlt = Math.max(minAltKm, Math.min(maxAltKm, baseCam.altitudeKm * factor));

      // Anchor zoom smoothly toward cursor point so zooming into an island or valley stays dead-center!
      const { x, y, aspect } = getCanvasNdc(e.clientX, e.clientY);
      const before = screenNdcToSurface(x, y, aspect, TAN_HALF_FOV, baseCam, p.config.radiusKm, p.projection);
      const nextCam: CameraViewState = {
        focusLat: baseCam.focusLat,
        focusLon: baseCam.focusLon,
        altitudeKm: nextAlt,
      };
      if (before.hit && factor < 1.0) {
        const after = screenNdcToSurface(x, y, aspect, TAN_HALF_FOV, nextCam, p.config.radiusKm, p.projection);
        if (after.hit) {
          const bLat = Math.asin(Math.max(-1, Math.min(1, before.unitPos.y)));
          const bLon = Math.atan2(before.unitPos.z, before.unitPos.x);
          const aLat = Math.asin(Math.max(-1, Math.min(1, after.unitPos.y)));
          const aLon = Math.atan2(after.unitPos.z, after.unitPos.x);
          nextCam.focusLat = clampLat(nextCam.focusLat + (bLat - aLat) * 0.65);
          nextCam.focusLon = normalizeLon(nextCam.focusLon + normalizeLon(bLon - aLon) * 0.65);
        }
      }

      if (isSoftwareGl) {
        camRef.current = nextCam;
        targetCamRef.current = null;
        emitCameraChange(nextCam);
        if (p.brush.autoScaleWithZoom) {
          p.onBrushAutoScale(Math.max(0.05, Math.min(2500, nextAlt * 0.095)));
        }
      } else {
        targetCamRef.current = nextCam;
        targetCamModeRef.current = 'wheel';
      }

      requestRender();
    };

    const handleContextMenu = (e: MouseEvent) => e.preventDefault();
    const handleMouseDown = (e: MouseEvent) => {
      if (e.button === 1) e.preventDefault();
    };
    const handleAuxClick = (e: MouseEvent) => {
      if (e.button === 1) e.preventDefault();
    };

    const handleResize = () => {
      if (!mount) return;
      const w = mount.clientWidth || 1;
      const h = mount.clientHeight || 1;
      if (renderer && elevRT) {
        const pr = renderer.getPixelRatio();
        renderer.setSize(w, h, false);
        elevRT.setSize(
          Math.max(1, Math.round(w * pr)),
          Math.max(1, Math.round(h * pr)),
        );
      } else if (softwareRenderer) {
        softwareRenderer.setSize(w, h);
      }
      requestRender();
    };

    const handleContextLost = (e: Event) => {
      e.preventDefault();
      setWebglError('WebGL rendering context was interrupted. Waiting to restore...');
    };
    const handleContextRestored = () => {
      setWebglError(null);
      syncTectonicTextures(true);
      syncHabitabilityTexture();
      requestRender();
    };

    dom.addEventListener('pointerdown', handlePointerDown);
    dom.addEventListener('pointermove', handlePointerMove);
    dom.addEventListener('pointerup', handlePointerUp);
    dom.addEventListener('pointercancel', handlePointerUp);
    dom.addEventListener('pointerleave', handlePointerLeave);
    dom.addEventListener('dblclick', handleDoubleClick);
    dom.addEventListener('wheel', handleWheel, { passive: false });
    dom.addEventListener('mousedown', handleMouseDown);
    dom.addEventListener('auxclick', handleAuxClick);
    dom.addEventListener('contextmenu', handleContextMenu);
    if (renderer) {
      dom.addEventListener('webglcontextlost', handleContextLost);
      dom.addEventListener('webglcontextrestored', handleContextRestored);
    }

    const ro = new ResizeObserver(handleResize);
    ro.observe(mount);

    requestRender();

    return () => {
      disposed = true;
      cancelAnimationFrame(frameId);
      clearTimeout(frameId);
      ro.disconnect();
      dom.removeEventListener('pointerdown', handlePointerDown);
      dom.removeEventListener('pointermove', handlePointerMove);
      dom.removeEventListener('pointerup', handlePointerUp);
      dom.removeEventListener('pointercancel', handlePointerUp);
      dom.removeEventListener('pointerleave', handlePointerLeave);
      dom.removeEventListener('dblclick', handleDoubleClick);
      dom.removeEventListener('wheel', handleWheel);
      dom.removeEventListener('mousedown', handleMouseDown);
      dom.removeEventListener('auxclick', handleAuxClick);
      dom.removeEventListener('contextmenu', handleContextMenu);
      dom.removeEventListener('webglcontextlost', handleContextLost);
      dom.removeEventListener('webglcontextrestored', handleContextRestored);

      quadGeo?.dispose();
      elevMaterial?.dispose();
      surfaceMaterial?.dispose();
      civMaterial?.dispose();
      elevRT?.dispose();
      editsTex.dispose();
      polysTex.dispose();
      polyEdgesTex.dispose();
      riversTex.dispose();
      atollsTex.dispose();
      citiesTex.dispose();
      if (habTex) habTex.dispose();
      if (tectonicTex) tectonicTex.dispose();
      if (plateColorTex) plateColorTex.dispose();
      if (boundaryTex) boundaryTex.dispose();
      if (currentsTex) currentsTex.dispose();
      renderer?.dispose();
      if (dom.parentElement === mount) {
        mount.removeChild(dom);
      }
    };
  }, [retryNonce]);

  const cursorClass =
    props.activeTool === 'orbit' || props.activeTool === 'reference'
      ? 'cursor-grab active:cursor-grabbing'
      : 'cursor-crosshair';

  const handleDragOver = (e: React.DragEvent<HTMLDivElement>) => {
    if (!props.onImportReferenceFile) return;
    if (Array.from(e.dataTransfer.types).includes('Files')) {
      e.preventDefault();
      e.dataTransfer.dropEffect = 'copy';
      if (!isDragOverFile) setIsDragOverFile(true);
    }
  };

  const handleDragLeave = (e: React.DragEvent<HTMLDivElement>) => {
    if (e.currentTarget.contains(e.relatedTarget as Node | null)) return;
    setIsDragOverFile(false);
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragOverFile(false);
    if (!props.onImportReferenceFile) return;
    const files = Array.from(e.dataTransfer.files);
    const imgFile = files.find((f) => f.type.startsWith('image/'));
    if (imgFile) {
      props.onImportReferenceFile(imgFile);
    }
  };

  const visibleRefLayers = (props.referenceLayers ?? []).filter((l) => l.visible);

  return (
    <div
      ref={containerRef}
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
      className={`relative isolate w-full h-full select-none overflow-hidden bg-[#06090F] ${cursorClass}`}
    >
      {/* Reference Layer Canvases share stacking context with WebGL/2D planet canvas so CSS mix-blend-mode blends directly with terrain */}
      {visibleRefLayers.map((layer) => (
        <canvas
          key={layer.id}
          ref={(el) => {
            if (el) {
              refCanvasMapRef.current.set(layer.id, el);
            } else {
              refCanvasMapRef.current.delete(layer.id);
            }
          }}
          className="pointer-events-none absolute inset-0 h-full w-full"
          style={{
            opacity: layer.opacity,
            mixBlendMode: layer.blendMode,
          }}
        />
      ))}
      <svg
        ref={overlaySvgRef}
        className="pointer-events-none absolute inset-0 z-10 h-full w-full overflow-hidden"
      />
      {isDragOverFile && (
        <div className="pointer-events-none absolute inset-3 z-30 flex items-center justify-center rounded-xl border-2 border-dashed border-[#38BDF8] bg-[#071525]/80 backdrop-blur-xs">
          <div className="rounded-lg border border-[#22B8CF]/50 bg-[#0A1320]/95 px-5 py-3 text-center shadow-2xl">
            <p className="text-sm font-semibold text-white">
              Drop image to add Reference Layer
            </p>
            <p className="mt-0.5 text-xs text-[#8CA4C0]">
              PNG, JPG, WebP, or SVG — drag, scale, rotate &amp; adjust opacity on the map
            </p>
          </div>
        </div>
      )}
      {renderBackend === 'software2d' && !webglError && (
        <div className="absolute right-3 top-3 z-20 flex items-center gap-2 rounded-md border border-[#1E2C42] bg-[#0B111C]/90 px-2.5 py-1.5 text-[11px] text-[#9FB2C8] backdrop-blur-sm">
          <span>Software 2D Mode (WebGL disabled by browser)</span>
          <button
            type="button"
            onClick={() => setRetryNonce((n) => n + 1)}
            className="rounded bg-[#1B2B42] px-2 py-0.5 font-medium text-[#5CE1F6] transition-colors hover:bg-[#253A57]"
          >
            Retry WebGL
          </button>
        </div>
      )}
      {webglError && (
        <div className="absolute inset-0 z-30 flex items-center justify-center bg-[#06090F]/95 p-6 text-center">
          <div className="max-w-sm space-y-3 rounded-md border border-[#1E2C42] bg-[#0B111C] p-5">
            <p className="text-sm font-medium text-[#E6EDF7]">{webglError}</p>
            <div className="flex items-center justify-center gap-2">
              <button
                type="button"
                onClick={() => setRetryNonce((n) => n + 1)}
                className="rounded-md bg-[#22B8CF] px-3.5 py-1.5 text-xs font-semibold text-[#06131A] transition-colors hover:bg-[#3CE0F6]"
              >
                Retry Renderer
              </button>
              <button
                type="button"
                onClick={() => window.location.reload()}
                className="rounded-md border border-[#243652] bg-[#101A2B] px-3.5 py-1.5 text-xs font-medium text-[#CFE0F4] transition-colors hover:bg-[#192842]"
              >
                Reload Page
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
});
