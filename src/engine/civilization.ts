import type {
  CivilizationEra,
  CivilizationState,
  PlanetConfig,
  RoadRoute,
  RoadTier,
  Settlement,
  SettlementTier,
  ShippingRoute,
  ShippingTier,
  TerrainEditOp,
  Vec3,
} from '../types/planet';
import { CURRENTS_GRID_H, CURRENTS_GRID_W, evalMacroSurfaceDelta } from './hydrology';
import { geodesicDistanceKm, slerpUnit } from './mathSphere';
import { mulberry32 } from './noise';
import {
  classifyBiome,
  evaluateSurfaceAtPoint,
  latLonToUnit,
  sampleTectonicGrid,
  type TectonicField,
  unitToLatLon,
} from './tectonics';

export const HAB_GRID_W = 256;
export const HAB_GRID_H = 128;

export interface EraProfile {
  id: CivilizationEra;
  label: string;
  shortLabel: string;
  description: string;
  popMultiplier: number;
  urbanRadiusMul: number;
  slopePenalty: number;
  highElevPenalty: number;
  riverCrossPenalty: number;
  harshBiomePenalty: number;
  coastalCabotageWeight: number;
  currentWeight: number;
  shipSpeed: number;
  maxSeaLegKm: number;
  maxLandLegKm: number;
  allowAsymmetricGyres: boolean;
}

export const ERA_PROFILES: Record<CivilizationEra, EraProfile> = {
  ancient: {
    id: 'ancient',
    label: 'Ancient',
    shortLabel: 'Ancient',
    description: 'River valleys, coastal galleys, and pass-hugging caravan roads',
    popMultiplier: 0.08,
    urbanRadiusMul: 0.44,
    slopePenalty: 30,
    highElevPenalty: 7.5,
    riverCrossPenalty: 5.2,
    harshBiomePenalty: 6.0,
    coastalCabotageWeight: 3.6,
    currentWeight: 0.78,
    shipSpeed: 1.0,
    maxSeaLegKm: 3400,
    maxLandLegKm: 3600,
    allowAsymmetricGyres: true,
  },
  sail: {
    id: 'sail',
    label: 'Age of Sail',
    shortLabel: 'Sail',
    description: 'Global ports riding ocean gyres and mercantile trade roads',
    popMultiplier: 0.25,
    urbanRadiusMul: 0.66,
    slopePenalty: 22,
    highElevPenalty: 5.4,
    riverCrossPenalty: 3.8,
    harshBiomePenalty: 4.5,
    coastalCabotageWeight: 0.45,
    currentWeight: 1.42,
    shipSpeed: 1.15,
    maxSeaLegKm: 10500,
    maxLandLegKm: 5200,
    allowAsymmetricGyres: true,
  },
  industrial: {
    id: 'industrial',
    label: 'Industrial',
    shortLabel: 'Industrial',
    description: 'Rail corridors, steamship trunks, and dense manufacturing hubs',
    popMultiplier: 0.58,
    urbanRadiusMul: 0.88,
    slopePenalty: 14,
    highElevPenalty: 3.4,
    riverCrossPenalty: 2.0,
    harshBiomePenalty: 2.8,
    coastalCabotageWeight: 0.14,
    currentWeight: 0.40,
    shipSpeed: 1.65,
    maxSeaLegKm: 15000,
    maxLandLegKm: 7500,
    allowAsymmetricGyres: false,
  },
  modern: {
    id: 'modern',
    label: 'Modern',
    shortLabel: 'Modern',
    description: 'Megacities, paved highways, and great-circle container lanes',
    popMultiplier: 1.0,
    urbanRadiusMul: 1.12,
    slopePenalty: 9,
    highElevPenalty: 2.1,
    riverCrossPenalty: 1.2,
    harshBiomePenalty: 1.75,
    coastalCabotageWeight: 0.05,
    currentWeight: 0.14,
    shipSpeed: 2.35,
    maxSeaLegKm: 21000,
    maxLandLegKm: 9800,
    allowAsymmetricGyres: false,
  },
};

export interface HabitabilityField {
  width: number;
  height: number;
  /** Packed RGBA32F for GPU Habitability overlay: R=habitability, G=harborScore, B=riverProx, A=isLand */
  rgbaData: Float32Array;
  elevKm: Float32Array;
  slope: Float32Array;
  tempC: Float32Array;
  precipMm: Float32Array;
  riverProx: Float32Array;
  riverOrder: Uint8Array;
  harborScore: Float32Array;
  isCoast: Uint8Array;
  passScore: Float32Array;
  habitability: Float32Array;
  /** 128 x 64 ocean navigation grid aligned 1:1 with tectonicField.currentsData */
  oceanW: number;
  oceanH: number;
  oceanNav: Uint8Array;
  oceanBasinId: Int32Array;
  oceanBasinSizes: Map<number, number>;
  oceanDistToCoast: Uint8Array;
}

export interface SiteAssessment {
  isLand: boolean;
  habitability: number;
  harborScore: number;
  canBePort: boolean;
  harborPos?: Vec3;
  riverProx: number;
  siteTraits: string[];
  elevationKm: number;
  temperatureC: number;
  precipitationMm: number;
  biome: string;
}

export function createDefaultCivilizationState(): CivilizationState {
  return {
    era: 'sail',
    density: 0.55,
    autoReroute: true,
    settlements: [],
    roads: [],
    shippingRoutes: [],
  };
}

export function formatPopulation(pop: number): string {
  if (pop >= 1_000_000_000) return `${(pop / 1_000_000_000).toFixed(2)}B`;
  if (pop >= 10_000_000) return `${(pop / 1_000_000).toFixed(1)}M`;
  if (pop >= 1_000_000) return `${(pop / 1_000_000).toFixed(2)}M`;
  if (pop >= 10_000) return `${Math.round(pop / 1_000)}k`;
  if (pop >= 1_000) return `${(pop / 1_000).toFixed(1)}k`;
  return `${Math.round(pop)}`;
}

export function computeUrbanRadiusKm(
  population: number,
  tier: SettlementTier,
  era: CivilizationEra,
): number {
  const eraMul = ERA_PROFILES[era].urbanRadiusMul;
  const tierFloor: Record<SettlementTier, number> = {
    hamlet: 0.6,
    town: 1.4,
    city: 3.4,
    metropolis: 8.5,
    capital: 11.5,
  };
  const popBased = Math.pow(Math.max(1500, population) / 1400, 0.42) * 0.42 * eraMul;
  return Math.max(tierFloor[tier] * eraMul, Math.min(34, popBased));
}

export function suggestTierFromPopulation(pop: number, era: CivilizationEra): SettlementTier {
  const m = ERA_PROFILES[era].popMultiplier;
  const norm = pop / Math.max(0.05, m);
  if (norm >= 3_800_000) return 'capital';
  if (norm >= 1_300_000) return 'metropolis';
  if (norm >= 220_000) return 'city';
  if (norm >= 35_000) return 'town';
  return 'hamlet';
}

export function defaultPopulationForTier(
  tier: SettlementTier,
  era: CivilizationEra,
  habitability: number,
): number {
  const m = ERA_PROFILES[era].popMultiplier;
  const habBoost = 0.65 + 0.75 * clamp(habitability, 0.1, 1.0);
  const base: Record<SettlementTier, number> = {
    hamlet: 14_000,
    town: 95_000,
    city: 520_000,
    metropolis: 2_400_000,
    capital: 6_200_000,
  };
  return Math.max(800, Math.round((base[tier] * m * habBoost) / 100) * 100);
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function wrapX(x: number, w: number): number {
  const r = x % w;
  return r < 0 ? r + w : r;
}

function unitToGrid(p: Vec3, w: number, h: number): { gx: number; gy: number } {
  const { latRad, lonRad } = unitToLatLon(p);
  const u = (lonRad / (Math.PI * 2) + 0.5) % 1;
  const v = clamp(0.5 - latRad / Math.PI, 0, 0.999999);
  const gx = wrapX(Math.floor((u < 0 ? u + 1 : u) * w), w);
  const gy = clamp(Math.floor(v * h), 0, h - 1);
  return { gx, gy };
}

function gridToUnit(gx: number, gy: number, w: number, h: number): Vec3 {
  const u = (gx + 0.5) / w;
  const v = (gy + 0.5) / h;
  const lonRad = (u - 0.5) * Math.PI * 2;
  const latRad = (0.5 - v) * Math.PI;
  return latLonToUnit(latRad, lonRad);
}

// ---------------------------------------------------------------------------
// Geography-Aware Procedural Settlement Name Generator
// ---------------------------------------------------------------------------
const NAME_PREFIXES_GENERAL = [
  'Aurel', 'Valen', 'Kor', 'Thal', 'Vesp', 'Cald', 'Sarm', 'Oren', 'Bel', 'Mar',
  'Sol', 'Drak', 'Elv', 'Nyr', 'Tars', 'Lyr', 'Casp', 'Hal', 'Vyr', 'Keld',
  'Zeph', 'Alv', 'Bram', 'Cyren', 'Dorn', 'Fael', 'Gald', 'Hesp', 'Ilv', 'Jor',
  'Kael', 'Lorn', 'Myr', 'Nor', 'Ostr', 'Pel', 'Quen', 'Rael', 'Syl', 'Tor',
  'Ulm', 'Vael', 'Wren', 'Xan', 'Yor', 'Zel', 'Ast', 'Cor', 'Est', 'Ver',
];

const NAME_SUFFIXES_INLAND = [
  'ia', 'on', 'is', 'ara', 'en', 'or', 'um', 'eth', 'os', 'al', 'ir', 'an', 'ed',
];

const NAME_SUFFIXES_PORT = [
  'haven', 'port', 'bay', 'harbor', 'quay', 'mere', 'reach', 'point', 'mouth', 'cove',
];

const NAME_SUFFIXES_RIVER = [
  'ford', 'bridge', 'vale', 'delta', 'water', 'dale', 'bend', 'run', 'bank',
];

const NAME_SUFFIXES_HIGHLAND = [
  'pass', 'gate', 'crest', 'hold', 'watch', 'crag', 'ridge', 'peak',
];

const NAME_SUFFIXES_ARID = [
  'oasis', 'wells', 'sands', 'mir', 'dara', 'zahr', 'qad', 'sul',
];

export function generateSettlementName(
  rng: () => number,
  traits: string[],
  isPort: boolean,
  usedNames: Set<string>,
): string {
  const isRiver = traits.some((t) => t.includes('River') || t.includes('Estuary'));
  const isPass = traits.some((t) => t.includes('Pass') || t.includes('Highland'));
  const isArid = traits.some((t) => t.includes('Oasis') || t.includes('Arid'));

  for (let attempt = 0; attempt < 40; attempt++) {
    const p1 = NAME_PREFIXES_GENERAL[Math.floor(rng() * NAME_PREFIXES_GENERAL.length)];
    let candidate = '';
    const roll = rng();

    if (isPort && roll < 0.48) {
      if (roll < 0.16) {
        const s = NAME_SUFFIXES_INLAND[Math.floor(rng() * NAME_SUFFIXES_INLAND.length)];
        candidate = `Port ${p1}${s}`;
      } else {
        const s = NAME_SUFFIXES_PORT[Math.floor(rng() * NAME_SUFFIXES_PORT.length)];
        candidate = `${p1}${s}`;
      }
    } else if (isPass && roll < 0.55) {
      const s = NAME_SUFFIXES_HIGHLAND[Math.floor(rng() * NAME_SUFFIXES_HIGHLAND.length)];
      candidate = `${p1}${s}`;
    } else if (isArid && roll < 0.52) {
      const s = NAME_SUFFIXES_ARID[Math.floor(rng() * NAME_SUFFIXES_ARID.length)];
      candidate = `${p1}${s}`;
    } else if (isRiver && roll < 0.45) {
      const s = NAME_SUFFIXES_RIVER[Math.floor(rng() * NAME_SUFFIXES_RIVER.length)];
      candidate = `${p1}${s}`;
    } else {
      const s = NAME_SUFFIXES_INLAND[Math.floor(rng() * NAME_SUFFIXES_INLAND.length)];
      candidate = `${p1}${s}`;
    }

    if (!usedNames.has(candidate)) {
      usedNames.add(candidate);
      return candidate;
    }
  }

  const fallback = `New ${NAME_PREFIXES_GENERAL[Math.floor(rng() * NAME_PREFIXES_GENERAL.length)]} ${usedNames.size + 1}`;
  usedNames.add(fallback);
  return fallback;
}

// ---------------------------------------------------------------------------
// 1. Multi-Factor Habitability, Harbor & Navigation Grid Builder (256 x 128)
// ---------------------------------------------------------------------------
export function buildHabitabilityField(
  config: PlanetConfig,
  field: TectonicField,
  edits: TerrainEditOp[],
): HabitabilityField {
  const W = HAB_GRID_W;
  const H = HAB_GRID_H;
  const N = W * H;

  const elevKm = new Float32Array(N);
  const slope = new Float32Array(N);
  const tempC = new Float32Array(N);
  const precipMm = new Float32Array(N);
  const riverProx = new Float32Array(N);
  const riverOrder = new Uint8Array(N);
  const harborScore = new Float32Array(N);
  const isCoast = new Uint8Array(N);
  const passScore = new Float32Array(N);
  const habitability = new Float32Array(N);
  const stressAbs = new Float32Array(N);
  const rgbaData = new Float32Array(N * 4);

  const hasEdits = edits.length > 0;
  const seaOffsetKm = config.climate.seaLevelOffsetKm;
  const tiltFactor = 1.0 + (config.climate.axialTiltDeg - 23.4) * 0.004;

  // Pre-compute edit centers & bounding radii for super-fast per-cell skip
  const editBounds = hasEdits
    ? edits.map((op) => {
        const c = op.polyCenter ?? op.p0;
        const r =
          (op.polyBoundRad ?? op.radiusRad) +
          (op.edgeSoftnessRad ?? 0.02) * 2.5 +
          Math.hypot(op.p1.x - op.p0.x, op.p1.y - op.p0.y, op.p1.z - op.p0.z);
        return { cx: c.x, cy: c.y, cz: c.z, rSq: r * r };
      })
    : [];

  // Step 1: Sample live terrain elevation (including user edits!), climate, and tectonic stress
  for (let y = 0; y < H; y++) {
    const v = (y + 0.5) / H;
    const latRad = (0.5 - v) * Math.PI;
    const cosLat = Math.cos(latRad);
    const sinLat = Math.sin(latRad);
    const ty = clamp(Math.floor(v * field.height), 0, field.height - 1);
    const baseTempLat =
      -26.0 +
      57.0 * Math.pow(Math.max(0, cosLat), 0.78 * tiltFactor) * config.climate.solarFlux +
      (config.climate.greenhouse - 1.0) * 18.0;

    for (let x = 0; x < W; x++) {
      const idx = y * W + x;
      const u = (x + 0.5) / W;
      const lonRad = (u - 0.5) * Math.PI * 2;
      const p: Vec3 = {
        x: cosLat * Math.cos(lonRad),
        y: sinLat,
        z: cosLat * Math.sin(lonRad),
      };

      const tx = wrapX(Math.floor(u * field.width), field.width);
      const tIdx = (ty * field.width + tx) * 4;
      const baseElev = field.rgbaData[tIdx];
      const stress = field.rgbaData[tIdx + 1];
      const precipNorm = field.rgbaData[tIdx + 3];

      let eKm: number;
      if (hasEdits) {
        let nearEdit = false;
        for (let k = 0; k < editBounds.length; k++) {
          const eb = editBounds[k];
          const dx = p.x - eb.cx;
          const dy = p.y - eb.cy;
          const dz = p.z - eb.cz;
          if (dx * dx + dy * dy + dz * dz <= eb.rSq) {
            nearEdit = true;
            break;
          }
        }
        if (nearEdit) {
          const probe = evaluateSurfaceAtPoint(p, config, field, edits);
          eKm = probe.elevationKm;
        } else {
          const eNorm = baseElev + evalMacroSurfaceDelta(p, baseElev, stress, field.seedOff);
          eKm = eNorm * field.maxReliefKm - seaOffsetKm;
        }
      } else {
        const eNorm = baseElev + evalMacroSurfaceDelta(p, baseElev, stress, field.seedOff);
        eKm = eNorm * field.maxReliefKm - seaOffsetKm;
      }

      elevKm[idx] = eKm;
      stressAbs[idx] = Math.abs(stress);
      tempC[idx] = baseTempLat - Math.max(0, eKm) * 6.4;
      precipMm[idx] = clamp(precipNorm * 2650.0 * config.climate.moisture, 20, 4200);
    }
  }

  // Step 2: Rasterize live rivers onto grid & diffuse freshwater access across floodplains
  for (let i = 0; i < field.rivers.length; i++) {
    const seg = field.rivers[i];
    const order = Math.max(1, Math.min(4, seg.order));
    const mid: Vec3 = {
      x: (seg.p0.x + seg.p1.x) * 0.5,
      y: (seg.p0.y + seg.p1.y) * 0.5,
      z: (seg.p0.z + seg.p1.z) * 0.5,
    };
    const pts = [seg.p0, mid, seg.p1];
    for (let k = 0; k < pts.length; k++) {
      const { gx, gy } = unitToGrid(pts[k], W, H);
      const idx = gy * W + gx;
      if (order > riverOrder[idx]) riverOrder[idx] = order;
      const strength = clamp(0.48 + order * 0.14, 0, 1);
      if (strength > riverProx[idx]) riverProx[idx] = strength;
    }
  }

  // 3-pass anisotropic freshwater floodplain diffusion
  const riverBuf = new Float32Array(N);
  for (let pass = 0; pass < 3; pass++) {
    riverBuf.set(riverProx);
    const decay = pass === 0 ? 0.72 : pass === 1 ? 0.58 : 0.45;
    for (let y = 1; y < H - 1; y++) {
      for (let x = 0; x < W; x++) {
        const idx = y * W + x;
        if (elevKm[idx] < 0) continue;
        const xL = wrapX(x - 1, W);
        const xR = wrapX(x + 1, W);
        const bestN = Math.max(
          riverBuf[y * W + xL],
          riverBuf[y * W + xR],
          riverBuf[(y - 1) * W + x],
          riverBuf[(y + 1) * W + x],
        );
        const nextVal = bestN * decay;
        if (nextVal > riverProx[idx]) riverProx[idx] = nextVal;
      }
    }
  }

  // Step 3: Build full 256 x 128 strict water-only ocean navigation mask + connected ocean basins + distance to coast
  const OW = W;
  const OH = H;
  const ON = OW * OH;
  const oceanNav = new Uint8Array(ON);
  const oceanBasinId = new Int32Array(ON).fill(-1);
  const oceanBasinSizes = new Map<number, number>();
  const oceanDistToCoast = new Uint8Array(ON).fill(255);

  for (let oy = 0; oy < OH; oy++) {
    for (let ox = 0; ox < OW; ox++) {
      const idx = oy * OW + ox;
      // Strictly below sea level with a slight coastal shoal clearance so land is NEVER marked navigable
      if (elevKm[idx] < -0.025) {
        oceanNav[idx] = 1;
      }
    }
  }

  // Flood fill navigable ocean basins
  const bfsQueue = new Int32Array(ON);
  let nextBasin = 0;
  for (let i = 0; i < ON; i++) {
    if (oceanNav[i] === 0 || oceanBasinId[i] !== -1) continue;
    let head = 0;
    let tail = 0;
    bfsQueue[tail++] = i;
    oceanBasinId[i] = nextBasin;
    let size = 0;
    while (head < tail) {
      const cur = bfsQueue[head++];
      size++;
      const cx = cur % OW;
      const cy = (cur - cx) / OW;
      const nbs = [
        cy * OW + wrapX(cx - 1, OW),
        cy * OW + wrapX(cx + 1, OW),
        cy > 0 ? (cy - 1) * OW + cx : -1,
        cy < OH - 1 ? (cy + 1) * OW + cx : -1,
      ];
      for (let k = 0; k < 4; k++) {
        const nb = nbs[k];
        if (nb >= 0 && oceanNav[nb] === 1 && oceanBasinId[nb] === -1) {
          oceanBasinId[nb] = nextBasin;
          bfsQueue[tail++] = nb;
        }
      }
    }
    oceanBasinSizes.set(nextBasin, size);
    nextBasin++;
  }

  // Multi-source BFS for ocean distance-to-coast (powers Ancient coastal cabotage!)
  let dHead = 0;
  let dTail = 0;
  for (let oy = 0; oy < OH; oy++) {
    for (let ox = 0; ox < OW; ox++) {
      const oIdx = oy * OW + ox;
      if (oceanNav[oIdx] === 0) continue;
      let touchesLand = false;
      for (let dy = -1; dy <= 1 && !touchesLand; dy++) {
        const ny = oy + dy;
        if (ny < 0 || ny >= OH) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const nx = wrapX(ox + dx, OW);
          if (oceanNav[ny * OW + nx] === 0) {
            touchesLand = true;
            break;
          }
        }
      }
      if (touchesLand) {
        oceanDistToCoast[oIdx] = 0;
        bfsQueue[dTail++] = oIdx;
      }
    }
  }
  while (dHead < dTail) {
    const cur = bfsQueue[dHead++];
    const nextD = Math.min(250, oceanDistToCoast[cur] + 1);
    const cx = cur % OW;
    const cy = (cur - cx) / OW;
    const nbs = [
      cy * OW + wrapX(cx - 1, OW),
      cy * OW + wrapX(cx + 1, OW),
      cy > 0 ? (cy - 1) * OW + cx : -1,
      cy < OH - 1 ? (cy + 1) * OW + cx : -1,
    ];
    for (let k = 0; k < 4; k++) {
      const nb = nbs[k];
      if (nb >= 0 && oceanNav[nb] === 1 && nextD < oceanDistToCoast[nb]) {
        oceanDistToCoast[nb] = nextD;
        bfsQueue[dTail++] = nb;
      }
    }
  }

  // Step 4: Compute slope, mountain pass saddles, harbor quality, and final Habitability Index
  const cellLatKm = (Math.PI * config.radiusKm) / H;

  for (let y = 0; y < H; y++) {
    const v = (y + 0.5) / H;
    const latRad = (0.5 - v) * Math.PI;
    const cosLat = Math.max(0.12, Math.cos(latRad));
    const cellLonKm = ((2 * Math.PI * config.radiusKm) / W) * cosLat;
    const yU = Math.max(0, y - 1);
    const yD = Math.min(H - 1, y + 1);

    for (let x = 0; x < W; x++) {
      const idx = y * W + x;
      const e = elevKm[idx];
      if (e < 0) {
        rgbaData[idx * 4 + 0] = 0;
        rgbaData[idx * 4 + 1] = 0;
        rgbaData[idx * 4 + 2] = 0;
        rgbaData[idx * 4 + 3] = 0;
        continue;
      }

      const xL = wrapX(x - 1, W);
      const xR = wrapX(x + 1, W);
      const eL = elevKm[y * W + xL];
      const eR = elevKm[y * W + xR];
      const eU = elevKm[yU * W + x];
      const eD = elevKm[yD * W + x];

      const gxSlope = (eR - eL) / Math.max(1, 2 * cellLonKm);
      const gySlope = (eD - eU) / Math.max(1, 2 * cellLatKm);
      const slp = Math.hypot(gxSlope, gySlope);
      slope[idx] = slp;

      // Mountain pass saddle detector (lower than 2 opposite highland neighbors, higher than orthogonal valleys)
      let pass = 0;
      if (e > 0.45 && e < 3.0) {
        const nsHigh = Math.min(eU, eD) - e;
        const ewLow = e - Math.max(eL, eR);
        const ewHigh = Math.min(eL, eR) - e;
        const nsLow = e - Math.max(eU, eD);
        if (nsHigh > 0.16 && ewLow > 0.04) pass = clamp((nsHigh + ewLow) * 1.4, 0, 1);
        else if (ewHigh > 0.16 && nsLow > 0.04) pass = clamp((ewHigh + nsLow) * 1.4, 0, 1);
      }
      passScore[idx] = pass;

      // Coastal shelter & navigable harbor check
      let waterNeighbors = 0;
      let touchesNavigableOcean = false;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = clamp(y + dy, 0, H - 1);
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = wrapX(x + dx, W);
          if (elevKm[ny * W + nx] < 0) {
            waterNeighbors++;
            const bId = oceanBasinId[ny * OW + nx];
            if (bId >= 0 && (oceanBasinSizes.get(bId) ?? 0) >= 20) {
              touchesNavigableOcean = true;
            }
          }
        }
      }

      let harbor = 0;
      if (waterNeighbors > 0 && touchesNavigableOcean) {
        isCoast[idx] = 1;
        // Sheltered bays/coves have 2..5 water neighbors (surrounded partially by land)
        const shelter =
          waterNeighbors >= 2 && waterNeighbors <= 5
            ? 0.82
            : waterNeighbors === 1
              ? 0.92 // narrow inlet / fjord / river mouth!
              : 0.56; // exposed peninsula / open headland
        const gentleCoast = 1.0 - smoothstep(0.015, 0.085, slp);
        const lowCoast = 1.0 - smoothstep(0.18, 0.95, e);
        const estuaryBonus = riverProx[idx] > 0.45 ? 0.34 * riverProx[idx] : 0;
        harbor = clamp(shelter * (0.45 + 0.55 * gentleCoast) * (0.4 + 0.6 * lowCoast) + estuaryBonus, 0, 1);
      }
      harborScore[idx] = harbor;

      // 1. Freshwater Access Score (30%)
      const rP = riverProx[idx];
      const freshwaterScore = clamp(
        rP * 0.85 + (isCoast[idx] ? 0.24 : 0) + smoothstep(320, 1150, precipMm[idx]) * 0.28,
        0,
        1,
      );

      // 2. Climate Comfort & Arable Growing Season (25%)
      const tC = tempC[idx];
      const tempScore =
        tC < 16
          ? smoothstep(-8, 13, tC)
          : 1.0 - smoothstep(23, 40, tC) * 0.72;
      const rainScore =
        precipMm[idx] < 1100
          ? smoothstep(90, 820, precipMm[idx])
          : 1.0 - smoothstep(2200, 4000, precipMm[idx]) * 0.35;
      // Oasis rescue: rivers cutting through dry deserts create Nile/Mesopotamia belts!
      const effectiveRain = Math.max(rainScore, rP * 0.88);
      const climateScore = clamp(tempScore * (0.28 + 0.72 * effectiveRain), 0, 1);

      // 3. Topography & Arable Slope (20%)
      const elevComfort = 1.0 - smoothstep(0.65, 3.6, e);
      const slopeComfort = 1.0 - smoothstep(0.012, 0.075, slp);
      const topoScore = clamp(elevComfort * 0.58 + slopeComfort * 0.42 + pass * 0.26, 0, 1);

      // 4. Coastal / Harbor Bonus (15%)
      const coastScore = clamp(harbor * 0.95 + (isCoast[idx] ? 0.15 : 0), 0, 1);

      // 5. Resource / Foothill Affinity (10%)
      const resourceScore = clamp(
        smoothstep(0.10, 0.55, stressAbs[idx]) * (1.0 - smoothstep(1.8, 4.2, e)) * 0.85 +
          pass * 0.35,
        0,
        1,
      );

      // Combine factors with realistic survival gates (extreme cold or extreme cliffs cap habitability)
      const freezeGate = smoothstep(-14, -1.5, tC);
      const alpineGate = 1.0 - smoothstep(3.8, 6.2, e);
      const rawHab =
        freshwaterScore * 0.30 +
        climateScore * 0.26 +
        topoScore * 0.20 +
        coastScore * 0.15 +
        resourceScore * 0.09;

      // Extra synergy for classic historical cradles: river estuaries & fertile coastal floodplains
      const estuarySynergy = isCoast[idx] && rP > 0.52 && tC > 4 ? 0.14 : 0;
      const hVal = clamp((rawHab + estuarySynergy) * freezeGate * alpineGate, 0, 1);
      habitability[idx] = hVal;

      rgbaData[idx * 4 + 0] = hVal;
      rgbaData[idx * 4 + 1] = harbor;
      rgbaData[idx * 4 + 2] = rP;
      rgbaData[idx * 4 + 3] = 1.0;
    }
  }

  return {
    width: W,
    height: H,
    rgbaData,
    elevKm,
    slope,
    tempC,
    precipMm,
    riverProx,
    riverOrder,
    harborScore,
    isCoast,
    passScore,
    habitability,
    oceanW: OW,
    oceanH: OH,
    oceanNav,
    oceanBasinId,
    oceanBasinSizes,
    oceanDistToCoast,
  };
}

/**
 * Finds the exact nearest coastal water point (harbor anchor) within a short coastal radius.
 */
export function findNearestHarborAnchor(
  p: Vec3,
  config: PlanetConfig,
  field: TectonicField,
  edits: TerrainEditOp[],
  hab: HabitabilityField,
  isSmallIsland = false,
): { harborPos: Vec3; oceanBasinId: number } | null {
  const { gx, gy } = unitToGrid(p, hab.width, hab.height);
  const OW = hab.oceanW;
  const OH = hab.oceanH;
  const minBasinCells = OW >= 200 ? 20 : 6;

  // If site sits on a small procedural island whose coarse grid cell is already navigable ocean,
  // anchor the harbor right next to the island in that navigable ocean basin!
  if (isSmallIsland) {
    const ox0 = Math.floor((gx / hab.width) * OW);
    const oy0 = Math.floor((gy / hab.height) * OH);
    const curBasin = hab.oceanBasinId[oy0 * OW + ox0];
    if (curBasin >= 0 && (hab.oceanBasinSizes.get(curBasin) ?? 0) >= minBasinCells) {
      return { harborPos: p, oceanBasinId: curBasin };
    }
  }

  let bestOceanDist = Infinity;
  let bestOceanPos: Vec3 | null = null;
  let bestBasin = -1;

  // Search up to 4 grid cells (~280 km) around the site for navigable ocean water
  for (let dy = -4; dy <= 4; dy++) {
    const ny = clamp(gy + dy, 0, hab.height - 1);
    for (let dx = -4; dx <= 4; dx++) {
      const nx = wrapX(gx + dx, hab.width);
      const idx = ny * hab.width + nx;
      if (hab.elevKm[idx] >= -0.025) continue;

      const ox = Math.floor((nx / hab.width) * OW);
      const oy = Math.floor((ny / hab.height) * OH);
      const bId = hab.oceanBasinId[oy * OW + ox];
      if (bId < 0 || (hab.oceanBasinSizes.get(bId) ?? 0) < minBasinCells) continue;

      const wp = gridToUnit(nx, ny, hab.width, hab.height);
      const d = Math.hypot(wp.x - p.x, wp.y - p.y, wp.z - p.z);
      if (d < bestOceanDist) {
        bestOceanDist = d;
        bestOceanPos = wp;
        bestBasin = bId;
      }
    }
  }

  if (!bestOceanPos || bestBasin < 0) return null;

  // Binary search along great circle from p (land) to bestOceanPos (water) to snap cleanly just offshore
  let lo = 0.0;
  let hi = 1.0;
  let waterPt = bestOceanPos;
  for (let iter = 0; iter < 8; iter++) {
    const mid = (lo + hi) * 0.5;
    const candidate = slerpUnit(p, bestOceanPos, mid);
    const probe = evaluateSurfaceAtPoint(candidate, config, field, edits);
    if (probe.elevationKm < -0.015) {
      hi = mid;
      waterPt = candidate;
    } else {
      lo = mid;
    }
  }

  // Ensure harbor anchor is within ~250 km of the settlement
  if (geodesicDistanceKm(p, waterPt, config.radiusKm) > Math.max(240, config.radiusKm * 0.04)) {
    return null;
  }

  return { harborPos: waterPt, oceanBasinId: bestBasin };
}

/**
 * Evaluates a single exact point on the globe for manual city placement or hover telemetry.
 * Optional `overrideElevKm` passes the pixel-exact GPU elevation so cities can be founded on
 * any visible fractal island, coral atoll, or finely sculpted landmass!
 */
export function assessSettlementSite(
  p: Vec3,
  config: PlanetConfig,
  field: TectonicField,
  edits: TerrainEditOp[],
  hab: HabitabilityField,
  overrideElevKm?: number,
): SiteAssessment {
  const probe = evaluateSurfaceAtPoint(p, config, field, edits);
  const { gx, gy } = unitToGrid(p, hab.width, hab.height);
  const idx = gy * hab.width + gx;

  const effectiveElevKm =
    overrideElevKm !== undefined && Number.isFinite(overrideElevKm)
      ? overrideElevKm
      : probe.elevationKm;
  const isLand = effectiveElevKm >= 0;
  const isSmallProceduralIsland = isLand && (probe.elevationKm < 0 || hab.elevKm[idx] < 0);

  // Recalculate exact temperature & biome when GPU elevation overrides coarse CPU shelf depth
  let temperatureC = probe.temperatureC;
  if (overrideElevKm !== undefined && Number.isFinite(overrideElevKm)) {
    const baseTemp = probe.temperatureC + (probe.elevationKm > 0 ? probe.elevationKm * 6.4 : 0);
    temperatureC = baseTemp - (effectiveElevKm > 0 ? effectiveElevKm * 6.4 : 0);
  }
  const biome =
    overrideElevKm !== undefined && Number.isFinite(overrideElevKm)
      ? classifyBiome(effectiveElevKm, temperatureC, probe.precipitationMm, field.maxReliefKm)
      : probe.biome;

  let hVal = isLand ? hab.habitability[idx] : 0;
  if (isSmallProceduralIsland && hVal < 0.22) {
    // Compute realistic maritime island habitability from climate + elevation
    const tempScore =
      temperatureC < 16
        ? smoothstep(-8, 13, temperatureC)
        : 1.0 - smoothstep(23, 40, temperatureC) * 0.72;
    const rainScore =
      probe.precipitationMm < 1100
        ? smoothstep(90, 820, probe.precipitationMm)
        : 1.0 - smoothstep(2200, 4000, probe.precipitationMm) * 0.35;
    const elevScore = 1.0 - smoothstep(1.2, 3.8, effectiveElevKm);
    hVal = clamp(0.24 + 0.44 * tempScore * (0.35 + 0.65 * rainScore) * elevScore, 0.22, 0.82);
  }

  const rP = hab.riverProx[idx];
  const hScore = isSmallProceduralIsland ? Math.max(hab.harborScore[idx], 0.68) : hab.harborScore[idx];
  const pass = hab.passScore[idx];

  const harborHit = isLand
    ? findNearestHarborAnchor(p, config, field, edits, hab, isSmallProceduralIsland)
    : null;
  const canBePort = Boolean(isLand && harborHit);

  const traits: string[] = [];
  if (isSmallProceduralIsland && canBePort) traits.push('Island Harbor');
  else if (canBePort && rP > 0.45) traits.push('River Estuary');
  else if (canBePort && hScore >= 0.62) traits.push('Sheltered Bay');
  else if (canBePort) traits.push('Coastal Harbor');

  if (!traits.includes('River Estuary') && rP > 0.42) traits.push('River Valley');
  if (pass > 0.25) traits.push('Mountain Pass');
  if (probe.precipitationMm < 240 && rP > 0.32) traits.push('Desert Oasis');
  else if (effectiveElevKm > 1.65) traits.push('Highlands');
  else if (hab.slope[idx] < 0.018 && hVal > 0.55) traits.push('Fertile Plains');

  if (traits.length === 0) {
    traits.push(isLand ? biome : 'Open Ocean');
  }

  return {
    isLand,
    habitability: hVal,
    harborScore: Math.max(hScore, canBePort ? 0.35 : 0),
    canBePort,
    harborPos: harborHit?.harborPos,
    riverProx: rP,
    siteTraits: traits.slice(0, 3),
    elevationKm: effectiveElevKm,
    temperatureC,
    precipitationMm: probe.precipitationMm,
    biome,
  };
}

// ---------------------------------------------------------------------------
// 2. Fast Binary Min-Heap for Spherical A* Pathfinding
// ---------------------------------------------------------------------------
class MinHeap {
  private nodes: number[] = [];
  private scores: number[] = [];

  get size(): number {
    return this.nodes.length;
  }

  push(node: number, score: number): void {
    const nodes = this.nodes;
    const scores = this.scores;
    let i = nodes.length;
    nodes.push(node);
    scores.push(score);
    while (i > 0) {
      const parent = (i - 1) >> 1;
      if (scores[parent] <= score) break;
      nodes[i] = nodes[parent];
      scores[i] = scores[parent];
      i = parent;
    }
    nodes[i] = node;
    scores[i] = score;
  }

  pop(): number {
    const nodes = this.nodes;
    const scores = this.scores;
    const top = nodes[0];
    const lastNode = nodes.pop()!;
    const lastScore = scores.pop()!;
    if (nodes.length > 0) {
      let i = 0;
      const len = nodes.length;
      while (true) {
        const left = (i << 1) + 1;
        const right = left + 1;
        let smallest = i;
        if (left < len && scores[left] < lastScore) smallest = left;
        if (
          right < len &&
          scores[right] < (smallest === i ? lastScore : scores[smallest])
        ) {
          smallest = right;
        }
        if (smallest === i) break;
        nodes[i] = nodes[smallest];
        scores[i] = scores[smallest];
        i = smallest;
      }
      nodes[i] = lastNode;
      scores[i] = lastScore;
    }
    return top;
  }
}

// Geodesic Chaikin corner-cutting smoothing so A* grid lines become natural sweeping curves
function smoothSphericalPath(pts: Vec3[], passes = 2): Vec3[] {
  if (pts.length <= 2) return pts;
  let cur = pts;
  for (let p = 0; p < passes; p++) {
    const next: Vec3[] = [cur[0]];
    for (let i = 0; i < cur.length - 1; i++) {
      const a = cur[i];
      const b = cur[i + 1];
      if (i > 0) next.push(slerpUnit(a, b, 0.25));
      if (i < cur.length - 2) next.push(slerpUnit(a, b, 0.75));
    }
    next.push(cur[cur.length - 1]);
    cur = next;
  }

  // Decimate near-collinear interior points to keep JSON/SVG super lightweight
  if (cur.length <= 18) return cur;
  const out: Vec3[] = [cur[0]];
  const step = Math.max(1, Math.floor(cur.length / 42));
  for (let i = step; i < cur.length - 1; i += step) {
    out.push(cur[i]);
  }
  out.push(cur[cur.length - 1]);
  return out;
}

function measurePathKm(pts: Vec3[], radiusKm: number): number {
  let total = 0;
  for (let i = 0; i < pts.length - 1; i++) {
    total += geodesicDistanceKm(pts[i], pts[i + 1], radiusKm);
  }
  return total;
}

// ---------------------------------------------------------------------------
// 3. Natural Terrain-Aware Land Road Network (Spherical Weighted A*)
// ---------------------------------------------------------------------------
export function buildRoadNetwork(
  settlements: Settlement[],
  era: CivilizationEra,
  config: PlanetConfig,
  hab: HabitabilityField,
): RoadRoute[] {
  if (settlements.length < 2) return [];

  const profile = ERA_PROFILES[era];
  const W = hab.width;
  const H = hab.height;
  const N = W * H;

  // Flood-fill connected land components (allowing 1-cell narrow fordable straits if shallow)
  const landComp = new Int32Array(N).fill(-1);
  const queue = new Int32Array(N);
  let nextComp = 0;
  for (let i = 0; i < N; i++) {
    if (hab.elevKm[i] < 0 || landComp[i] !== -1) continue;
    let head = 0;
    let tail = 0;
    queue[tail++] = i;
    landComp[i] = nextComp;
    while (head < tail) {
      const cur = queue[head++];
      const cx = cur % W;
      const cy = (cur - cx) / W;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = cy + dy;
        if (ny < 0 || ny >= H) continue;
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = wrapX(cx + dx, W);
          const nb = ny * W + nx;
          if (hab.elevKm[nb] >= 0 && landComp[nb] === -1) {
            landComp[nb] = nextComp;
            queue[tail++] = nb;
          }
        }
      }
    }
    nextComp++;
  }

  // Map each settlement to nearest valid land cell
  const cityCells = settlements.map((s) => {
    const { gx, gy } = unitToGrid(s.position, W, H);
    let bestIdx = gy * W + gx;
    if (hab.elevKm[bestIdx] < 0) {
      for (let r = 1; r <= 2; r++) {
        let found = false;
        for (let dy = -r; dy <= r && !found; dy++) {
          const ny = clamp(gy + dy, 0, H - 1);
          for (let dx = -r; dx <= r; dx++) {
            const nx = wrapX(gx + dx, W);
            const idx = ny * W + nx;
            if (hab.elevKm[idx] >= 0) {
              bestIdx = idx;
              found = true;
              break;
            }
          }
        }
        if (found) break;
      }
    }
    return {
      settlement: s,
      cellIdx: bestIdx,
      comp: landComp[bestIdx],
    };
  });

  // Group cities by landmass component and select MST + gravity trade edges
  const byComp = new Map<number, number[]>();
  for (let i = 0; i < cityCells.length; i++) {
    const c = cityCells[i].comp;
    if (c < 0) continue;
    const arr = byComp.get(c);
    if (arr) arr.push(i);
    else byComp.set(c, [i]);
  }

  const pairKeys = new Set<string>();
  const pairs: { a: number; b: number; priority: number }[] = [];

  const addPair = (a: number, b: number, priority: number) => {
    const lo = Math.min(a, b);
    const hi = Math.max(a, b);
    const key = `${lo}_${hi}`;
    if (pairKeys.has(key)) return;
    pairKeys.add(key);
    pairs.push({ a: lo, b: hi, priority });
  };

  for (const indices of byComp.values()) {
    if (indices.length < 2) continue;

    // 1. Minimum Spanning Tree on landmass (Prim's algorithm) so every settlement connects cleanly
    const inTree = new Set<number>([indices[0]]);
    while (inTree.size < indices.length) {
      let bestU = -1;
      let bestV = -1;
      let bestD = Infinity;
      for (const u of inTree) {
        for (const v of indices) {
          if (inTree.has(v)) continue;
          const d = geodesicDistanceKm(
            settlements[u].position,
            settlements[v].position,
            config.radiusKm,
          );
          if (d < bestD) {
            bestD = d;
            bestU = u;
            bestV = v;
          }
        }
      }
      if (bestV === -1) break;
      inTree.add(bestV);
      if (bestD <= profile.maxLandLegKm * 1.4) {
        const popSum = settlements[bestU].population + settlements[bestV].population;
        addPair(bestU, bestV, popSum / Math.max(200, bestD));
      }
    }

    // 2. Gravity-model trade corridors between major cities & coastal ports
    const scoredExtras: { a: number; b: number; score: number }[] = [];
    for (let i = 0; i < indices.length; i++) {
      for (let j = i + 1; j < indices.length; j++) {
        const u = indices[i];
        const v = indices[j];
        const key = `${Math.min(u, v)}_${Math.max(u, v)}`;
        if (pairKeys.has(key)) continue;
        const d = geodesicDistanceKm(
          settlements[u].position,
          settlements[v].position,
          config.radiusKm,
        );
        if (d > profile.maxLandLegKm) continue;
        const portBoost = settlements[u].isPort || settlements[v].isPort ? 1.35 : 1.0;
        const score =
          (Math.sqrt(settlements[u].population) * Math.sqrt(settlements[v].population) * portBoost) /
          Math.pow(Math.max(150, d), 1.55);
        scoredExtras.push({ a: u, b: v, score });
      }
    }
    scoredExtras.sort((x, y) => y.score - x.score);
    const maxExtras = Math.min(scoredExtras.length, Math.ceil(indices.length * 0.65));
    for (let k = 0; k < maxExtras; k++) {
      addPair(scoredExtras[k].a, scoredExtras[k].b, scoredExtras[k].score);
    }
  }

  // Route highest-priority trunk corridors FIRST so secondary roads merge into them!
  pairs.sort((a, b) => b.priority - a.priority);
  const cappedPairs = pairs.slice(0, 125);

  const cellLatKm = (Math.PI * config.radiusKm) / H;
  const latCosTable = new Float32Array(H);
  for (let y = 0; y < H; y++) {
    const lat = (0.5 - (y + 0.5) / H) * Math.PI;
    latCosTable[y] = Math.max(0.14, Math.cos(lat));
  }

  // Reusable A* buffers (zero per-route allocation!)
  const gScore = new Float32Array(N);
  const parent = new Int32Array(N);
  const visitedStamp = new Int32Array(N);
  const roadTrafficGrid = new Uint16Array(N);
  let stamp = 0;

  const DIRS = [
    [-1, 0], [1, 0], [0, -1], [0, 1],
    [-1, -1], [1, -1], [-1, 1], [1, 1],
  ];

  const rawRoutes: {
    fromId: string;
    toId: string;
    cells: number[];
    baseWeight: number;
  }[] = [];

  for (let pIdx = 0; pIdx < cappedPairs.length; pIdx++) {
    const pair = cappedPairs[pIdx];
    const startCell = cityCells[pair.a].cellIdx;
    const goalCell = cityCells[pair.b].cellIdx;
    if (startCell === goalCell) continue;

    const goalPos = settlements[pair.b].position;
    stamp++;
    const heap = new MinHeap();
    visitedStamp[startCell] = stamp;
    gScore[startCell] = 0;
    parent[startCell] = -1;
    heap.push(startCell, 0);

    let found = false;
    let expansions = 0;
    const maxExpansions = 14000;

    while (heap.size > 0 && expansions < maxExpansions) {
      const cur = heap.pop();
      if (cur === goalCell) {
        found = true;
        break;
      }
      expansions++;

      const curG = gScore[cur];
      const cx = cur % W;
      const cy = (cur - cx) / W;
      const eCur = hab.elevKm[cur];
      const rCur = hab.riverOrder[cur];
      const cellLonKm = ((2 * Math.PI * config.radiusKm) / W) * latCosTable[cy];

      for (let d = 0; d < 8; d++) {
        const dx = DIRS[d][0];
        const dy = DIRS[d][1];
        const ny = cy + dy;
        if (ny < 1 || ny >= H - 1) continue;
        const nx = wrapX(cx + dx, W);
        const nb = ny * W + nx;

        const eNb = hab.elevKm[nb];
        if (eNb < 0) continue; // strict land road

        const stepKm = Math.hypot(dx * cellLonKm, dy * cellLatKm);
        const grade = Math.abs(eNb - eCur) / Math.max(12, stepKm);

        // 1. Slope & climb cost (avoids steep ridges, seeks mountain passes!)
        let costMul = 1.0 + profile.slopePenalty * Math.pow(grade, 1.55);

        // 2. High alpine altitude penalty
        if (eNb > 1.8) {
          costMul += profile.highElevPenalty * Math.pow((eNb - 1.8) / 2.2, 1.8);
        }

        // 3. Freshwater river valley attraction (follow water!)
        const rProx = hab.riverProx[nb];
        costMul *= 1.0 - 0.30 * rProx;

        // 4. Gentle coastal plain corridor attraction
        if (hab.isCoast[nb] === 1 && hab.slope[nb] < 0.025) {
          costMul *= 0.84;
        }

        // 5. Mountain pass bonus
        if (hab.passScore[nb] > 0.2) {
          costMul *= 0.78;
        }

        // 6. Wide river crossing bridge/ford penalty (encourage staying on one bank until needed)
        const rNb = hab.riverOrder[nb];
        if (rNb >= 2 && rCur === 0 && nb !== goalCell) {
          costMul += (profile.riverCrossPenalty * rNb) / Math.max(40, stepKm) * 40;
        }

        // 7. Harsh desert / polar tundra penalty (unless river oasis!)
        const precip = hab.precipMm[nb];
        const tC = hab.tempC[nb];
        if (precip < 180 && rProx < 0.32) {
          costMul += profile.harshBiomePenalty * (1 - precip / 180);
        }
        if (tC < -5) {
          costMul += profile.harshBiomePenalty * clamp((-5 - tC) / 14, 0, 1.4);
        }

        // 8. Existing highway sharing discount -> organic converging road network!
        if (roadTrafficGrid[nb] > 0) {
          costMul *= 0.56;
        }

        const nextG = curG + stepKm * Math.max(0.32, costMul);
        if (visitedStamp[nb] !== stamp || nextG < gScore[nb]) {
          visitedStamp[nb] = stamp;
          gScore[nb] = nextG;
          parent[nb] = cur;

          // Admissible spherical heuristic (weighted gently for crisp fast convergence)
          const nbPos = gridToUnit(nx, ny, W, H);
          const hDist =
            Math.hypot(nbPos.x - goalPos.x, nbPos.y - goalPos.y, nbPos.z - goalPos.z) *
            config.radiusKm *
            0.55;
          heap.push(nb, nextG + hDist);
        }
      }
    }

    if (!found) continue;

    // Reconstruct cell path
    const cells: number[] = [];
    let c = goalCell;
    while (c !== -1) {
      cells.push(c);
      roadTrafficGrid[c] = Math.min(65000, roadTrafficGrid[c] + 1);
      c = parent[c];
    }
    cells.reverse();

    const sA = settlements[pair.a];
    const sB = settlements[pair.b];
    const isMajorPair =
      sA.tier === 'capital' ||
      sB.tier === 'capital' ||
      sA.tier === 'metropolis' ||
      sB.tier === 'metropolis';

    rawRoutes.push({
      fromId: sA.id,
      toId: sB.id,
      cells,
      baseWeight: isMajorPair ? 2 : 1,
    });
  }

  // Convert cell paths to smooth spherical polylines and classify road hierarchy
  const routes: RoadRoute[] = [];
  const cityById = new Map(settlements.map((s) => [s.id, s]));

  for (let i = 0; i < rawRoutes.length; i++) {
    const rr = rawRoutes[i];
    const sA = cityById.get(rr.fromId)!;
    const sB = cityById.get(rr.toId)!;

    let trafficSum = 0;
    const rawPts: Vec3[] = [sA.position];
    for (let k = 1; k < rr.cells.length - 1; k++) {
      const idx = rr.cells[k];
      trafficSum += roadTrafficGrid[idx];
      const cx = idx % W;
      const cy = (idx - cx) / W;
      rawPts.push(gridToUnit(cx, cy, W, H));
    }
    rawPts.push(sB.position);

    const avgTraffic = rr.cells.length > 2 ? trafficSum / (rr.cells.length - 2) : 1;
    const traffic = Math.round(avgTraffic * rr.baseWeight);
    const tier: RoadTier =
      traffic >= 3 || (sA.tier === 'capital' && sB.tier !== 'hamlet') || (sB.tier === 'capital' && sA.tier !== 'hamlet')
        ? 'primary'
        : traffic >= 2 || sA.tier === 'metropolis' || sB.tier === 'metropolis' || (sA.tier === 'city' && sB.tier === 'city')
          ? 'secondary'
          : 'track';

    const waypoints = smoothSphericalPath(rawPts, 2);
    const lengthKm = measurePathKm(waypoints, config.radiusKm);

    routes.push({
      id: `road_${rr.fromId}_${rr.toId}`,
      fromId: rr.fromId,
      toId: rr.toId,
      tier,
      waypoints,
      lengthKm,
      traffic,
    });
  }

  return routes;
}

// Fast exact ocean elevation lookup used by water-safe shipping smoother
function sampleSeaElevKm(
  p: Vec3,
  config: PlanetConfig,
  field: TectonicField,
  edits: TerrainEditOp[],
): number {
  if (edits.length > 0) {
    return evaluateSurfaceAtPoint(p, config, field, edits).elevationKm;
  }
  const s = sampleTectonicGrid(field, p);
  const delta = evalMacroSurfaceDelta(p, s.elev, s.stress, field.seedOff);
  const seaShiftNorm = config.climate.seaLevelOffsetKm / Math.max(1, field.maxReliefKm);
  return (s.elev + delta - seaShiftNorm) * field.maxReliefKm;
}

function sampleOceanCurrent(
  ox: number,
  oy: number,
  OW: number,
  OH: number,
  field: TectonicField,
): { vx: number; vy: number } {
  const cw = field.currentsW || CURRENTS_GRID_W;
  const ch = field.currentsH || CURRENTS_GRID_H;
  const u = (ox + 0.5) / OW;
  const v = (oy + 0.5) / OH;
  const fx = (((u * cw - 0.5) % cw) + cw) % cw;
  const fy = clamp(v * ch - 0.5, 0, ch - 1.0001);
  const x0 = Math.floor(fx);
  const y0 = Math.floor(fy);
  const x1 = (x0 + 1) % cw;
  const y1 = Math.min(ch - 1, y0 + 1);
  const tx = fx - x0;
  const ty = fy - y0;
  const cd = field.currentsData;
  const i00 = (y0 * cw + x0) * 4;
  const i10 = (y0 * cw + x1) * 4;
  const i01 = (y1 * cw + x0) * 4;
  const i11 = (y1 * cw + x1) * 4;
  const vx = (cd[i00] + (cd[i10] - cd[i00]) * tx) * (1 - ty) + (cd[i01] + (cd[i11] - cd[i01]) * tx) * ty;
  const vy = (cd[i00 + 1] + (cd[i10 + 1] - cd[i00 + 1]) * tx) * (1 - ty) + (cd[i01 + 1] + (cd[i11 + 1] - cd[i01 + 1]) * tx) * ty;
  return { vx, vy };
}

/**
 * Water-safe shipping route smoother + seaward headland-clearance guard.
 * Guarantees smoothed shipping curves NEVER bowstring across peninsulas, capes, or islands!
 */
function smoothWaterSafeSeaPath(
  rawPts: Vec3[],
  config: PlanetConfig,
  field: TectonicField,
  edits: TerrainEditOp[],
): Vec3[] {
  if (rawPts.length <= 2) return rawPts;

  const isWater = (pt: Vec3, clearanceKm = -0.02): boolean =>
    sampleSeaElevKm(pt, config, field, edits) < clearanceKm;

  const isSegWater = (a: Vec3, b: Vec3, steps = 4, clearanceKm = -0.02): boolean => {
    for (let s = 1; s < steps; s++) {
      if (!isWater(slerpUnit(a, b, s / steps), clearanceKm)) return false;
    }
    return true;
  };

  // Nudge any point touching a cape/shoal smoothly downhill into deeper open water
  const pushSeaward = (pt: Vec3, maxSteps = 6): Vec3 => {
    let cur = pt;
    let curE = sampleSeaElevKm(cur, config, field, edits);
    if (curE < -0.03) return cur;

    const stepRad = Math.min(0.011, 58 / Math.max(1000, config.radiusKm));
    for (let iter = 0; iter < maxSteps && curE >= -0.03; iter++) {
      const { latRad, lonRad } = unitToLatLon(cur);
      const cosL = Math.max(0.18, Math.cos(latRad));
      let bestP = cur;
      let bestE = curE;
      for (let a = 0; a < 8; a++) {
        const ang = (a * Math.PI) / 4;
        const nLat = clamp(latRad + Math.sin(ang) * stepRad, -Math.PI * 0.49, Math.PI * 0.49);
        const nLon = lonRad + (Math.cos(ang) * stepRad) / cosL;
        const cand = latLonToUnit(nLat, nLon);
        const e = sampleSeaElevKm(cand, config, field, edits);
        if (e < bestE) {
          bestE = e;
          bestP = cand;
        }
      }
      if (bestE >= curE - 0.001) break;
      cur = bestP;
      curE = bestE;
    }
    return cur;
  };

  // Pass 1: Keep all interior A* points strictly seaward of protruding fractal capes
  let cur: Vec3[] = [rawPts[0]];
  for (let i = 1; i < rawPts.length - 1; i++) {
    cur.push(pushSeaward(rawPts[i], 5));
  }
  cur.push(rawPts[rawPts.length - 1]);

  // Pass 2: Water-safe Chaikin corner smoothing (accepts smoothed corners ONLY if both edges stay in water)
  for (let pass = 0; pass < 2; pass++) {
    const next: Vec3[] = [cur[0]];
    for (let i = 0; i < cur.length - 1; i++) {
      const a = cur[i];
      const b = cur[i + 1];
      if (i > 0) {
        const q1 = slerpUnit(a, b, 0.25);
        const prevPt = next[next.length - 1];
        if (isWater(q1) && isSegWater(prevPt, q1, 3)) {
          next.push(q1);
        } else {
          next.push(a);
        }
      }
      if (i < cur.length - 2) {
        const q2 = slerpUnit(a, b, 0.75);
        const prevPt = next[next.length - 1];
        if (isWater(q2) && isSegWater(prevPt, q2, 3)) {
          next.push(q2);
        } else {
          next.push(b);
        }
      }
    }
    next.push(cur[cur.length - 1]);
    cur = next;
  }

  // Pass 3: Subdivide & push seaward any remaining segment that grazes a narrow headland
  for (let guard = 0; guard < 2; guard++) {
    const checked: Vec3[] = [cur[0]];
    for (let i = 0; i < cur.length - 1; i++) {
      const a = checked[checked.length - 1];
      const b = cur[i + 1];
      // Skip land-clipping nudges on tiny terminal harbor docking segments
      const isDockLeg = i === 0 || i === cur.length - 2;
      if (!isDockLeg && !isSegWater(a, b, 5, -0.015)) {
        const mid = pushSeaward(slerpUnit(a, b, 0.5), 7);
        checked.push(mid);
      }
      checked.push(b);
    }
    cur = checked;
  }

  // Pass 4: Water-safe decimation (only drop a point if the direct chord remains 100% open water)
  if (cur.length <= 28) return cur;
  const out: Vec3[] = [cur[0]];
  for (let i = 1; i < cur.length - 1; i++) {
    const prev = out[out.length - 1];
    const next = cur[i + 1];
    const chord = Math.hypot(next.x - prev.x, next.y - prev.y, next.z - prev.z);
    // Keep vertex if long span OR skipping it would graze land
    if (chord > 0.055 || !isSegWater(prev, next, 4, -0.02)) {
      out.push(cur[i]);
    }
  }
  out.push(cur[cur.length - 1]);
  return out;
}

// ---------------------------------------------------------------------------
// 4. Current-Aware Directed Ocean Maritime Shipping Router (256 x 128)
// ---------------------------------------------------------------------------
export function buildShippingNetwork(
  settlements: Settlement[],
  era: CivilizationEra,
  config: PlanetConfig,
  field: TectonicField,
  hab: HabitabilityField,
  edits: TerrainEditOp[] = [],
): ShippingRoute[] {
  const ports = settlements.filter((s) => s.isPort && s.harborPos);
  if (ports.length < 2) return [];

  const profile = ERA_PROFILES[era];
  const OW = hab.oceanW;
  const OH = hab.oceanH;
  const ON = OW * OH;
  const minBasinCells = OW >= 200 ? 20 : 6;

  // Snap each port's harborPos to nearest navigable ocean cell
  const portNodes = ports
    .map((s) => {
      const anchor = s.harborPos!;
      const { gx, gy } = unitToGrid(anchor, OW, OH);
      let bestIdx = gy * OW + gx;
      let bestBasin = hab.oceanBasinId[bestIdx];
      if (hab.oceanNav[bestIdx] === 0 || bestBasin < 0) {
        let bestD = Infinity;
        for (let r = 1; r <= 4; r++) {
          for (let dy = -r; dy <= r; dy++) {
            const ny = clamp(gy + dy, 0, OH - 1);
            for (let dx = -r; dx <= r; dx++) {
              const nx = wrapX(gx + dx, OW);
              const idx = ny * OW + nx;
              const bId = hab.oceanBasinId[idx];
              if (hab.oceanNav[idx] === 1 && bId >= 0 && (hab.oceanBasinSizes.get(bId) ?? 0) >= minBasinCells) {
                const d = dx * dx + dy * dy;
                if (d < bestD) {
                  bestD = d;
                  bestIdx = idx;
                  bestBasin = bId;
                }
              }
            }
          }
          if (bestD < Infinity) break;
        }
      }
      return {
        settlement: s,
        cellIdx: bestIdx,
        basinId: bestBasin,
      };
    })
    .filter((p) => p.basinId >= 0 && hab.oceanNav[p.cellIdx] === 1);

  if (portNodes.length < 2) return [];

  // Select port trade pairs inside the same navigable ocean basin
  const pairSet = new Set<string>();
  const portPairs: { a: number; b: number; isMajor: boolean; score: number }[] = [];

  const registerPair = (i: number, j: number, isMajor: boolean, score: number) => {
    const lo = Math.min(i, j);
    const hi = Math.max(i, j);
    const key = `${lo}_${hi}`;
    if (pairSet.has(key)) return;
    pairSet.add(key);
    portPairs.push({ a: lo, b: hi, isMajor, score });
  };

  // A. Connect each port to its nearest 2 coastal/regional neighbor ports in same basin
  for (let i = 0; i < portNodes.length; i++) {
    const neighbors: { j: number; dist: number }[] = [];
    for (let j = 0; j < portNodes.length; j++) {
      if (i === j || portNodes[i].basinId !== portNodes[j].basinId) continue;
      const dist = geodesicDistanceKm(
        portNodes[i].settlement.harborPos!,
        portNodes[j].settlement.harborPos!,
        config.radiusKm,
      );
      if (dist <= profile.maxSeaLegKm && dist >= 80) {
        neighbors.push({ j, dist });
      }
    }
    neighbors.sort((x, y) => x.dist - y.dist);
    const maxLocal = Math.min(2, neighbors.length);
    for (let k = 0; k < maxLocal; k++) {
      const j = neighbors[k].j;
      const major =
        portNodes[i].settlement.population + portNodes[j].settlement.population >
        1_200_000 * profile.popMultiplier;
      registerPair(i, j, major, 1000 / Math.max(150, neighbors[k].dist));
    }
  }

  // B. Intercontinental hub-to-hub trunk corridors between top ports
  const rankedHubs = portNodes
    .map((pn, idx) => ({
      idx,
      rank: pn.settlement.population * (0.65 + 0.7 * pn.settlement.harborScore),
    }))
    .sort((x, y) => y.rank - x.rank)
    .slice(0, Math.min(14, portNodes.length));

  for (let a = 0; a < rankedHubs.length; a++) {
    for (let b = a + 1; b < rankedHubs.length; b++) {
      const i = rankedHubs[a].idx;
      const j = rankedHubs[b].idx;
      if (portNodes[i].basinId !== portNodes[j].basinId) continue;
      const dist = geodesicDistanceKm(
        portNodes[i].settlement.harborPos!,
        portNodes[j].settlement.harborPos!,
        config.radiusKm,
      );
      if (dist > profile.maxSeaLegKm || dist < 450) continue;
      const score =
        (Math.sqrt(rankedHubs[a].rank) * Math.sqrt(rankedHubs[b].rank)) /
        Math.pow(Math.max(400, dist), 1.35);
      registerPair(i, j, true, score);
    }
  }

  portPairs.sort((a, b) => b.score - a.score);
  const selectedPairs = portPairs.slice(0, 48);

  const cellLatKm = (Math.PI * config.radiusKm) / OH;
  const latCosTable = new Float32Array(OH);
  for (let y = 0; y < OH; y++) {
    const lat = (0.5 - (y + 0.5) / OH) * Math.PI;
    latCosTable[y] = Math.max(0.14, Math.cos(lat));
  }

  const gScore = new Float32Array(ON);
  const parent = new Int32Array(ON);
  const visitedStamp = new Int32Array(ON);
  const seaTrafficGrid = new Uint16Array(ON);
  let stamp = 0;

  const DIRS = [
    [-1, 0], [1, 0], [0, -1], [0, 1],
    [-1, -1], [1, -1], [-1, 1], [1, 1],
  ];

  // Helper: run directed current-aware ocean A* from startIdx -> goalIdx
  const routeOceanLeg = (
    startIdx: number,
    goalIdx: number,
    goalPos: Vec3,
  ): { cells: number[]; avgAssist: number } | null => {
    if (startIdx === goalIdx) return null;
    stamp++;
    const heap = new MinHeap();
    visitedStamp[startIdx] = stamp;
    gScore[startIdx] = 0;
    parent[startIdx] = -1;
    heap.push(startIdx, 0);

    let found = false;
    let expansions = 0;

    while (heap.size > 0 && expansions < 26000) {
      const cur = heap.pop();
      if (cur === goalIdx) {
        found = true;
        break;
      }
      expansions++;

      const curG = gScore[cur];
      const cx = cur % OW;
      const cy = (cur - cx) / OW;
      const cellLonKm = ((2 * Math.PI * config.radiusKm) / OW) * latCosTable[cy];

      // Ocean current vector at current cell (bilinear from currents grid)
      const curVec = sampleOceanCurrent(cx, cy, OW, OH, field);

      for (let d = 0; d < 8; d++) {
        const dx = DIRS[d][0];
        const dy = DIRS[d][1];
        const ny = cy + dy;
        if (ny < 1 || ny >= OH - 1) continue;
        const nx = wrapX(cx + dx, OW);
        const nb = ny * OW + nx;
        if (hab.oceanNav[nb] === 0 && nb !== goalIdx) continue;

        // STRICT anti-corner-cutting: diagonal steps must NEVER jump across a land peninsula!
        if (dx !== 0 && dy !== 0) {
          const orthoA = cy * OW + nx;
          const orthoB = ny * OW + cx;
          if (
            (hab.oceanNav[orthoA] === 0 && orthoA !== goalIdx && orthoA !== startIdx) ||
            (hab.oceanNav[orthoB] === 0 && orthoB !== goalIdx && orthoB !== startIdx)
          ) {
            continue;
          }
        }

        const stepEastKm = dx * cellLonKm;
        const stepNorthKm = -dy * cellLatKm;
        const stepKm = Math.hypot(stepEastKm, stepNorthKm);
        const dirE = stepEastKm / Math.max(1e-4, stepKm);
        const dirN = stepNorthKm / Math.max(1e-4, stepKm);

        const nbVec = sampleOceanCurrent(nx, ny, OW, OH, field);
        const vx = (curVec.vx + nbVec.vx) * 0.5;
        const vy = (curVec.vy + nbVec.vy) * 0.5;

        // Directional current alignment: +1 riding with current, -1 fighting head-current!
        const alongCurrent = vx * dirE + vy * dirN;
        const effSpeed = clamp(
          profile.shipSpeed + profile.currentWeight * alongCurrent,
          0.22,
          4.2,
        );
        let costMul = profile.shipSpeed / effSpeed;

        // Gentle coastal reef/headland buffer so ships round capes cleanly offshore instead of scraping land
        const distCoast = hab.oceanDistToCoast[nb];
        if (distCoast === 0 && nb !== goalIdx && cur !== startIdx) {
          costMul += 0.58;
        } else if (distCoast > 2 && profile.coastalCabotageWeight > 0.08) {
          costMul += profile.coastalCabotageWeight * Math.min(1.6, (distCoast - 2) * 0.24);
        }

        // Slight ice/polar sea hazard near extreme poles
        const absLat = Math.abs(0.5 - (ny + 0.5) / OH) * Math.PI;
        if (absLat > 1.22) {
          costMul += (absLat - 1.22) * (era === 'modern' ? 1.5 : 5.0);
        }

        // Sea-lane trunk convergence bonus
        if (seaTrafficGrid[nb] > 0) {
          costMul *= 0.86;
        }

        const nextG = curG + stepKm * Math.max(0.28, costMul);
        if (visitedStamp[nb] !== stamp || nextG < gScore[nb]) {
          visitedStamp[nb] = stamp;
          gScore[nb] = nextG;
          parent[nb] = cur;

          const nbPos = gridToUnit(nx, ny, OW, OH);
          const minCostFactor = profile.shipSpeed / (profile.shipSpeed + profile.currentWeight * 1.15);
          const hDist =
            Math.hypot(nbPos.x - goalPos.x, nbPos.y - goalPos.y, nbPos.z - goalPos.z) *
            config.radiusKm *
            minCostFactor *
            0.78;
          heap.push(nb, nextG + hDist);
        }
      }
    }

    if (!found) return null;

    const cells: number[] = [];
    let c = goalIdx;
    while (c !== -1) {
      cells.push(c);
      c = parent[c];
    }
    cells.reverse();

    // Compute mean directional current assist along the route
    let assistSum = 0;
    let assistCount = 0;
    for (let k = 0; k < cells.length - 1; k++) {
      const a = cells[k];
      const b = cells[k + 1];
      const ax = a % OW;
      const ay = (a - ax) / OW;
      const bx = b % OW;
      const by = (b - bx) / OW;
      let ddx = bx - ax;
      if (ddx > OW / 2) ddx -= OW;
      if (ddx < -OW / 2) ddx += OW;
      const ddy = by - ay;
      const stepE = ddx * latCosTable[ay];
      const stepN = -ddy;
      const len = Math.hypot(stepE, stepN) || 1;
      const cv = sampleOceanCurrent(ax, ay, OW, OH, field);
      assistSum += (cv.vx * stepE + cv.vy * stepN) / len;
      assistCount++;
    }

    return {
      cells,
      avgAssist: assistCount > 0 ? assistSum / assistCount : 0,
    };
  };

  const routes: ShippingRoute[] = [];

  for (let p = 0; p < selectedPairs.length; p++) {
    const pair = selectedPairs[p];
    const pA = portNodes[pair.a];
    const pB = portNodes[pair.b];

    const fwd = routeOceanLeg(pA.cellIdx, pB.cellIdx, pB.settlement.harborPos!);
    if (!fwd || fwd.cells.length < 2) continue;

    for (let k = 0; k < fwd.cells.length; k++) {
      seaTrafficGrid[fwd.cells[k]] = Math.min(65000, seaTrafficGrid[fwd.cells[k]] + 1);
    }

    const buildWaypoints = (cells: number[], fromS: Settlement, toS: Settlement): Vec3[] => {
      const pts: Vec3[] = [fromS.harborPos ?? fromS.position];
      for (let k = 1; k < cells.length - 1; k++) {
        const idx = cells[k];
        const cx = idx % OW;
        const cy = (idx - cx) / OW;
        pts.push(gridToUnit(cx, cy, OW, OH));
      }
      pts.push(toS.harborPos ?? toS.position);
      return smoothWaterSafeSeaPath(pts, config, field, edits);
    };

    let splitAsymmetric = false;
    let revResult: { cells: number[]; avgAssist: number } | null = null;

    // In Ancient & Age of Sail eras, check if planetary gyres create an asymmetric return route!
    if (profile.allowAsymmetricGyres && pair.isMajor && fwd.cells.length >= 10) {
      revResult = routeOceanLeg(pB.cellIdx, pA.cellIdx, pA.settlement.harborPos!);
      if (revResult && revResult.cells.length >= 10) {
        const midFwdIdx = fwd.cells[Math.floor(fwd.cells.length * 0.5)];
        const midRevIdx = revResult.cells[Math.floor(revResult.cells.length * 0.5)];
        const mfPos = gridToUnit(midFwdIdx % OW, Math.floor(midFwdIdx / OW), OW, OH);
        const mrPos = gridToUnit(midRevIdx % OW, Math.floor(midRevIdx / OW), OW, OH);
        const divKm = geodesicDistanceKm(mfPos, mrPos, config.radiusKm);
        if (divKm > Math.max(280, config.radiusKm * 0.048)) {
          splitAsymmetric = true;
          for (let k = 0; k < revResult.cells.length; k++) {
            seaTrafficGrid[revResult.cells[k]] = Math.min(
              65000,
              seaTrafficGrid[revResult.cells[k]] + 1,
            );
          }
        }
      }
    }

    const fwdWaypoints = buildWaypoints(fwd.cells, pA.settlement, pB.settlement);
    const fwdLenKm = measurePathKm(fwdWaypoints, config.radiusKm);
    const tier: ShippingTier =
      pair.isMajor || fwdLenKm > config.radiusKm * 0.28 ? 'trunk' : 'coastal';

    routes.push({
      id: `sea_${pA.settlement.id}_${pB.settlement.id}`,
      fromId: pA.settlement.id,
      toId: pB.settlement.id,
      tier,
      waypoints: fwdWaypoints,
      lengthKm: fwdLenKm,
      currentAssist: fwd.avgAssist,
      bidirectional: !splitAsymmetric,
      traffic: pair.isMajor ? 3 : 1,
    });

    if (splitAsymmetric && revResult) {
      const revWaypoints = buildWaypoints(revResult.cells, pB.settlement, pA.settlement);
      const revLenKm = measurePathKm(revWaypoints, config.radiusKm);
      routes.push({
        id: `sea_${pB.settlement.id}_${pA.settlement.id}`,
        fromId: pB.settlement.id,
        toId: pA.settlement.id,
        tier,
        waypoints: revWaypoints,
        lengthKm: revLenKm,
        currentAssist: revResult.avgAssist,
        bidirectional: false,
        traffic: pair.isMajor ? 3 : 1,
      });
    }
  }

  return routes;
}

// ---------------------------------------------------------------------------
// 5. Full Auto-Populate, Manual Placement & Era Recalibration API
// ---------------------------------------------------------------------------
export function routeCivilizationNetworks(
  settlements: Settlement[],
  era: CivilizationEra,
  config: PlanetConfig,
  field: TectonicField,
  hab: HabitabilityField,
  edits: TerrainEditOp[] = [],
): { roads: RoadRoute[]; shippingRoutes: ShippingRoute[] } {
  const roads = buildRoadNetwork(settlements, era, config, hab);
  const shippingRoutes = buildShippingNetwork(settlements, era, config, field, hab, edits);
  return { roads, shippingRoutes };
}

export function autoPopulateWorld(
  config: PlanetConfig,
  field: TectonicField,
  edits: TerrainEditOp[],
  hab: HabitabilityField,
  era: CivilizationEra,
  density: number,
  existingManual: Settlement[] = [],
  seedSalt = 0,
): CivilizationState {
  const rng = mulberry32((config.seed ^ 0x5f3759df ^ (seedSalt * 2654435761)) >>> 0);
  const W = hab.width;
  const H = hab.height;
  const profile = ERA_PROFILES[era];

  // Collect all habitable land candidates
  let habitableCells = 0;
  const candidates: { idx: number; score: number }[] = [];
  for (let y = 2; y < H - 2; y++) {
    for (let x = 0; x < W; x++) {
      const idx = y * W + x;
      if (hab.elevKm[idx] < 0) continue;
      const hVal = hab.habitability[idx];
      if (hVal < 0.16) continue;
      habitableCells++;
      // Slight deterministic jitter so repeated auto-populate seeds explore alternate prime valleys
      const jitter = 0.86 + rng() * 0.28;
      // Extra preference for estuaries, sheltered harbors, and mountain pass hubs
      const strategic =
        hVal +
        hab.harborScore[idx] * 0.16 +
        hab.riverProx[idx] * 0.12 +
        hab.passScore[idx] * 0.10;
      candidates.push({ idx, score: strategic * jitter });
    }
  }

  candidates.sort((a, b) => b.score - a.score);

  const landFraction = clamp(habitableCells / (W * H), 0.04, 0.65);
  const baseCount = Math.round((16 + density * 54) * clamp(landFraction / 0.26, 0.55, 1.35));
  const targetTotal = clamp(baseCount, 12, 76);

  const usedNames = new Set<string>(existingManual.map((s) => s.name));
  const settlements: Settlement[] = existingManual.map((s) => ({ ...s }));

  // Adaptive Poisson-disk geodesic spacing (scales with planet radius and density)
  const baseMinSpacingKm = config.radiusKm * (0.145 - density * 0.068);

  for (let c = 0; c < candidates.length && settlements.length < targetTotal; c++) {
    const idx = candidates[c].idx;
    const cx = idx % W;
    const cy = (idx - cx) / W;
    // Sub-cell jitter so cities don't align to a rigid lat/lon grid
    const jx = wrapX(cx + (rng() - 0.5) * 0.7, W);
    const jy = clamp(cy + (rng() - 0.5) * 0.7, 1, H - 2);
    const pos = gridToUnit(jx, jy, W, H);

    // Confirm exact site is actually on land
    const site = assessSettlementSite(pos, config, field, edits, hab);
    if (!site.isLand) continue;

    // Prime alluvial deltas & sheltered coasts allow slightly closer spacing
    const localMinKm =
      baseMinSpacingKm * (site.habitability > 0.74 ? 0.74 : site.habitability > 0.50 ? 0.92 : 1.22);

    let tooClose = false;
    for (let k = 0; k < settlements.length; k++) {
      if (geodesicDistanceKm(pos, settlements[k].position, config.radiusKm) < localMinKm) {
        tooClose = true;
        break;
      }
    }
    if (tooClose) continue;

    const isPort = site.canBePort && (site.harborScore >= 0.34 || site.riverProx > 0.42);
    const name = generateSettlementName(rng, site.siteTraits, isPort, usedNames);

    settlements.push({
      id: `city_${Date.now().toString(36)}_${c}_${Math.floor(rng() * 9999)}`,
      name,
      position: pos,
      tier: 'city',
      population: 100_000,
      habitability: site.habitability,
      isPort,
      harborScore: site.harborScore,
      harborPos: isPort ? site.harborPos : undefined,
      urbanRadiusKm: 3.0,
      foundedMode: 'auto',
      siteTraits: site.siteTraits,
      seed: Math.floor(rng() * 10000),
    });
  }

  // Assign Zipf's Law populations & hierarchical tiers to auto-generated cities
  const autoIndices = settlements
    .map((s, idx) => ({
      idx,
      rankScore:
        s.habitability * 1.15 +
        (s.isPort ? 0.24 * s.harborScore : 0) +
        (s.siteTraits.includes('River Estuary') ? 0.22 : 0),
    }))
    .filter(({ idx }) => settlements[idx].foundedMode === 'auto')
    .sort((a, b) => b.rankScore - a.rankScore);

  const capitalCount = Math.max(1, Math.min(5, Math.round(autoIndices.length / 13)));
  const metroCount = Math.max(2, Math.min(12, Math.round(autoIndices.length * 0.18)));
  const cityCount = Math.round(autoIndices.length * 0.44);

  const topPop = (7_400_000 + rng() * 5_600_000) * profile.popMultiplier;
  for (let rank = 0; rank < autoIndices.length; rank++) {
    const s = settlements[autoIndices[rank].idx];
    const zipf = 1 / Math.pow(rank + 1, 0.84);
    const jitter = 0.85 + rng() * 0.32;
    const pop = Math.max(
      Math.round(1200 * Math.max(0.25, profile.popMultiplier)),
      Math.round((topPop * zipf * (0.72 + 0.45 * s.habitability) * jitter) / 100) * 100,
    );

    let tier: SettlementTier = 'town';
    if (rank < capitalCount) tier = 'capital';
    else if (rank < capitalCount + metroCount) tier = 'metropolis';
    else if (rank < capitalCount + metroCount + cityCount) tier = 'city';
    else tier = pop < 22_000 * profile.popMultiplier ? 'hamlet' : 'town';

    s.population = pop;
    s.tier = tier;
    s.urbanRadiusKm = computeUrbanRadiusKm(pop, tier, era);
  }

  // Route roads and current-aware shipping lanes
  const { roads, shippingRoutes } = routeCivilizationNetworks(
    settlements,
    era,
    config,
    field,
    hab,
    edits,
  );

  // Trade Hub Connectivity Bonus: cities where many roads + shipping lanes converge grow larger!
  const degree = new Map<string, number>();
  for (const r of roads) {
    degree.set(r.fromId, (degree.get(r.fromId) ?? 0) + (r.tier === 'primary' ? 2 : 1));
    degree.set(r.toId, (degree.get(r.toId) ?? 0) + (r.tier === 'primary' ? 2 : 1));
  }
  for (const sr of shippingRoutes) {
    degree.set(sr.fromId, (degree.get(sr.fromId) ?? 0) + (sr.tier === 'trunk' ? 2 : 1));
    degree.set(sr.toId, (degree.get(sr.toId) ?? 0) + (sr.tier === 'trunk' ? 2 : 1));
  }

  for (const s of settlements) {
    if (s.foundedMode !== 'auto') continue;
    const deg = degree.get(s.id) ?? 0;
    if (deg >= 4) {
      const hubBoost = 1 + Math.min(0.45, (deg - 3) * 0.08);
      s.population = Math.round((s.population * hubBoost) / 100) * 100;
      s.urbanRadiusKm = computeUrbanRadiusKm(s.population, s.tier, era);
    }
  }

  return {
    era,
    density,
    autoReroute: true,
    settlements,
    roads,
    shippingRoutes,
  };
}

export function createManualSettlement(
  position: Vec3,
  era: CivilizationEra,
  config: PlanetConfig,
  field: TectonicField,
  edits: TerrainEditOp[],
  hab: HabitabilityField,
  existing: Settlement[],
  overrideElevKm?: number,
): Settlement | null {
  const site = assessSettlementSite(position, config, field, edits, hab, overrideElevKm);
  if (!site.isLand) return null;

  const rng = mulberry32((Date.now() ^ config.seed ^ existing.length * 7919) >>> 0);
  const usedNames = new Set(existing.map((s) => s.name));
  const isPort = site.canBePort && site.harborScore >= 0.30;
  const name = generateSettlementName(rng, site.siteTraits, isPort, usedNames);

  const tier: SettlementTier =
    existing.length === 0
      ? 'capital'
      : site.habitability > 0.62
        ? 'city'
        : 'town';
  const population = defaultPopulationForTier(tier, era, site.habitability);

  return {
    id: `city_m_${Date.now().toString(36)}_${Math.floor(rng() * 9999)}`,
    name,
    position,
    tier,
    population,
    habitability: site.habitability,
    isPort,
    harborScore: site.harborScore,
    harborPos: isPort ? site.harborPos : undefined,
    urbanRadiusKm: computeUrbanRadiusKm(population, tier, era),
    foundedMode: 'manual',
    siteTraits: site.siteTraits,
    seed: Math.floor(rng() * 10000),
  };
}

export function recalibrateEraCivilization(
  prev: CivilizationState,
  nextEra: CivilizationEra,
  config: PlanetConfig,
  field: TectonicField,
  hab: HabitabilityField,
  edits: TerrainEditOp[] = [],
): CivilizationState {
  const oldMul = ERA_PROFILES[prev.era].popMultiplier;
  const newMul = ERA_PROFILES[nextEra].popMultiplier;
  const ratio = newMul / Math.max(0.02, oldMul);

  const settlements = prev.settlements.map((s) => {
    const nextPop = Math.max(600, Math.round((s.population * ratio) / 100) * 100);
    return {
      ...s,
      population: nextPop,
      urbanRadiusKm: computeUrbanRadiusKm(nextPop, s.tier, nextEra),
    };
  });

  const { roads, shippingRoutes } = routeCivilizationNetworks(
    settlements,
    nextEra,
    config,
    field,
    hab,
    edits,
  );

  return {
    ...prev,
    era: nextEra,
    settlements,
    roads,
    shippingRoutes,
  };
}
