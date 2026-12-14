import type {
  CoralAtoll,
  HotspotChain,
  HotspotIsland,
  PlanetConfig,
  RiverSegment,
  SurfaceProbe,
  TectonicPlate,
  TerrainEditOp,
  Vec3,
} from '../types/planet';
import { computeGeophysics } from './geophysics';
import {
  CURRENTS_GRID_H,
  CURRENTS_GRID_W,
  evalMacroSurfaceDelta,
  solveOceanCurrents,
  solveRivers,
} from './hydrology';
import {
  buildPolyTangentFrame,
  computePolygonMeta,
  isPolygonEditKind,
} from './mathSphere';
import { fbm3D, mulberry32, ridgedFbm3D, seedOffset, valueNoise3D } from './noise';

export const TECTONIC_GRID_W = 512;
export const TECTONIC_GRID_H = 256;

const PLATE_NAME_PREFIXES = [
  'Aurelian', 'Boreal', 'Pelagic', 'Thalassic', 'Cimmerian', 'Hyperborean',
  'Vesperan', 'Austral', 'Zephyrian', 'Orogenic', 'Valyrian', 'Hesperian',
  'Solarian', 'Nereid', 'Caledon', 'Tethyan', 'Laurentian', 'Gondwan',
  'Sarmatian', 'Erythraean', 'Pannonic', 'Siberian', 'Kerguelen', 'Ontong',
  'Nazcan', 'Scotian', 'Cascadian', 'Aegean',
];

const PLATE_PALETTE: [number, number, number][] = [
  [0.24, 0.56, 0.78], [0.84, 0.45, 0.30], [0.35, 0.72, 0.52], [0.86, 0.68, 0.28],
  [0.54, 0.44, 0.78], [0.22, 0.68, 0.72], [0.78, 0.36, 0.52], [0.56, 0.74, 0.34],
  [0.88, 0.55, 0.38], [0.32, 0.48, 0.82], [0.68, 0.62, 0.40], [0.34, 0.66, 0.64],
  [0.74, 0.42, 0.66], [0.46, 0.64, 0.38], [0.82, 0.74, 0.44], [0.40, 0.54, 0.72],
  [0.76, 0.48, 0.42], [0.30, 0.70, 0.58], [0.64, 0.52, 0.76], [0.84, 0.60, 0.32],
  [0.28, 0.58, 0.68], [0.68, 0.70, 0.42], [0.80, 0.40, 0.44], [0.42, 0.62, 0.78],
  [0.58, 0.72, 0.54], [0.76, 0.56, 0.58], [0.36, 0.52, 0.66], [0.70, 0.64, 0.48],
];

export interface TectonicField {
  width: number;
  height: number;
  /** Float32Array(W * H * 4):
   * R = base tectonic elevation [-1, 1] (0 = calibrated sea level)
   * G = signed tectonic stress [-1, 1] (+ convergent orogeny, - divergent rift)
   * B = encoded plateId / 32.0 + (isContinental ? 0.0 : -1.0) -> stored as (plateIdx + 0.5)/32 in [0,1] and crust in separate map,
   *     actually B = boundaryIntensity * sign (or plateId normalized [0..1])
   * A = climate precipitation moisture [0, 1]
   */
  rgbaData: Float32Array;
  /** Separate crisp plateId per grid cell for CPU lookup & plate shader rendering */
  plateIds: Uint8Array;
  /** Separate boundary mask [0..1] for crisp plate lines */
  boundaryData: Float32Array;
  plates: TectonicPlate[];
  hotspots: HotspotChain[];
  atolls: CoralAtoll[];
  rivers: RiverSegment[];
  currentsData: Float32Array;
  currentsW: number;
  currentsH: number;
  seaLevelRaw: number;
  maxReliefKm: number;
  seedOff: [number, number, number];
}

function normVec3(v: Vec3): Vec3 {
  const len = Math.hypot(v.x, v.y, v.z) || 1;
  return { x: v.x / len, y: v.y / len, z: v.z / len };
}

function cross(a: Vec3, b: Vec3): Vec3 {
  return {
    x: a.y * b.z - a.z * b.y,
    y: a.z * b.x - a.x * b.z,
    z: a.x * b.y - a.y * b.x,
  };
}

function dot(a: Vec3, b: Vec3): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

/** Rodrigues rotation of vector v around unit axis k by angle rad */
function rotateAroundAxis(v: Vec3, axis: Vec3, angle: number): Vec3 {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  const kxv = cross(axis, v);
  const kdv = dot(axis, v);
  return normVec3({
    x: v.x * c + kxv.x * s + axis.x * kdv * (1 - c),
    y: v.y * c + kxv.y * s + axis.y * kdv * (1 - c),
    z: v.z * c + kxv.z * s + axis.z * kdv * (1 - c),
  });
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

export function latLonToUnit(latRad: number, lonRad: number): Vec3 {
  const cosLat = Math.cos(latRad);
  return {
    x: cosLat * Math.cos(lonRad),
    y: Math.sin(latRad),
    z: cosLat * Math.sin(lonRad),
  };
}

export function unitToLatLon(p: Vec3): { latRad: number; lonRad: number } {
  const y = Math.max(-1, Math.min(1, p.y));
  return {
    latRad: Math.asin(y),
    lonRad: Math.atan2(p.z, p.x),
  };
}

/**
 * Generates tectonic plates with Fibonacci-jittered seeds, realistic Euler poles,
 * and drifted positions at `config.tectonicAgeMa`.
 */
export function generatePlates(config: PlanetConfig): TectonicPlate[] {
  const rng = mulberry32(config.seed ^ 0x9e3779b9);
  const count = Math.max(6, Math.min(28, Math.round(config.plateCount)));
  const goldenAngle = Math.PI * (3 - Math.sqrt(5));
  const plates: TectonicPlate[] = [];

  // Determine how many plates are continental based on continentalCrustFrac
  const targetContinental = Math.max(
    1,
    Math.min(count - 1, Math.round(count * config.continentalCrustFrac)),
  );

  // Shuffle indices for which plates are continental (clustering 2-3 slightly for supercontinent feel)
  const rawSeeds: Vec3[] = [];
  for (let i = 0; i < count; i++) {
    const y = 1 - ((i + 0.5) / count) * 2;
    const r = Math.sqrt(Math.max(0, 1 - y * y));
    const theta = goldenAngle * i + (rng() - 0.5) * 0.55;
    const jitter = 0.24;
    const p = normVec3({
      x: Math.cos(theta) * r + (rng() - 0.5) * jitter,
      y: y + (rng() - 0.5) * jitter,
      z: Math.sin(theta) * r + (rng() - 0.5) * jitter,
    });
    rawSeeds.push(p);
  }

  // Score each seed with a low-frequency continental clustering wave so continents form realistic basins & oceans
  const clusterAxis = normVec3({
    x: rng() - 0.5,
    y: (rng() - 0.5) * 0.6,
    z: rng() - 0.5,
  });
  const scored = rawSeeds.map((p, idx) => ({
    idx,
    score: dot(p, clusterAxis) * 0.55 + (rng() - 0.5) * 0.9,
  }));
  scored.sort((a, b) => b.score - a.score);
  const continentalSet = new Set(
    scored.slice(0, targetContinental).map((s) => s.idx),
  );

  const driftScale =
    (config.tectonicAgeMa / 100) * (0.45 + 0.55 * config.internalHeat);

  for (let i = 0; i < count; i++) {
    const eulerPole = normVec3({
      x: rng() * 2 - 1,
      y: rng() * 2 - 1,
      z: rng() * 2 - 1,
    });
    const isContinental = continentalSet.has(i);
    // Oceanic plates move slightly faster than thick continental cratons
    const baseSpeed = isContinental
      ? 0.16 + rng() * 0.26
      : 0.28 + rng() * 0.42;
    const angularSpeed = (rng() > 0.5 ? 1 : -1) * baseSpeed;

    // Advance seed position around its Euler pole according to tectonicAgeMa
    const driftedSeed = rotateAroundAxis(
      rawSeeds[i],
      eulerPole,
      angularSpeed * driftScale * 0.85,
    );

    plates.push({
      id: i,
      name: `${PLATE_NAME_PREFIXES[i % PLATE_NAME_PREFIXES.length]} Plate`,
      seedPoint: driftedSeed,
      eulerPole,
      angularSpeed,
      isContinental,
      baseElevation: isContinental
        ? 0.05 + rng() * 0.08
        : -0.25 - rng() * 0.11,
      color: PLATE_PALETTE[i % PLATE_PALETTE.length],
    });
  }

  return plates;
}

/**
 * Computes tangential plate velocity v(p) = omega * (eulerPole x p)
 */
export function plateVelocityAt(plate: TectonicPlate, p: Vec3): Vec3 {
  const w = cross(plate.eulerPole, p);
  return {
    x: w.x * plate.angularSpeed,
    y: w.y * plate.angularSpeed,
    z: w.z * plate.angularSpeed,
  };
}

/**
 * Generates mantle plume hotspot volcanic island chains (Hawaiian-Emperor style)
 * by tracing backwards against overlying plate motion over time.
 */
function generateHotspotChains(
  config: PlanetConfig,
  plates: TectonicPlate[],
): HotspotChain[] {
  const rng = mulberry32(config.seed ^ 0x517cc1b7);
  const count = Math.max(0, Math.min(12, Math.round(config.hotspotCount)));
  const chains: HotspotChain[] = [];
  const chainNames = [
    'Pelagia Chain', 'Kilauea Ridge', 'Vespera Atolls', 'Aethel Arc',
    'Siren Seamounts', 'Caldera Line', 'Nereus Chain', 'Ophir Islands',
    'Tethys Plume', 'Boreas Reefs', 'Helios Chain', 'Zephyr Atolls',
  ];

  const findNearestPlate = (p: Vec3): TectonicPlate => {
    let best = plates[0];
    let bestDot = -2;
    for (let i = 0; i < plates.length; i++) {
      const d = dot(p, plates[i].seedPoint);
      if (d > bestDot) {
        bestDot = d;
        best = plates[i];
      }
    }
    return best;
  };

  for (let c = 0; c < count; c++) {
    // Prefer oceanic plates for crisp visible volcanic island chains
    let origin: Vec3 = normVec3({ x: 1, y: 0, z: 0 });
    let hostPlate = plates[0];
    for (let attempt = 0; attempt < 18; attempt++) {
      const z = rng() * 1.56 - 0.78; // keep mostly within ±52° lat for visual appeal
      const phi = rng() * Math.PI * 2;
      const r = Math.sqrt(Math.max(0, 1 - z * z));
      const candidate = normVec3({ x: r * Math.cos(phi), y: z, z: r * Math.sin(phi) });
      const plate = findNearestPlate(candidate);
      origin = candidate;
      hostPlate = plate;
      if (!plate.isContinental || attempt > 12) break;
    }

    const islands: HotspotIsland[] = [];
    const maxChainAge = Math.min(85, 25 + config.tectonicAgeMa * 0.45);
    const numIslands = 7 + Math.floor(rng() * 6);
    const ageStep = maxChainAge / numIslands;

    let curPos = { ...origin };
    for (let k = 0; k < numIslands; k++) {
      const ageMa = k * ageStep;
      const activeFactor = Math.exp(-ageMa / 28);
      const absLatDeg = Math.abs((Math.asin(Math.max(-1, Math.min(1, curPos.y))) * 180) / Math.PI);
      const warmTropicalOcean = !hostPlate.isContinental && absLatDeg < 32;

      // Darwin's 1842 Subsidence Lifecycle:
      // Young (<10 Ma): Active shield volcano
      // Mid (10..24 Ma in warm tropical sea): Barrier Reef (Bora Bora stage)
      // Mature (24..62 Ma in warm tropical sea): Coral Atoll (ring of coral sand + turquoise lagoon)
      // Ancient (>62 Ma or cold water): Eroded submerged guyot/seamount
      let stage: HotspotIsland['stage'] = 'volcano';
      if (k === 0 || ageMa < 10) {
        stage = 'volcano';
      } else if (warmTropicalOcean && ageMa < 24) {
        stage = 'barrier';
      } else if (warmTropicalOcean && ageMa < 62) {
        stage = 'atoll';
      } else {
        stage = 'seamount';
      }

      const radiusRad = (0.009 + 0.012 * activeFactor) * (0.85 + 0.3 * rng());
      // Older atolls & seamounts have subsided; analytical atoll geometry handles the crisp sandy ring!
      const stageHeightMul =
        stage === 'volcano' ? 1.0 : stage === 'barrier' ? 0.52 : stage === 'atoll' ? 0.18 : 0.14;
      const heightNorm =
        (hostPlate.isContinental ? 0.22 : 0.42) * activeFactor * stageHeightMul * (0.85 + 0.3 * rng());

      islands.push({
        position: { ...curPos },
        ageMa,
        radiusRad,
        heightNorm,
        isActive: k === 0,
        stage,
      });

      // Advance position along overlying plate velocity (older islands carried downstream by the plate)
      const v = plateVelocityAt(hostPlate, curPos);
      const stepScale = (ageStep / 100) * (0.42 + 0.38 * config.internalHeat);
      const bend = k > numIslands * 0.6 ? 0.35 : 0.0;
      const perp = cross(curPos, v);
      curPos = normVec3({
        x: curPos.x + (v.x + perp.x * bend) * stepScale,
        y: curPos.y + (v.y + perp.y * bend) * stepScale,
        z: curPos.z + (v.z + perp.z * bend) * stepScale,
      });
    }

    chains.push({
      id: c,
      name: chainNames[c % chainNames.length],
      plumeOrigin: origin,
      islands,
    });
  }

  return chains;
}

/**
 * Generates analytical Darwinian Coral Atolls & Barrier Reef islands strictly in warm
 * tropical oceanic basins (|lat| < 31°, deep water) along subsiding hotspot chains and
 * warm oceanic reef platforms.
 */
function generateCoralAtolls(
  config: PlanetConfig,
  hotspots: HotspotChain[],
  rawElev: Float32Array,
  W: number,
  H: number,
): CoralAtoll[] {
  const rng = mulberry32(config.seed ^ 0x243f6a88);
  const atolls: CoralAtoll[] = [];

  const sampleElevAt = (p: Vec3): number => {
    const { latRad, lonRad } = unitToLatLon(p);
    const x = ((Math.floor((lonRad / (Math.PI * 2) + 0.5) * W) % W) + W) % W;
    const y = Math.max(0, Math.min(H - 1, Math.floor((0.5 - latRad / Math.PI) * H)));
    return rawElev[y * W + x];
  };

  // 1. Place Darwinian barrier reefs & coral atolls directly along subsiding tropical hotspot chains!
  for (let c = 0; c < hotspots.length; c++) {
    const chain = hotspots[c];
    for (let k = 0; k < chain.islands.length; k++) {
      const isl = chain.islands[k];
      if (isl.stage !== 'barrier' && isl.stage !== 'atoll') continue;
      const absLatDeg = Math.abs((Math.asin(Math.max(-1, Math.min(1, isl.position.y))) * 180) / Math.PI);
      if (absLatDeg > 31) continue;
      const localElev = sampleElevAt(isl.position);
      if (localElev > -0.025) continue; // must be surrounded by open ocean

      const isBarrier = isl.stage === 'barrier';
      const outerRadiusKm = isBarrier ? 12 + rng() * 14 : 9 + rng() * 18;
      const outerRadiusRad = outerRadiusKm / Math.max(2000, config.radiusKm);
      atolls.push({
        id: `atoll_hs_${c}_${k}`,
        position: { ...isl.position },
        outerRadiusRad,
        rimWidthRad: outerRadiusRad * (0.17 + rng() * 0.08),
        lagoonDepthNorm: 0.008 + rng() * 0.009,
        rimHeightNorm: 0.0055 + rng() * 0.005,
        hasCentralPeak: isBarrier,
        peakHeightNorm: isBarrier ? 0.045 + rng() * 0.055 : 0,
        passAngle: rng() * Math.PI * 2,
        seed: rng() * 100,
      });
    }
  }

  // 2. Add 2-3 tropical oceanic atoll archipelagos (Maldives / Marshall / Tuamotu style!)
  // Formed on ancient subsided mid-ocean volcanic ridges in warm tropical seas
  const clusterCount = config.oceanCoverage > 0.4 ? 3 : 1;
  for (let cl = 0; cl < clusterCount && atolls.length < 44; cl++) {
    let anchor: Vec3 | null = null;
    for (let attempt = 0; attempt < 30; attempt++) {
      const latRad = (rng() * 2 - 1) * ((26 * Math.PI) / 180);
      const lonRad = (rng() * 2 - 1) * Math.PI;
      const cand = latLonToUnit(latRad, lonRad);
      const e = sampleElevAt(cand);
      if (e < -0.10 && e > -0.62) {
        anchor = cand;
        break;
      }
    }
    if (!anchor) continue;

    // Chain of 4-7 coral atolls spaced organically along an ancient ridge line
    const dir = normVec3({ x: rng() - 0.5, y: (rng() - 0.5) * 0.35, z: rng() - 0.5 });
    const nInCluster = 4 + Math.floor(rng() * 4);
    let cur = { ...anchor };
    for (let j = 0; j < nInCluster && atolls.length < 48; j++) {
      const absLatDeg = Math.abs((Math.asin(Math.max(-1, Math.min(1, cur.y))) * 180) / Math.PI);
      const localElev = sampleElevAt(cur);
      if (absLatDeg < 30 && localElev < -0.05) {
        const isBarrier = j === 0 && rng() > 0.55;
        const outerRadiusKm = 8 + rng() * 16;
        const outerRadiusRad = outerRadiusKm / Math.max(2000, config.radiusKm);
        atolls.push({
          id: `atoll_cl_${cl}_${j}`,
          position: { ...cur },
          outerRadiusRad,
          rimWidthRad: outerRadiusRad * (0.16 + rng() * 0.08),
          lagoonDepthNorm: 0.007 + rng() * 0.009,
          rimHeightNorm: 0.005 + rng() * 0.005,
          hasCentralPeak: isBarrier,
          peakHeightNorm: isBarrier ? 0.04 + rng() * 0.045 : 0,
          passAngle: rng() * Math.PI * 2,
          seed: rng() * 100,
        });
      }
      const stepRad = 0.015 + rng() * 0.018;
      cur = normVec3({
        x: cur.x + (dir.x + (rng() - 0.5) * 0.3) * stepRad,
        y: cur.y + (dir.y + (rng() - 0.5) * 0.2) * stepRad,
        z: cur.z + (dir.z + (rng() - 0.5) * 0.3) * stepRad,
      });
    }
  }

  return atolls;
}

/**
 * Full spherical tectonic + hotspot + climate simulation.
 * Generates the global tectonic base field in ~60-110ms.
 */
export function simulateTectonics(
  config: PlanetConfig,
  fastPreview = false,
  onProgress?: (pct: number, label: string) => void,
  skipRivers = false,
): TectonicField {
  onProgress?.(10, 'Seeding lithospheric plates & mantle plumes…');
  const W = fastPreview ? 256 : TECTONIC_GRID_W;
  const H = fastPreview ? 128 : TECTONIC_GRID_H;
  const isBlankOcean = config.archetype === 'blank-ocean';
  const plates = generatePlates(config);
  if (isBlankOcean) {
    for (let i = 0; i < plates.length; i++) {
      plates[i].isContinental = false;
      plates[i].baseElevation = -0.34;
    }
  }
  const hotspots = isBlankOcean ? [] : generateHotspotChains(config, plates);
  const geo = computeGeophysics(config);
  const sOff = seedOffset(config.seed);

  const rawElev = new Float32Array(W * H);
  const stressArr = new Float32Array(W * H);
  const plateIds = new Uint8Array(W * H);
  const boundaryData = new Float32Array(W * H);
  onProgress?.(
    28,
    isBlankOcean
      ? 'Forming global abyssal ocean basin…'
      : 'Simulating plate drift, trenches & orogeny…',
  );

  const plateCount = plates.length;
  const driftScale =
    (config.tectonicAgeMa / 100) * (0.45 + 0.55 * config.internalHeat);
  // Mountain chains, trenches, and rift valleys mature visibly as tectonic time progresses (0 -> 250 Ma)
  const ageMaturity = 0.25 + 0.75 * smoothstep(0, 175, config.tectonicAgeMa);
  const heatFactor = (0.55 + 0.45 * config.internalHeat) * ageMaturity;

  // Precompute lat sin/cos tables
  const sinLat = new Float32Array(H);
  const cosLat = new Float32Array(H);
  for (let y = 0; y < H; y++) {
    const lat = (0.5 - (y + 0.5) / H) * Math.PI;
    sinLat[y] = Math.sin(lat);
    cosLat[y] = Math.cos(lat);
  }
  const cosLon = new Float32Array(W);
  const sinLon = new Float32Array(W);
  for (let x = 0; x < W; x++) {
    const lon = ((x + 0.5) / W - 0.5) * Math.PI * 2;
    cosLon[x] = Math.cos(lon);
    sinLon[x] = Math.sin(lon);
  }

  let seaLevelRaw = 0;
  if (isBlankOcean) {
    // Pristine open-ocean canvas: calm deep abyssal seafloor (-3.0 to -4.0 km) with zero pre-made landmasses
    for (let y = 0; y < H; y++) {
      const sy = sinLat[y];
      const cy = cosLat[y];
      for (let x = 0; x < W; x++) {
        const idx = y * W + x;
        const px = cy * cosLon[x];
        const py = sy;
        const pz = cy * sinLon[x];
        const abyssNoise = fbm3D(
          px * 2.4 + sOff[0],
          py * 2.4 + sOff[1],
          pz * 2.4 + sOff[2],
          3,
        );
        rawElev[idx] = -0.34 + abyssNoise * 0.045;
        stressArr[idx] = 0;
        plateIds[idx] = 0;
        boundaryData[idx] = 0;
      }
    }
  } else {

  for (let y = 0; y < H; y++) {
    const sy = sinLat[y];
    const cy = cosLat[y];
    for (let x = 0; x < W; x++) {
      const idx = y * W + x;
      const px = cy * cosLon[x];
      const py = sy;
      const pz = cy * sinLon[x];

      // Domain-warp query point for organic plate boundaries & coastlines
      const wx = fbm3D(px * 2.15 + sOff[0], py * 2.15 + sOff[1], pz * 2.15 + sOff[2], 3);
      const wy = fbm3D(px * 2.15 + sOff[0] + 17.3, py * 2.15 + sOff[1] - 9.1, pz * 2.15 + sOff[2] + 5.7, 3);
      const wz = fbm3D(px * 2.15 + sOff[0] - 11.4, py * 2.15 + sOff[1] + 13.8, pz * 2.15 + sOff[2] - 7.2, 3);
      const warpAmp = 0.24;
      const q = normVec3({
        x: px + wx * warpAmp,
        y: py + wy * warpAmp,
        z: pz + wz * warpAmp,
      });

      // Find nearest & second nearest plates via spherical dot product
      let bestIdx = 0;
      let secondIdx = 1;
      let bestDot = -2;
      let secondDot = -2;

      for (let i = 0; i < plateCount; i++) {
        const sp = plates[i].seedPoint;
        const d = q.x * sp.x + q.y * sp.y + q.z * sp.z;
        if (d > bestDot) {
          secondDot = bestDot;
          secondIdx = bestIdx;
          bestDot = d;
          bestIdx = i;
        } else if (d > secondDot) {
          secondDot = d;
          secondIdx = i;
        }
      }

      const p1 = plates[bestIdx];
      const p2 = plates[secondIdx];
      plateIds[idx] = bestIdx;

      // Angular distance to boundary (approx radians)
      const d1 = Math.acos(Math.max(-1, Math.min(1, bestDot)));
      const d2 = Math.acos(Math.max(-1, Math.min(1, secondDot)));
      const edgeDist = Math.max(0, (d2 - d1) * 0.5);

      // Compute relative velocity projected onto boundary normal (pointing from p1 toward p2)
      const pVec: Vec3 = { x: px, y: py, z: pz };
      const v1 = plateVelocityAt(p1, pVec);
      const v2 = plateVelocityAt(p2, pVec);
      const relV: Vec3 = { x: v1.x - v2.x, y: v1.y - v2.y, z: v1.z - v2.z };

      // Direction from plate 1 center to plate 2 center projected into tangent plane at pVec
      const rawN: Vec3 = {
        x: p2.seedPoint.x - p1.seedPoint.x,
        y: p2.seedPoint.y - p1.seedPoint.y,
        z: p2.seedPoint.z - p1.seedPoint.z,
      };
      const nDotP = dot(rawN, pVec);
      const bNormal = normVec3({
        x: rawN.x - pVec.x * nDotP,
        y: rawN.y - pVec.y * nDotP,
        z: rawN.z - pVec.z * nDotP,
      });

      // Positive = converging, negative = diverging
      const convergence = dot(relV, bNormal);
      const shear = Math.hypot(
        relV.x - bNormal.x * convergence,
        relV.y - bNormal.y * convergence,
        relV.z - bNormal.z * convergence,
      );

      // Crisp boundary line mask for visual overlay
      boundaryData[idx] = Math.exp(-Math.pow(edgeDist / 0.011, 2));

      // Rotate query back into the host plate's frame so continents visibly drift as coherent landmasses!
      const pPlate =
        driftScale > 0.001
          ? rotateAroundAxis(pVec, p1.eulerPole, -p1.angularSpeed * driftScale * 0.85)
          : pVec;

      // Macro continental/oceanic shelf base + broad interior undulations
      const macroNoise = fbm3D(
        pPlate.x * 3.2 + sOff[0] + 4.1,
        pPlate.y * 3.2 + sOff[1] - 3.7,
        pPlate.z * 3.2 + sOff[2] + 8.2,
        4,
      );
      const ridgeNoise = ridgedFbm3D(
        pPlate.x * 6.8 + sOff[0] - 6.3,
        pPlate.y * 6.8 + sOff[1] + 2.9,
        pPlate.z * 6.8 + sOff[2] - 4.8,
        3,
      );

      let elev = p1.baseElevation + macroNoise * (p1.isContinental ? 0.14 : 0.10);
      let stress = 0;

      // Smooth continental passive margin shelf transition when adjacent to oceanic plate
      if (p1.isContinental !== p2.isContinental) {
        const shelfBlend = smoothstep(0.0, 0.11, edgeDist);
        const avgElev = (p1.baseElevation + p2.baseElevation) * 0.5;
        elev = avgElev + (elev - avgElev) * shelfBlend;
      }

      // Tectonic fold-and-thrust wave & gentle along-strike variation (ZERO closed-ring swirl cutters!)
      const strikeWarp = fbm3D(
        pPlate.x * 4.4 + sOff[0] + 13.7,
        pPlate.y * 4.4 + sOff[1] - 9.1,
        pPlate.z * 4.4 + sOff[2] + 6.4,
        3,
      );
      const foldBands = 0.5 + 0.5 * Math.sin(edgeDist * 52.0 + strikeWarp * 4.8);
      const spineCrest = Math.pow(Math.max(0, ridgeNoise), 1.35);
      const foothillWave = 0.5 + 0.5 * fbm3D(
        pPlate.x * 10.5 + sOff[0] - 8.1,
        pPlate.y * 10.5 - sOff[1] + 5.6,
        pPlate.z * 10.5 + sOff[2] + 12.2,
        2,
      );

      // Apply plate boundary geodynamics!
      if (convergence > 0.03) {
        const convMag = Math.min(1.28, convergence * 2.25) * heatFactor;
        if (p1.isContinental && p2.isContinental) {
          // Continent-Continent Orogeny (Himalayan/Alpine thrust-fold cordillera + Tibetan-style back-arc plateau)
          const mainBelt = Math.exp(-Math.pow(edgeDist / 0.105, 2));
          const subRanges = Math.exp(-Math.pow((edgeDist - 0.13) / 0.095, 2));
          const backPlateau =
            p1.baseElevation >= p2.baseElevation
              ? Math.exp(-Math.pow((edgeDist - 0.175) / 0.115, 2)) * 0.24
              : 0;
          const thrustMod = 0.72 + 0.28 * foldBands;
          const rangeProfile = (0.20 + 0.56 * spineCrest) * thrustMod;
          elev +=
            convMag *
            (mainBelt * rangeProfile +
              subRanges * (0.10 + 0.18 * foothillWave * thrustMod) +
              backPlateau * (0.78 + 0.22 * ridgeNoise));
          stress += convMag * Math.min(1.0, mainBelt + subRanges * 0.45);
        } else if (p1.isContinental && !p2.isContinental) {
          // Overriding Continental Margin (Andean volcanic cordillera + high Altiplano plateau + steep foreland drop)
          const cordillera = Math.exp(-Math.pow((edgeDist - 0.048) / 0.058, 2));
          const altiplano = Math.exp(-Math.pow((edgeDist - 0.115) / 0.075, 2));
          const thrustMod = 0.76 + 0.24 * foldBands;
          const rangeProfile = (0.18 + 0.54 * spineCrest) * thrustMod;
          elev +=
            convMag *
            (cordillera * rangeProfile +
              altiplano * (0.14 + 0.16 * foothillWave));
          stress += convMag * Math.min(1.0, cordillera + altiplano * 0.35);
        } else if (!p1.isContinental && p2.isContinental) {
          // Subducting Oceanic Plate -> Deep Abyssal Trench!
          const trench = Math.exp(-Math.pow((edgeDist - 0.015) / 0.032, 2));
          elev -= convMag * trench * 0.42;
          stress += convMag * trench * 0.85;
        } else {
          // Ocean-Ocean Subduction: Older/slower plate subducts -> Deep trench on one side, CURVED VOLCANIC ISLAND ARC on the other!
          const p1Overrides = p1.angularSpeed * p1.angularSpeed <= p2.angularSpeed * p2.angularSpeed;
          if (p1Overrides) {
            // Curved volcanic island arc offset behind the trench!
            const arcBand = Math.exp(-Math.pow((edgeDist - 0.058) / 0.034, 2));
            // Periodic discrete volcanic islands along the arc
            const islandPulse = Math.max(
              0,
              0.5 + 0.5 * valueNoise3D(px * 22 + sOff[0], py * 22 + sOff[1], pz * 22 + sOff[2]),
            );
            const islandPeaks = Math.pow(islandPulse, 1.55) * (0.55 + 0.45 * ridgeNoise);
            elev += convMag * arcBand * (0.16 + 0.62 * islandPeaks);
            stress += convMag * arcBand * 0.9;
          } else {
            // Deep oceanic subduction trench (Mariana-style)
            const trench = Math.exp(-Math.pow((edgeDist - 0.014) / 0.028, 2));
            elev -= convMag * trench * 0.48;
            stress += convMag * trench * 0.75;
          }
        }
      } else if (convergence < -0.03) {
        const divMag = Math.min(1.2, -convergence * 2.0) * heatFactor;
        if (!p1.isContinental && !p2.isContinental) {
          // Mid-Ocean Ridge + Axial Rift Valley
          const swell = Math.exp(-Math.pow(edgeDist / 0.10, 2));
          const axialRift = Math.exp(-Math.pow(edgeDist / 0.016, 2));
          elev += divMag * (swell * 0.18 - axialRift * 0.08);
          stress -= divMag * swell * 0.8;
        } else {
          // Continental Rift Valley + Uplifted Shoulders
          const riftValley = Math.exp(-Math.pow(edgeDist / 0.045, 2));
          const shoulders = Math.exp(-Math.pow((edgeDist - 0.075) / 0.045, 2));
          elev += divMag * (-riftValley * 0.30 + shoulders * 0.11);
          stress -= divMag * riftValley * 0.9;
        }
      } else if (shear > 0.08) {
        // Transform fault scarp
        const fault = Math.exp(-Math.pow(edgeDist / 0.025, 2));
        elev += (ridgeNoise - 0.45) * fault * shear * 0.22;
        stress += fault * shear * 0.35;
      }

      // Add Mantle Plume Hotspot Volcanic Island Chains
      for (let c = 0; c < hotspots.length; c++) {
        const chain = hotspots[c].islands;
        for (let k = 0; k < chain.length; k++) {
          const isl = chain[k];
          const dx = px - isl.position.x;
          const dy = py - isl.position.y;
          const dz = pz - isl.position.z;
          const distSq = dx * dx + dy * dy + dz * dz;
          const r2 = isl.radiusRad * isl.radiusRad * 6.5;
          if (distSq < r2) {
            const dist = Math.sqrt(distSq);
            const cone = Math.exp(-Math.pow(dist / isl.radiusRad, 1.85));
            const apron = Math.exp(-Math.pow(dist / (isl.radiusRad * 2.1), 2));
            elev += isl.heightNorm * (cone * 0.82 + apron * 0.24);
            if (isl.isActive) {
              stress += cone * 0.7;
            }
          }
        }
      }

      rawElev[idx] = elev;
      stressArr[idx] = Math.max(-1, Math.min(1, stress));
    }
  }

  // Calibrate sea level using area-weighted (cos(lat)) quantile so oceanCoverage matches target!
  const samples: { v: number; w: number }[] = [];
  let totalWeight = 0;
  for (let y = 0; y < H; y += 2) {
    const w = cosLat[y];
    for (let x = 0; x < W; x += 2) {
      samples.push({ v: rawElev[y * W + x], w });
      totalWeight += w;
    }
  }
  samples.sort((a, b) => a.v - b.v);
  const targetWeight = totalWeight * Math.max(0.05, Math.min(0.95, config.oceanCoverage));
  let acc = 0;
  for (let i = 0; i < samples.length; i++) {
    acc += samples[i].w;
    if (acc >= targetWeight) {
      seaLevelRaw = samples[i].v;
      break;
    }
  }

  // Shift elevations so 0.0 = sea level, then apply Earth's bimodal hypsometric curve:
  // Broad continental plains & cratons stay at realistic lowland/tableland heights (0.1 - 1.6 km)
  // while ONLY active convergent orogeny mountain belts & high volcanic peaks climb to 4 - 9 km!
  // This prevents flat equatorial continents from turning into artificial frozen snow plateaus.
  for (let i = 0; i < W * H; i++) {
    const shifted = rawElev[i] - seaLevelRaw;
    if (shifted > 0) {
      const orogenyMask = smoothstep(0.06, 0.52, Math.max(0, stressArr[i]));
      // Calm, flat sedimentary craton plains (0.05 - 1.3 km); active convergent belts climb cleanly to 4 - 9 km!
      const plainElev = Math.pow(shifted, 1.40) * 0.54;
      const mountainElev = shifted * 1.15;
      rawElev[i] = Math.min(0.98, plainElev + (mountainElev - plainElev) * orogenyMask);
    } else {
      rawElev[i] = Math.max(-1.0, shifted * 1.15);
    }
  }
  }

  // ---------------------------------------------------------------------------
  // Real Spherical Stream-Power Fluvial & Glacial Mountain Erosion (U - K A^m S^n)
  // Carves authentic dendritic branching mountain valleys, transverse passes,
  // and sharp interfluve watershed divides directly into the tectonic relief!
  // ---------------------------------------------------------------------------
  const valleyMask = new Float32Array(W * H);
  {
    const nCells = W * H;
    const areaBuf = new Float32Array(nCells);
    const nextElev = new Float32Array(nCells);
    const incAcc = new Float32Array(nCells);
    const BUCKETS = 512;
    const bucketCounts = new Int32Array(BUCKETS);
    const bucketOffsets = new Int32Array(BUCKETS);
    const sortedLand = new Int32Array(nCells);
    const erodIters = fastPreview ? 3 : 8;
    const dxOff = [-1, 0, 1, -1, 1, -1, 0, 1];
    const dyOff = [-1, -1, -1, 0, 0, 1, 1, 1];

    for (let iter = 0; iter < erodIters; iter++) {
      bucketCounts.fill(0);
      let landCount = 0;
      for (let i = 0; i < nCells; i++) {
        const h = rawElev[i];
        if (h > 0.025) {
          const b = Math.min(BUCKETS - 1, Math.max(0, (h * (BUCKETS - 1)) | 0));
          bucketCounts[b]++;
          landCount++;
        }
      }
      if (landCount === 0) break;

      // Build descending elevation bucket offsets (highest peaks first!)
      let cursor = 0;
      for (let b = BUCKETS - 1; b >= 0; b--) {
        bucketOffsets[b] = cursor;
        cursor += bucketCounts[b];
      }
      for (let i = 0; i < nCells; i++) {
        const h = rawElev[i];
        if (h > 0.025) {
          const b = Math.min(BUCKETS - 1, Math.max(0, (h * (BUCKETS - 1)) | 0));
          sortedLand[bucketOffsets[b]++] = i;
        }
      }

      areaBuf.fill(0);
      nextElev.set(rawElev);

      // Route drainage area downhill from peaks -> valleys -> sea & incise via Stream-Power Law
      for (let k = 0; k < landCount; k++) {
        const idx = sortedLand[k];
        const y = (idx / W) | 0;
        const x = idx - y * W;
        const h = rawElev[idx];
        const cLat = Math.max(0.18, cosLat[y]);
        const myArea = areaBuf[idx] + cLat;
        areaBuf[idx] = myArea;

        // Steepest spherical downhill 8-neighbor
        let bestIdx = -1;
        let bestSlope = 0;
        let bestH = h;
        for (let d = 0; d < 8; d++) {
          const ny = y + dyOff[d];
          if (ny < 0 || ny >= H) continue;
          const nx = (x + dxOff[d] + W) % W;
          const nIdx = ny * W + nx;
          const nh = rawElev[nIdx];
          if (nh < h) {
            const dist =
              dxOff[d] === 0 ? 1.0 : dyOff[d] === 0 ? cLat : Math.hypot(cLat, 1.0);
            const slp = (h - nh) / dist;
            if (slp > bestSlope) {
              bestSlope = slp;
              bestIdx = nIdx;
              bestH = nh;
            }
          }
        }

        const mMask = Math.min(
          1.0,
          smoothstep(0.12, 0.36, h) * 0.72 +
            smoothstep(0.06, 0.45, Math.max(0, stressArr[idx])) * 0.65,
        );

        if (bestIdx >= 0) {
          areaBuf[bestIdx] += myArea;
          if (mMask > 0.02 && bestSlope > 0.002) {
            // Stream-power incision K * A^0.46 * S^0.95 (carves deep dendritic gorges & passes!)
            const rawCut =
              0.088 *
              Math.pow(myArea, 0.46) *
              Math.pow(bestSlope, 0.95) *
              mMask;
            const cut = Math.min((h - bestH) * 0.56, rawCut);
            nextElev[idx] = Math.max(0.012, h - cut);
            incAcc[idx] += cut;
          }
        }

        // Tectonic uplift keeps un-incised main watershed divides sharp & towering
        if (myArea < 2.2 * cLat && mMask > 0.25) {
          nextElev[idx] = Math.min(0.98, nextElev[idx] + 0.011 * mMask);
        }
      }

      // Thermal talus relaxation along over-steepened valley walls (concave-up alpine profiles)
      for (let y = 1; y < H - 1; y++) {
        const row = y * W;
        for (let x = 0; x < W; x++) {
          const idx = row + x;
          const h = nextElev[idx];
          if (h < 0.08) {
            rawElev[idx] = h;
            continue;
          }
          const xL = (x - 1 + W) % W;
          const xR = (x + 1) % W;
          const avg =
            (nextElev[row + xL] +
              nextElev[row + xR] +
              nextElev[(y - 1) * W + x] +
              nextElev[(y + 1) * W + x]) *
            0.25;
          const lap = avg - h;
          // Gentle diffusion mostly on steep talus aprons while preserving sharp divides
          if (Math.abs(lap) > 0.032) {
            rawElev[idx] = h + lap * 0.22;
          } else {
            rawElev[idx] = h;
          }
        }
      }
      // Copy polar rows
      for (let x = 0; x < W; x++) {
        rawElev[x] = nextElev[x];
        rawElev[(H - 1) * W + x] = nextElev[(H - 1) * W + x];
      }
    }

    // Normalize cumulative valley incision into smooth [0, 1] valleyMask for GPU shading
    for (let i = 0; i < nCells; i++) {
      valleyMask[i] = Math.min(1.0, incAcc[i] * 5.2);
    }
  }

  onProgress?.(60, 'Modeling atmospheric winds, rainfall & ocean gyres…');

  // Solve land-aware barotropic ocean currents first so coastal moisture reflects warm/cold currents!
  const currentsW = fastPreview ? 4 : CURRENTS_GRID_W;
  const currentsH = fastPreview ? 4 : CURRENTS_GRID_H;
  const currentsData = fastPreview
    ? new Float32Array(currentsW * currentsH * 4)
    : solveOceanCurrents(rawElev, W, H);

  // ---------------------------------------------------------------------------
  // Smooth 2D Spherical Atmospheric Moisture Advection + Lateral Eddy Diffusion
  // Completely eliminates 1D horizontal latitude streaks & sharp 30°/60° wind flips!
  // ---------------------------------------------------------------------------
  const bandBaseGrid = new Float32Array(W * H);
  const airMoist = new Float32Array(W * H);
  const airMoistNext = new Float32Array(W * H);
  const windU = new Float32Array(W * H);
  const windV = new Float32Array(W * H);

  for (let y = 0; y < H; y++) {
    const sy = sinLat[y];
    const cy = cosLat[y];
    const latRad = (0.5 - (y + 0.5) / H) * Math.PI;
    const latDeg = (latRad * 180) / Math.PI;

    for (let x = 0; x < W; x++) {
      const idx = y * W + x;
      const px = cy * cosLon[x];
      const py = sy;
      const pz = cy * sinLon[x];

      // Rossby-wave planetary meander of the ITCZ and subtropical highs (breaks straight horizontal bands!)
      const rossbyShiftDeg =
        fbm3D(px * 1.9 + sOff[0] + 13.7, py * 1.9 + sOff[1] - 6.4, pz * 1.9 + sOff[2] + 21.3, 3) * 14.5;
      const climateVar =
        fbm3D(px * 3.4 - sOff[0] + 7.2, py * 3.4 + sOff[1] + 18.5, pz * 3.4 - sOff[2] - 4.1, 3);
      const effLatDeg = latDeg + rossbyShiftDeg;
      const absEffLat = Math.abs(effLatDeg);

      // Smooth Hadley / Ferrel / Polar moisture belt baseline
      const itcz = Math.exp(-Math.pow(absEffLat / 16.5, 2)) * 0.72;
      const subtropDry = Math.exp(-Math.pow((absEffLat - 28.0) / 13.5, 2)) * 0.44;
      const midLatWet = Math.exp(-Math.pow((absEffLat - 52.0) / 16.5, 2)) * 0.48;
      const polarDry = smoothstep(66, 88, absEffLat) * 0.34;
      bandBaseGrid[idx] = Math.max(
        0.08,
        Math.min(1.0, 0.39 + itcz + midLatWet - subtropDry - polarDry + climateVar * 0.14),
      );

      // Continuous smooth 2D prevailing winds (Trades diagonal equatorward-west, Westerlies diagonal poleward-east)
      // ZERO abrupt sign jump at 30° or 62°!
      const effLatRad = (effLatDeg * Math.PI) / 180;
      const uPrevail = -Math.cos(3.0 * effLatRad); // -1 at equator, +1 at 60°, smooth 0 crossings at 30°
      const vPrevail = -Math.sin(3.0 * effLatRad) * 0.42; // meridional convergence into ITCZ & storm tracks
      const eddyAngle = climateVar * 0.65;
      const ca = Math.cos(eddyAngle);
      const sa = Math.sin(eddyAngle);
      windU[idx] = uPrevail * ca - vPrevail * sa;
      windV[idx] = uPrevail * sa + vPrevail * ca;

      // Initial atmospheric humidity: high over warm oceans, moderate over cool oceans, lower over dry interiors
      if (rawElev[idx] <= 0) {
        let oceanThermal = 0;
        if (!fastPreview) {
          const cx = Math.min(currentsW - 1, Math.floor((x / W) * currentsW));
          const cyIdx = Math.min(currentsH - 1, Math.floor((y / H) * currentsH));
          oceanThermal = currentsData[(cyIdx * currentsW + cx) * 4 + 3];
        }
        // Warm ocean currents evaporate strongly; cold currents reduce coastal moisture
        const baseEvap = 0.72 + Math.cos(latRad) * 0.16 + oceanThermal * 0.14;
        airMoist[idx] = Math.max(0.32, Math.min(1.0, baseEvap));
      } else {
        airMoist[idx] = Math.max(0.12, bandBaseGrid[idx] * 0.72);
      }
    }
  }

  // Semi-Lagrangian 2D Moisture Advection + Isotropic Lateral Eddy Diffusion (16 iterations)
  // Smoothly carries oceanic air masses diagonally inland, dumps rain on windward mountains,
  // and laterally mixes air masses so rain shadows fan out naturally with ZERO horizontal laser streaks!
  const advectSteps = fastPreview ? 10 : 18;
  const stepCells = fastPreview ? 2.2 : 3.6;
  const orographicBonus = new Float32Array(W * H);

  for (let iter = 0; iter < advectSteps; iter++) {
    for (let y = 0; y < H; y++) {
      const cLatInv = 1.0 / Math.max(0.28, cosLat[y]);
      const yUp = Math.max(0, y - 1);
      const yDn = Math.min(H - 1, y + 1);
      for (let x = 0; x < W; x++) {
        const idx = y * W + x;
        const h = rawElev[idx];

        if (h <= 0) {
          // Ocean replenishes atmospheric humidity smoothly
          const xL = x === 0 ? W - 1 : x - 1;
          const xR = x === W - 1 ? 0 : x + 1;
          const avgNbr =
            (airMoist[y * W + xL] +
              airMoist[y * W + xR] +
              airMoist[yUp * W + x] +
              airMoist[yDn * W + x]) *
            0.25;
          airMoistNext[idx] = airMoist[idx] * 0.55 + avgNbr * 0.15 + Math.max(0.55, bandBaseGrid[idx]) * 0.30;
          continue;
        }

        // Backtrace along 2D wind vector (with cos(lat) compensation)
        const dx = windU[idx] * stepCells * Math.min(2.2, cLatInv);
        const dy = -windV[idx] * stepCells * 0.75; // -y is North in grid coordinates
        const srcX = (((x - dx) % W) + W) % W;
        const srcY = Math.max(0, Math.min(H - 1.001, y - dy));
        const ix0 = Math.floor(srcX);
        const iy0 = Math.floor(srcY);
        const ix1 = (ix0 + 1) % W;
        const iy1 = Math.min(H - 1, iy0 + 1);
        const fx = srcX - ix0;
        const fy = srcY - iy0;

        const m00 = airMoist[iy0 * W + ix0];
        const m10 = airMoist[iy0 * W + ix1];
        const m01 = airMoist[iy1 * W + ix0];
        const m11 = airMoist[iy1 * W + ix1];
        const advectedM = (m00 + (m10 - m00) * fx) * (1 - fy) + (m01 + (m11 - m01) * fx) * fy;

        const h00 = rawElev[iy0 * W + ix0];
        const h10 = rawElev[iy0 * W + ix1];
        const h01 = rawElev[iy1 * W + ix0];
        const h11 = rawElev[iy1 * W + ix1];
        const upwindH = (h00 + (h10 - h00) * fx) * (1 - fy) + (h01 + (h11 - h01) * fx) * fy;

        // Lateral eddy diffusion (5-point isotropic mix across rows & columns kills any row streaking!)
        const xL = x === 0 ? W - 1 : x - 1;
        const xR = x === W - 1 ? 0 : x + 1;
        const diffM =
          (airMoist[y * W + xL] +
            airMoist[y * W + xR] +
            airMoist[yUp * W + x] +
            airMoist[yDn * W + x]) *
          0.25;

        const blendedM = advectedM * 0.68 + diffM * 0.32;

        // Orographic lift (upslope condensation) & continental interior drying
        const slopeUp = Math.max(0, h - Math.max(0, upwindH));
        const orogLoss = slopeUp * 1.45 + Math.max(0, h - 0.24) * 0.12;
        const continentLoss = 0.022;
        airMoistNext[idx] = Math.max(0.05, Math.min(1.0, blendedM - continentLoss - orogLoss));

        if (iter === advectSteps - 1) {
          orographicBonus[idx] = Math.min(0.32, slopeUp * 2.4 * blendedM);
        }
      }
    }
    airMoist.set(airMoistNext);
  }

  // Combine global circulation bands + 2D advected air moisture + windward orographic lift, then apply 2 smooth diffusion passes
  const precipArr = new Float32Array(W * H);
  for (let i = 0; i < W * H; i++) {
    const rawP =
      rawElev[i] > 0
        ? (bandBaseGrid[i] * 0.48 + airMoist[i] * 0.56 + orographicBonus[i]) * config.climate.moisture
        : (bandBaseGrid[i] * 0.62 + airMoist[i] * 0.38) * config.climate.moisture;
    precipArr[i] = Math.max(0.03, Math.min(1.0, rawP));
  }

  // Final isotropic Gaussian-like smoothing passes over precipitation so biomes blend organically with zero bands
  const precipTmp = new Float32Array(W * H);
  const smoothPasses = fastPreview ? 2 : 4;
  for (let sp = 0; sp < smoothPasses; sp++) {
    for (let y = 0; y < H; y++) {
      const yU = Math.max(0, y - 1);
      const yD = Math.min(H - 1, y + 1);
      for (let x = 0; x < W; x++) {
        const xL = x === 0 ? W - 1 : x - 1;
        const xR = x === W - 1 ? 0 : x + 1;
        const c = precipArr[y * W + x];
        const card =
          precipArr[y * W + xL] +
          precipArr[y * W + xR] +
          precipArr[yU * W + x] +
          precipArr[yD * W + x];
        const diag =
          precipArr[yU * W + xL] +
          precipArr[yU * W + xR] +
          precipArr[yD * W + xL] +
          precipArr[yD * W + xR];
        precipTmp[y * W + x] = c * 0.25 + card * 0.125 + diag * 0.0625;
      }
    }
    precipArr.set(precipTmp);
  }

  onProgress?.(74, 'Growing tropical coral atolls & ocean gyres…');
  // Generate Darwinian coral atolls in warm tropical oceans (skip for Blank World canvas)
  const atolls =
    fastPreview || isBlankOcean ? [] : generateCoralAtolls(config, hotspots, rawElev, W, H);

  const seaShiftNorm = config.climate.seaLevelOffsetKm / Math.max(1, geo.maxReliefKm);
  const rivers =
    fastPreview || skipRivers || isBlankOcean
      ? []
      : (() => {
          onProgress?.(86, 'Carving mountain-to-sea dendritic river basins…');
          return solveRivers(
            rawElev,
            stressArr,
            precipArr,
            W,
            H,
            config.radiusKm,
            config.seed,
            sOff,
            seaShiftNorm,
          );
        })();

  onProgress?.(98, 'Finalizing planetary elevation atlas…');
  // Pack RGBA Float32Array for GPU texture upload
  const rgbaData = new Float32Array(W * H * 4);
  for (let i = 0; i < W * H; i++) {
    const o = i * 4;
    rgbaData[o] = rawElev[i];
    rgbaData[o + 1] = stressArr[i];
    rgbaData[o + 2] = valleyMask[i]; // Stream-power eroded alpine valley incision [0..1]
    rgbaData[o + 3] = precipArr[i];
  }

  return {
    width: W,
    height: H,
    rgbaData,
    plateIds,
    boundaryData,
    plates,
    hotspots,
    atolls,
    rivers,
    currentsData,
    currentsW,
    currentsH,
    seaLevelRaw,
    maxReliefKm: geo.maxReliefKm,
    seedOff: sOff,
  };
}

/**
 * Sample tectonic field bilinearly at a unit sphere position (Float64).
 */
export function sampleTectonicGrid(
  field: TectonicField,
  p: Vec3,
): { elev: number; stress: number; precip: number; plateId: number } {
  const { latRad, lonRad } = unitToLatLon(p);
  const u = (lonRad / (Math.PI * 2) + 0.5) * field.width - 0.5;
  const v = (0.5 - latRad / Math.PI) * field.height - 0.5;

  const x0 = ((Math.floor(u) % field.width) + field.width) % field.width;
  const x1 = (x0 + 1) % field.width;
  const y0 = Math.max(0, Math.min(field.height - 1, Math.floor(v)));
  const y1 = Math.max(0, Math.min(field.height - 1, y0 + 1));

  const fx = u - Math.floor(u);
  const fy = Math.max(0, Math.min(1, v - Math.floor(v)));

  const d = field.rgbaData;
  const i00 = (y0 * field.width + x0) * 4;
  const i10 = (y0 * field.width + x1) * 4;
  const i01 = (y1 * field.width + x0) * 4;
  const i11 = (y1 * field.width + x1) * 4;

  const bilerp = (ch: number) => {
    const a = d[i00 + ch] + (d[i10 + ch] - d[i00 + ch]) * fx;
    const b = d[i01 + ch] + (d[i11 + ch] - d[i01 + ch]) * fx;
    return a + (b - a) * fy;
  };

  const nearestIdx = Math.round(y0 + fy) * field.width + ((Math.round(x0 + fx) % field.width + field.width) % field.width);
  return {
    elev: bilerp(0),
    stress: bilerp(1),
    precip: bilerp(3),
    plateId: field.plateIds[nearestIdx] ?? 0,
  };
}

/**
 * Distance from point p to line segment [a, b] on the unit sphere (chord approx, exact at small & medium scales).
 */
function distToSegment3D(p: Vec3, a: Vec3, b: Vec3): number {
  const abx = b.x - a.x;
  const aby = b.y - a.y;
  const abz = b.z - a.z;
  const apx = p.x - a.x;
  const apy = p.y - a.y;
  const apz = p.z - a.z;
  const abLenSq = abx * abx + aby * aby + abz * abz;
  let t = 0;
  if (abLenSq > 1e-16) {
    t = Math.max(0, Math.min(1, (apx * abx + apy * aby + apz * abz) / abLenSq));
  }
  const cx = a.x + abx * t - p.x;
  const cy = a.y + aby * t - p.y;
  const cz = a.z + abz * t - p.z;
  return Math.hypot(cx, cy, cz);
}

/**
 * Evaluates full mathematical surface elevation (tectonic + fractal detail + all user micro/macro edits)
 * plus climate & biome classification on the CPU — matching the GLSL shader!
 */
export function evaluateSurfaceAtPoint(
  p: Vec3,
  config: PlanetConfig,
  field: TectonicField,
  edits: TerrainEditOp[],
): SurfaceProbe {
  const sample = sampleTectonicGrid(field, p);

  // Exact macro fractal + alpine ridge/valley/pass refinement matching GLSL fragment shader!
  let elevNorm = sample.elev + evalMacroSurfaceDelta(p, sample.elev, sample.stress, field.seedOff);

  const seaShiftNorm = config.climate.seaLevelOffsetKm / field.maxReliefKm;

  // Apply user terrain edits (brush strokes + Krita-style analytical polygon fills!)
  for (let i = 0; i < edits.length; i++) {
    const op = edits[i];
    if (op.kind === 'atoll') continue;

    if (isPolygonEditKind(op.kind) && op.polygon && op.polygon.length >= 3) {
      const verts = op.polygon;
      const meta =
        op.polyCenter && op.polyBoundRad
          ? { center: op.polyCenter, boundRad: op.polyBoundRad }
          : computePolygonMeta(verts);
      const center = meta.center;
      const boundRad = Math.max(1e-7, meta.boundRad);
      const edgeSoft = Math.max(1e-7, op.edgeSoftnessRad ?? boundRad * 0.10);
      const warpAmp =
        op.roughness * Math.min(boundRad * 0.13, Math.max(edgeSoft * 1.25, boundRad * 0.05));

      const dx = p.x - center.x;
      const dy = p.y - center.y;
      const dz = p.z - center.z;
      const distC = Math.hypot(dx, dy, dz);
      if (distC > boundRad + edgeSoft * 2.2 + warpAmp * 1.4) continue;

      const frame = buildPolyTangentFrame(center);
      const invRad = 1.0 / boundRad;
      const qx = (dx * frame.east.x + dy * frame.east.y + dz * frame.east.z) * invRad;
      const qy = (dx * frame.north.x + dy * frame.north.y + dz * frame.north.z) * invRad;

      let minD2 = 1e9;
      let signVal = 1.0;
      const n = verts.length;
      for (let k = 0; k < n; k++) {
        const va = verts[k];
        const vb = verts[(k + 1) % n];
        const ax = ((va.x - center.x) * frame.east.x + (va.y - center.y) * frame.east.y + (va.z - center.z) * frame.east.z) * invRad;
        const ay = ((va.x - center.x) * frame.north.x + (va.y - center.y) * frame.north.y + (va.z - center.z) * frame.north.z) * invRad;
        const bx = ((vb.x - center.x) * frame.east.x + (vb.y - center.y) * frame.east.y + (vb.z - center.z) * frame.east.z) * invRad;
        const by = ((vb.x - center.x) * frame.north.x + (vb.y - center.y) * frame.north.y + (vb.z - center.z) * frame.north.z) * invRad;

        const ex = bx - ax;
        const ey = by - ay;
        const wx = qx - ax;
        const wy = qy - ay;
        const eDot = ex * ex + ey * ey;
        const t = eDot > 1e-12 ? Math.max(0, Math.min(1, (wx * ex + wy * ey) / eDot)) : 0;
        const dfx = wx - ex * t;
        const dfy = wy - ey * t;
        const d2 = dfx * dfx + dfy * dfy;
        if (d2 < minD2) minD2 = d2;

        const c1 = qy >= ay;
        const c2 = qy < by;
        const c3 = ex * wy > ey * wx;
        if ((c1 && c2 && c3) || (!c1 && !c2 && !c3)) {
          signVal = -signVal;
        }
      }

      const sd = signVal * Math.sqrt(minD2) * boundRad;
      const seedP = ((op.seed % 97) + 97) % 97;
      const coastN =
        valueNoise3D(qx * 2.8 + seedP * 0.13, qy * 2.8 - seedP * 0.09, seedP * 0.23) * 0.65 +
        valueNoise3D(qx * 6.4 - seedP * 0.11, qy * 6.4 + seedP * 0.17, seedP * 0.51) * 0.35;
      const sdEff = sd + coastN * warpAmp;
      const inland = Math.max(0, Math.min(1, -sdEff / Math.max(edgeSoft * 1.45, boundRad * 0.28)));
      const hillN =
        0.5 +
        0.5 *
          (valueNoise3D(qx * 1.85 + seedP * 0.19, qy * 1.85 - seedP * 0.14, seedP * 0.37) * 0.65 +
            valueNoise3D(qx * 4.1 - seedP * 0.21, qy * 4.1 + seedP * 0.08, seedP * 0.61) * 0.35);
      const sizeRelief = Math.max(0.035, Math.min(1.0, Math.pow(boundRad / 0.035, 0.48)));

      if (op.kind === 'poly_land') {
        const shelfBlend = 1.0 - smoothstep(0.0, edgeSoft * 1.25, sdEff);
        if (shelfBlend > 0.001) {
          const hIn = smoothstep(0.0, edgeSoft * 0.95, Math.max(0, -sdEff));
          const landH =
            seaShiftNorm +
            (0.002 + op.strength * sizeRelief * (0.10 * hIn + 0.17 * inland)) * (0.72 + 0.56 * hillN);
          const shelfT = smoothstep(0.0, edgeSoft * 1.25, Math.max(0, sdEff));
          const shelfH = seaShiftNorm + (Math.min(seaShiftNorm, elevNorm) - seaShiftNorm) * shelfT;
          const targetLand = sdEff <= 0 ? landH : shelfH;
          elevNorm = Math.max(elevNorm, elevNorm + (targetLand - elevNorm) * shelfBlend);
        }
      } else if (op.kind === 'poly_sea') {
        const basinBlend = 1.0 - smoothstep(0.0, edgeSoft * 1.0, sdEff);
        if (basinBlend > 0.001) {
          const dIn = smoothstep(0.0, edgeSoft * 0.9, Math.max(0, -sdEff));
          const seaH =
            seaShiftNorm -
            (0.0025 + op.strength * sizeRelief * (0.15 * dIn + 0.24 * inland)) * (0.80 + 0.40 * hillN);
          const bankT = smoothstep(0.0, edgeSoft * 1.0, Math.max(0, sdEff));
          const bankH = seaShiftNorm + (Math.max(seaShiftNorm, elevNorm) - seaShiftNorm) * bankT;
          const targetSea = sdEff <= 0 ? seaH : bankH;
          elevNorm = Math.min(elevNorm, elevNorm + (targetSea - elevNorm) * basinBlend);
        }
      } else if (op.kind === 'poly_mountain') {
        const mBlend = 1.0 - smoothstep(-edgeSoft * 0.15, edgeSoft * 0.95, sdEff);
        if (mBlend > 0.001) {
          const rA = 1 - Math.abs(valueNoise3D(qx * 2.9 + seedP * 0.21, qy * 2.9 - seedP * 0.17, seedP * 0.43));
          const peaks = Math.pow(Math.max(0.001, rA), 1.35);
          const mScale = Math.max(0.12, Math.min(1.0, Math.pow(boundRad / 0.025, 0.35)));
          const mGain = op.strength * mScale * mBlend * (0.28 + 0.72 * inland) * (0.34 + 0.98 * peaks);
          elevNorm = Math.max(elevNorm, seaShiftNorm + 0.04 * mScale * mBlend) + mGain;
        }
      } else if (op.kind === 'poly_flatten') {
        const fBlend = 1.0 - smoothstep(-edgeSoft * 0.15, edgeSoft * 0.85, sdEff);
        elevNorm = elevNorm + (op.strength - elevNorm) * (fBlend * 0.92);
      }
      continue;
    }

    const dist = distToSegment3D(p, op.p0, op.p1);
    if (dist >= op.radiusRad) continue;
    const u = dist / op.radiusRad;
    const falloff = (1 - u * u) * (1 - u * u);
    const localDetail =
      1 +
      op.roughness *
        0.55 *
        valueNoise3D(
          p.x / Math.max(1e-5, op.radiusRad * 0.28) + op.seed,
          p.y / Math.max(1e-5, op.radiusRad * 0.28) - op.seed,
          p.z / Math.max(1e-5, op.radiusRad * 0.28) + op.seed * 0.5,
        );

    switch (op.kind) {
      case 'raise':
        elevNorm += op.strength * falloff * localDetail;
        break;
      case 'lower':
        elevNorm -= op.strength * falloff * localDetail;
        break;
      case 'mountain': {
        const ridge = 1 - Math.abs(
          valueNoise3D(
            p.x / Math.max(1e-5, op.radiusRad * 0.35) + op.seed,
            p.y / Math.max(1e-5, op.radiusRad * 0.35),
            p.z / Math.max(1e-5, op.radiusRad * 0.35) - op.seed,
          ),
        );
        elevNorm += op.strength * falloff * (0.45 + 0.95 * ridge * ridge);
        break;
      }
      case 'island': {
        const cone = Math.exp(-u * u * 3.8);
        const caldera = u < 0.22 ? (0.22 - u) * 0.85 : 0;
        elevNorm = Math.max(elevNorm, -0.06) + op.strength * (cone * localDetail - caldera * 0.4);
        break;
      }
      case 'river': {
        const vCarve = Math.pow(Math.max(0, 1 - u), 1.65);
        elevNorm -= op.strength * vCarve;
        break;
      }
      case 'flatten': {
        const blend = Math.min(1, falloff * 0.88);
        elevNorm = elevNorm + (op.strength - elevNorm) * blend;
        break;
      }
      case 'smooth': {
        const blend = Math.min(0.85, falloff * op.strength * 2.2);
        elevNorm = elevNorm + (sample.elev - elevNorm) * blend;
        break;
      }
      case 'crater': {
        const bowl = u < 0.7 ? -Math.cos((u / 0.7) * Math.PI * 0.5) * 0.85 : 0;
        const rim = Math.exp(-Math.pow((u - 0.74) / 0.14, 2)) * 0.42;
        elevNorm += op.strength * (bowl + rim);
        break;
      }
    }
  }

  // Evaluate analytical Coral Atolls (natural + user-generated, matching GLSL shader!)
  let inAtollLagoon = false;
  let onAtollRim = false;
  const userAtolls: CoralAtoll[] = [];
  for (let i = 0; i < edits.length; i++) {
    const at = edits[i].atoll;
    if (at) userAtolls.push(at);
  }
  const totalAtolls = field.atolls.length + userAtolls.length;
  for (let i = 0; i < totalAtolls; i++) {
    const at = i < field.atolls.length ? field.atolls[i] : userAtolls[i - field.atolls.length];
    const dx = p.x - at.position.x;
    const dy = p.y - at.position.y;
    const dz = p.z - at.position.z;
    const dist = Math.hypot(dx, dy, dz);
    if (dist > at.outerRadiusRad * 2.1) continue;

    // Local tangent angle for organic oval + tidal pass breaks
    const { latRad: aLat, lonRad: aLon } = unitToLatLon(at.position);
    const ex = -Math.sin(aLon);
    const ez = Math.cos(aLon);
    const nx = -Math.sin(aLat) * Math.cos(aLon);
    const ny = Math.cos(aLat);
    const nz = -Math.sin(aLat) * Math.sin(aLon);
    const lx = dx * ex + dz * ez;
    const ly = dx * nx + dy * ny + dz * nz;
    const ang = Math.atan2(ly, lx);

    const warp =
      1.0 +
      0.14 * Math.sin(ang * 2.0 + at.seed) +
      0.08 * Math.cos(ang * 3.0 - at.seed * 1.7) +
      0.05 * Math.sin(ang * 5.0 + at.seed * 0.6);
    const rEff = at.outerRadiusRad * warp;
    const p1 = Math.abs(Math.sin((ang - at.passAngle) * 0.5));
    const p2 = Math.abs(Math.sin((ang - at.passAngle - 2.35) * 0.5));
    const passCut = smoothstep(0.06, 0.16, p1) * smoothstep(0.05, 0.13, p2);

    const outerMask = 1.0 - smoothstep(rEff * 1.05, rEff * 1.65, dist);
    const rimDist = Math.abs(dist - rEff);
    const rimGauss = Math.exp(-Math.pow(rimDist / Math.max(1e-5, at.rimWidthRad), 2));
    const innerLagoon = 1.0 - smoothstep(rEff - at.rimWidthRad * 0.9, rEff + at.rimWidthRad * 0.2, dist);

    let atollElev = seaShiftNorm - at.lagoonDepthNorm;
    atollElev =
      atollElev +
      rimGauss * (at.rimHeightNorm * passCut + at.lagoonDepthNorm * (0.45 + 0.55 * passCut));
    if (at.hasCentralPeak && dist < rEff * 0.52) {
      const cone = Math.exp(-Math.pow(dist / (rEff * 0.24), 2));
      atollElev = Math.max(atollElev, seaShiftNorm - at.lagoonDepthNorm + at.peakHeightNorm * cone);
    }

    if (outerMask > 0.01) {
      elevNorm = elevNorm + (atollElev - elevNorm) * outerMask;
      if (rimGauss > 0.45 && passCut > 0.4) onAtollRim = true;
      else if (innerLagoon > 0.5 && elevNorm < seaShiftNorm) inAtollLagoon = true;
    }
  }

  // Apply sea level offset
  elevNorm -= seaShiftNorm;

  const elevationKm = elevNorm * field.maxReliefKm;
  const { latRad, lonRad } = unitToLatLon(p);
  const latDeg = (latRad * 180) / Math.PI;
  const lonDeg = (lonRad * 180) / Math.PI;

  // Temperature (°C): insolation + greenhouse + elevation lapse rate (-6.4°C/km)
  const cosLat = Math.cos(latRad);
  const tiltFactor = 1 + (config.climate.axialTiltDeg - 23.4) * 0.004;
  const baseTemp =
    -26 +
    57 * Math.pow(Math.max(0, cosLat), 0.78 * tiltFactor) * config.climate.solarFlux +
    (config.climate.greenhouse - 1.0) * 18;
  const lapse = elevationKm > 0 ? elevationKm * 6.4 : 0;
  const temperatureC = baseTemp - lapse;

  const precipitationMm = Math.round(
    Math.max(25, Math.min(4200, sample.precip * 2650 * config.climate.moisture)),
  );

  let biome = classifyBiome(elevationKm, temperatureC, precipitationMm, field.maxReliefKm);
  if (onAtollRim && elevationKm >= 0) biome = 'Coral Atoll';
  else if (inAtollLagoon && elevationKm < 0) biome = 'Atoll Lagoon';

  const plate = field.plates[sample.plateId] ?? field.plates[0];

  return {
    valid: true,
    latDeg,
    lonDeg,
    unitPos: p,
    elevationKm,
    temperatureC,
    precipitationMm,
    biome,
    plateName: plate ? plate.name : 'Unknown Plate',
    crustType: plate?.isContinental ? 'Continental' : 'Oceanic',
    stress: sample.stress,
  };
}

export function classifyBiome(
  elevKm: number,
  tempC: number,
  precipMm: number,
  maxReliefKm: number,
): string {
  if (elevKm < -maxReliefKm * 0.42) return 'Abyssal Trench';
  if (elevKm < -0.45) return 'Deep Ocean Basin';
  if (elevKm < 0) return 'Continental Shelf';
  if (tempC < -10) return 'Polar Ice Sheet';
  if (tempC < -1.5 && elevKm > 1.8) return 'Alpine Snow & Glaciers';
  if (elevKm > maxReliefKm * 0.36 && tempC < 4) return 'Alpine Tundra';
  if (tempC < 1) return 'Subarctic Tundra';
  if (tempC < 8) {
    return precipMm > 520 ? 'Boreal Taiga' : 'Cold Steppe';
  }
  if (tempC < 19) {
    if (precipMm < 320) return 'Temperate Desert';
    if (precipMm < 720) return 'Temperate Grassland';
    if (precipMm < 1500) return 'Temperate Deciduous Forest';
    return 'Temperate Rainforest';
  }
  if (precipMm < 340) return 'Subtropical Desert';
  if (precipMm < 820) return 'Savanna & Dry Woodland';
  if (precipMm < 1650) return 'Tropical Seasonal Forest';
  return 'Equatorial Rainforest';
}

/**
 * Re-solves barotropic ocean currents against the LIVE edited land/ocean mask
 * (including brush strokes, lasso polygons, generated landforms, and sea-level offsets)
 * so ocean gyres dynamically deflect around newly sculpted continents and flow through
 * newly carved straits/seaways! Runs in ~6-12ms on the 128x64 ocean grid.
 */
export function recomputeOceanCurrentsWithEdits(
  config: PlanetConfig,
  field: TectonicField,
  edits: TerrainEditOp[],
): Float32Array {
  const W = CURRENTS_GRID_W;
  const H = CURRENTS_GRID_H;
  const seaShiftNorm = config.climate.seaLevelOffsetKm / Math.max(1, field.maxReliefKm);

  // Filter edits to those wide enough to influence the ~150km ocean current grid (skip tiny micro strokes & tiny atolls)
  const relevantEdits: {
    cx: number;
    cy: number;
    cz: number;
    maxDistSq: number;
  }[] = [];

  for (let i = 0; i < edits.length; i++) {
    const op = edits[i];
    if (op.kind === 'atoll') continue;
    if (isPolygonEditKind(op.kind) && op.polygon && op.polygon.length >= 3) {
      const meta =
        op.polyCenter && op.polyBoundRad
          ? { center: op.polyCenter, boundRad: op.polyBoundRad }
          : computePolygonMeta(op.polygon);
      if (meta.boundRad < 0.004) continue;
      const edgeSoft = Math.max(1e-6, op.edgeSoftnessRad ?? meta.boundRad * 0.1);
      const maxDist = meta.boundRad + edgeSoft * 2.5;
      relevantEdits.push({
        cx: meta.center.x,
        cy: meta.center.y,
        cz: meta.center.z,
        maxDistSq: maxDist * maxDist,
      });
    } else if (op.radiusRad >= 0.004) {
      const mx = (op.p0.x + op.p1.x) * 0.5;
      const my = (op.p0.y + op.p1.y) * 0.5;
      const mz = (op.p0.z + op.p1.z) * 0.5;
      const halfSeg =
        Math.hypot(op.p1.x - op.p0.x, op.p1.y - op.p0.y, op.p1.z - op.p0.z) * 0.5;
      const maxDist = op.radiusRad + halfSeg;
      relevantEdits.push({
        cx: mx,
        cy: my,
        cz: mz,
        maxDistSq: maxDist * maxDist,
      });
    }
  }

  const liveElev = new Float32Array(W * H);
  const srcW = field.width;
  const srcH = field.height;
  const rgba = field.rgbaData;
  const hasRelevantEdits = relevantEdits.length > 0;

  for (let y = 0; y < H; y++) {
    const lat = (0.5 - (y + 0.5) / H) * Math.PI;
    const sy = Math.min(srcH - 1, Math.floor(((y + 0.5) / H) * srcH));
    const sinL = Math.sin(lat);
    const cosL = Math.cos(lat);

    for (let x = 0; x < W; x++) {
      const sx = Math.min(srcW - 1, Math.floor(((x + 0.5) / W) * srcW));
      const baseElev = rgba[(sy * srcW + sx) * 4];

      if (!hasRelevantEdits) {
        liveElev[y * W + x] = baseElev - seaShiftNorm;
        continue;
      }

      const lon = ((x + 0.5) / W - 0.5) * Math.PI * 2;
      const px = cosL * Math.cos(lon);
      const py = sinL;
      const pz = cosL * Math.sin(lon);

      // Fast bounding check before invoking full surface evaluator
      let touched = false;
      for (let k = 0; k < relevantEdits.length; k++) {
        const re = relevantEdits[k];
        const dx = px - re.cx;
        const dy = py - re.cy;
        const dz = pz - re.cz;
        if (dx * dx + dy * dy + dz * dz <= re.maxDistSq) {
          touched = true;
          break;
        }
      }

      if (!touched) {
        liveElev[y * W + x] = baseElev - seaShiftNorm;
      } else {
        const probe = evaluateSurfaceAtPoint({ x: px, y: py, z: pz }, config, field, edits);
        liveElev[y * W + x] = probe.elevationKm / Math.max(1, field.maxReliefKm);
      }
    }
  }

  return solveOceanCurrents(liveElev, W, H);
}
