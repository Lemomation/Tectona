import type {
  CoralAtoll,
  EditOpKind,
  LassoGeneratePreset,
  PlanetConfig,
  TerrainEditOp,
  Vec3,
} from '../types/planet';
import {
  buildPolyTangentFrame,
  computePolygonMeta,
  MAX_GPU_POLY_VERTS,
  simplifySphericalPolygon,
  sphericalPolygonAreaKm2,
} from './mathSphere';
import { evaluateSurfaceAtPoint, type TectonicField } from './tectonics';

export interface LassoPresetDefinition {
  id: LassoGeneratePreset;
  label: string;
  shortDesc: string;
  category: 'coastal' | 'highland' | 'basin';
}

export const LASSO_GENERATE_PRESETS: LassoPresetDefinition[] = [
  {
    id: 'island',
    label: 'Island',
    shortDesc: 'Organic coast, ridge & sea stacks',
    category: 'coastal',
  },
  {
    id: 'archipelago',
    label: 'Archipelago',
    shortDesc: 'Curved volcanic & coastal island chain',
    category: 'coastal',
  },
  {
    id: 'atoll',
    label: 'Coral Atoll',
    shortDesc: 'True-scale reef ring or atoll chain',
    category: 'coastal',
  },
  {
    id: 'volcano',
    label: 'Volcano',
    shortDesc: 'Stratovolcano flanks & summit caldera',
    category: 'highland',
  },
  {
    id: 'mountain_range',
    label: 'Mountain Range',
    shortDesc: 'Folded alpine spine & glacial valleys',
    category: 'highland',
  },
  {
    id: 'fjord_coast',
    label: 'Fjord Coast',
    shortDesc: 'Rugged highlands cut by sea inlets',
    category: 'coastal',
  },
  {
    id: 'lake_basin',
    label: 'Lake / Sea',
    shortDesc: 'Natural indented basin & lake islets',
    category: 'basin',
  },
  {
    id: 'canyon_rift',
    label: 'Rift Canyon',
    shortDesc: 'Winding gorge & tributary valleys',
    category: 'basin',
  },
  {
    id: 'crater',
    label: 'Impact Crater',
    shortDesc: 'Terraced ejecta rim & central peak',
    category: 'basin',
  },
];

export interface LassoGenerateOptions {
  preset: LassoGeneratePreset;
  selectionPoints: Vec3[];
  config: PlanetConfig;
  tectonicField: TectonicField;
  existingEdits: TerrainEditOp[];
  strength: number; // 0.05 .. 1.0
  roughness: number; // 0.0 .. 1.0
  seed: number;
}

export interface LassoGenerateResult {
  ops: TerrainEditOp[];
  groupId: string;
  label: string;
}

interface Pt2 {
  x: number;
  y: number;
}

function createRng(seed: number): () => number {
  let s = (seed | 0) ^ 0x6d2b79f5;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function normalize3(v: Vec3): Vec3 {
  const len = Math.hypot(v.x, v.y, v.z);
  if (len < 1e-12) return { x: 0, y: 1, z: 0 };
  return { x: v.x / len, y: v.y / len, z: v.z / len };
}

/**
 * Signed distance to a closed 2D polygon:
 *   negative = strictly inside, positive = outside.
 */
function signedDistPoly2D(px: number, py: number, poly: Pt2[]): number {
  let minD2 = Infinity;
  let inside = false;
  const n = poly.length;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const ax = poly[j].x;
    const ay = poly[j].y;
    const bx = poly[i].x;
    const by = poly[i].y;

    const ex = bx - ax;
    const ey = by - ay;
    const wx = px - ax;
    const wy = py - ay;
    const eDot = ex * ex + ey * ey;
    const t = eDot > 1e-12 ? clamp((wx * ex + wy * ey) / eDot, 0, 1) : 0;
    const dx = wx - ex * t;
    const dy = wy - ey * t;
    const d2 = dx * dx + dy * dy;
    if (d2 < minD2) minD2 = d2;

    if ((ay > py) !== (by > py)) {
      const xInt = ax + ((py - ay) * (bx - ax)) / (by - ay);
      if (px < xInt) inside = !inside;
    }
  }
  const d = Math.sqrt(minD2);
  return inside ? -d : d;
}

/**
 * Computes area centroid, principal axis (PCA), and maximum inscribed circle center/radius
 * for a 2D polygon in normalized tangent coordinates [-1, 1].
 */
function analyzePolygon2D(poly: Pt2[]): {
  centroid: Pt2;
  inCenter: Pt2;
  inRadius: number;
  axisMajor: Pt2;
  axisMinor: Pt2;
  majorHalfSpan: number;
  minorHalfSpan: number;
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
} {
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;

  // Signed polygon area centroid
  let area2 = 0;
  let cx = 0;
  let cy = 0;
  const n = poly.length;
  for (let i = 0; i < n; i++) {
    const a = poly[i];
    const b = poly[(i + 1) % n];
    if (a.x < minX) minX = a.x;
    if (a.x > maxX) maxX = a.x;
    if (a.y < minY) minY = a.y;
    if (a.y > maxY) maxY = a.y;
    const cross = a.x * b.y - b.x * a.y;
    area2 += cross;
    cx += (a.x + b.x) * cross;
    cy += (a.y + b.y) * cross;
  }

  let centroid: Pt2;
  if (Math.abs(area2) > 1e-8) {
    centroid = { x: cx / (3 * area2), y: cy / (3 * area2) };
  } else {
    let sx = 0;
    let sy = 0;
    for (const p of poly) {
      sx += p.x;
      sy += p.y;
    }
    centroid = { x: sx / n, y: sy / n };
  }

  // Grid search for deep interior pole of inaccessibility (great for crescent/C-shaped lassos!)
  let bestPt = centroid;
  let bestDepth = -signedDistPoly2D(centroid.x, centroid.y, poly);
  const steps = 15;
  for (let gy = 0; gy <= steps; gy++) {
    const py = minY + ((maxY - minY) * (gy + 0.5)) / (steps + 1);
    for (let gx = 0; gx <= steps; gx++) {
      const px = minX + ((maxX - minX) * (gx + 0.5)) / (steps + 1);
      const depth = -signedDistPoly2D(px, py, poly);
      if (depth > bestDepth) {
        bestDepth = depth;
        bestPt = { x: px, y: py };
      }
    }
  }
  const inRadius = Math.max(0.08, bestDepth);

  // Covariance matrix (PCA) of interior + boundary points for authentic orientation
  let cxx = 0;
  let cxy = 0;
  let cyy = 0;
  let cnt = 0;
  for (const p of poly) {
    const dx = p.x - bestPt.x;
    const dy = p.y - bestPt.y;
    cxx += dx * dx;
    cxy += dx * dy;
    cyy += dy * dy;
    cnt++;
  }
  const theta = 0.5 * Math.atan2(2 * cxy, cxx - cyy);
  const axisMajor = { x: Math.cos(theta), y: Math.sin(theta) };
  const axisMinor = { x: -axisMajor.y, y: axisMajor.x };

  let minMaj = Infinity;
  let maxMaj = -Infinity;
  let minMin = Infinity;
  let maxMin = -Infinity;
  for (const p of poly) {
    const dx = p.x - bestPt.x;
    const dy = p.y - bestPt.y;
    const projMaj = dx * axisMajor.x + dy * axisMajor.y;
    const projMin = dx * axisMinor.x + dy * axisMinor.y;
    if (projMaj < minMaj) minMaj = projMaj;
    if (projMaj > maxMaj) maxMaj = projMaj;
    if (projMin < minMin) minMin = projMin;
    if (projMin > maxMin) maxMin = projMin;
  }

  return {
    centroid,
    inCenter: bestPt,
    inRadius,
    axisMajor,
    axisMinor,
    majorHalfSpan: Math.max(0.12, (maxMaj - minMaj) * 0.5),
    minorHalfSpan: Math.max(0.1, (maxMin - minMin) * 0.5),
    minX,
    maxX,
    minY,
    maxY,
  };
}

/**
 * Resamples a closed 2D polygon evenly to `count` vertices by arc length.
 */
function resampleClosedPoly2D(poly: Pt2[], count: number): Pt2[] {
  const n = poly.length;
  if (n < 3) return poly;
  const cumLen: number[] = [0];
  let total = 0;
  for (let i = 0; i < n; i++) {
    const a = poly[i];
    const b = poly[(i + 1) % n];
    total += Math.hypot(b.x - a.x, b.y - a.y);
    cumLen.push(total);
  }
  if (total < 1e-9) return poly.slice(0, count);

  const out: Pt2[] = [];
  let seg = 0;
  for (let k = 0; k < count; k++) {
    const target = (k / count) * total;
    while (seg < n - 1 && cumLen[seg + 1] < target) seg++;
    const segLen = Math.max(1e-9, cumLen[seg + 1] - cumLen[seg]);
    const t = clamp((target - cumLen[seg]) / segLen, 0, 1);
    const a = poly[seg];
    const b = poly[(seg + 1) % n];
    out.push({
      x: a.x + (b.x - a.x) * t,
      y: a.y + (b.y - a.y) * t,
    });
  }
  return out;
}

/**
 * Builds an organic perturbed version of a 2D polygon tucked cleanly inside the user's lasso,
 * creating realistic headlands, coves, bays, and asymmetric peninsulas.
 */
function buildOrganicSubPoly2D(
  basePoly: Pt2[],
  center: Pt2,
  targetVerts: number,
  shrinkBase: number,
  roughness: number,
  rng: () => number,
): Pt2[] {
  const resampled = resampleClosedPoly2D(basePoly, targetVerts);
  const p1 = rng() * Math.PI * 2;
  const p2 = rng() * Math.PI * 2;
  const p3 = rng() * Math.PI * 2;
  const p4 = rng() * Math.PI * 2;
  const amp = 0.09 + roughness * 0.16;

  const out: Pt2[] = [];
  for (let i = 0; i < resampled.length; i++) {
    const v = resampled[i];
    const vx = v.x - center.x;
    const vy = v.y - center.y;
    const ang = Math.atan2(vy, vx);
    const mod =
      Math.sin(ang * 2 + p1) * 0.38 +
      Math.cos(ang * 3 + p2) * 0.30 +
      Math.sin(ang * 5 + p3) * 0.20 +
      Math.cos(ang * 7 + p4) * 0.12;
    const scale = clamp(shrinkBase + mod * amp, 0.34, 0.94);
    const px = center.x + vx * scale;
    const py = center.y + vy * scale;
    // Keep strictly inside user's lasso boundary
    const sd = signedDistPoly2D(px, py, basePoly);
    if (sd > -0.02) {
      out.push({
        x: center.x + vx * Math.min(scale, 0.84),
        y: center.y + vy * Math.min(scale, 0.84),
      });
    } else {
      out.push({ x: px, y: py });
    }
  }
  return out;
}

/**
 * Generates an organic closed 2D ellipse/lobe polygon (for islands, lake islets, or inner ridges).
 */
function buildOrganicLobe2D(
  cx: number,
  cy: number,
  rx: number,
  ry: number,
  angleRad: number,
  verts: number,
  irregularity: number,
  rng: () => number,
  clipPoly?: Pt2[],
): Pt2[] {
  const cosA = Math.cos(angleRad);
  const sinA = Math.sin(angleRad);
  const p1 = rng() * Math.PI * 2;
  const p2 = rng() * Math.PI * 2;
  const p3 = rng() * Math.PI * 2;
  const pts: Pt2[] = [];

  for (let i = 0; i < verts; i++) {
    const theta = (i / verts) * Math.PI * 2;
    const warp =
      1.0 +
      irregularity *
        (0.24 * Math.sin(theta * 2 + p1) +
          0.18 * Math.cos(theta * 3 + p2) +
          0.11 * Math.sin(theta * 5 + p3));
    let lx = Math.cos(theta) * rx * warp;
    let ly = Math.sin(theta) * ry * warp;

    // Slight natural crescent bend for elongated islands
    const bend = (rx / Math.max(0.01, ry) - 1) * 0.08 * irregularity;
    ly += (lx * lx / Math.max(0.01, rx * rx) - 0.5) * ry * bend;

    let wx = cx + lx * cosA - ly * sinA;
    let wy = cy + lx * sinA + ly * cosA;

    if (clipPoly) {
      // Pull gently inward if vertex pokes outside the lasso boundary
      let tries = 0;
      while (signedDistPoly2D(wx, wy, clipPoly) > -0.015 && tries < 6) {
        wx = cx + (wx - cx) * 0.82;
        wy = cy + (wy - cy) * 0.82;
        tries++;
      }
    }
    pts.push({ x: wx, y: wy });
  }
  return pts;
}

/**
 * Generates a list of realistic geological TerrainEditOps strictly inside the user's drawn lasso polygon.
 *
 * IMPORTANT GPU/CPU PARITY RULE:
 * In `planetShader.ts`, all brush/ribbon ops (`uEditsTex`) execute BEFORE polygon ops (`uPolysTex`).
 * Therefore this generator ALWAYS returns brush/ribbon ops first and polygon ops second, so CPU
 * (`evaluateSurfaceAtPoint`) and GPU execute them in the exact same order!
 */
export function generateLassoFeature(options: LassoGenerateOptions): LassoGenerateResult {
  const {
    preset,
    selectionPoints,
    config,
    tectonicField,
    existingEdits,
    strength: userStrength,
    roughness: userRoughness,
    seed,
  } = options;

  const presetDef =
    LASSO_GENERATE_PRESETS.find((p) => p.id === preset) ?? LASSO_GENERATE_PRESETS[0];
  const groupId = `gen_${preset}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
  const now = Date.now();
  const rng = createRng(seed);

  const rawPoly = simplifySphericalPolygon(selectionPoints, MAX_GPU_POLY_VERTS);
  if (rawPoly.length < 3) {
    return { ops: [], groupId, label: presetDef.label };
  }

  const meta = computePolygonMeta(rawPoly);
  const center = meta.center;
  const boundRad = Math.max(1e-6, meta.boundRad);
  const frame = buildPolyTangentFrame(center);
  const totalAreaKm2 = sphericalPolygonAreaKm2(rawPoly, config.radiusKm);
  const boundKm = Math.max(0.05, boundRad * config.radiusKm);

  const seaShiftNorm = config.climate.seaLevelOffsetKm / Math.max(1, tectonicField.maxReliefKm);
  const strMul = clamp(0.45 + userStrength * 0.95, 0.45, 1.45);
  const rough = clamp(userRoughness, 0.15, 0.98);

  // Project lasso vertices into unit-normalized 2D tangent coordinates [-1, 1]
  const poly2D: Pt2[] = rawPoly.map((v) => {
    const dx = v.x - center.x;
    const dy = v.y - center.y;
    const dz = v.z - center.z;
    return {
      x: (dx * frame.east.x + dy * frame.east.y + dz * frame.east.z) / boundRad,
      y: (dx * frame.north.x + dy * frame.north.y + dz * frame.north.z) / boundRad,
    };
  });

  const geom = analyzePolygon2D(poly2D);

  // Helper: convert 2D tangent point back to exact unit-sphere Vec3
  const toSphere = (pt: Pt2): Vec3 => {
    const lx = pt.x * boundRad;
    const ly = pt.y * boundRad;
    return normalize3({
      x: center.x + frame.east.x * lx + frame.north.x * ly,
      y: center.y + frame.east.y * lx + frame.north.y * ly,
      z: center.z + frame.east.z * lx + frame.north.z * ly,
    });
  };

  // Sample existing surface at center & 4 interior quadrants to understand local ocean depth / land elevation
  const probeCenter = evaluateSurfaceAtPoint(
    toSphere(geom.inCenter),
    config,
    tectonicField,
    existingEdits,
  );
  let meanElevKm = probeCenter.elevationKm;
  let oceanSamples = probeCenter.elevationKm < 0 ? 1 : 0;
  let sampleCount = 1;
  for (let k = 0; k < 4; k++) {
    const ang = (k / 4) * Math.PI * 2 + 0.4;
    const p2 = {
      x: geom.inCenter.x + Math.cos(ang) * geom.inRadius * 0.55,
      y: geom.inCenter.y + Math.sin(ang) * geom.inRadius * 0.55,
    };
    if (signedDistPoly2D(p2.x, p2.y, poly2D) < 0) {
      const pr = evaluateSurfaceAtPoint(toSphere(p2), config, tectonicField, existingEdits);
      meanElevKm += pr.elevationKm;
      if (pr.elevationKm < 0) oceanSamples++;
      sampleCount++;
    }
  }
  meanElevKm /= sampleCount;
  const isMostlyOcean = oceanSamples / sampleCount >= 0.5;
  const maxReliefKm = Math.max(2, tectonicField.maxReliefKm);

  // Scale-aware relief factor so 10 km islands have realistic ~250-900m hills and 1000 km islands have ~2.5-5km peaks
  const sizeRelief = clamp(Math.pow(boundRad / 0.032, 0.42), 0.14, 1.05);

  const brushOps: TerrainEditOp[] = [];
  const polyOps: TerrainEditOp[] = [];
  let opSeq = 0;

  const pushBrush = (
    kind: Exclude<
      EditOpKind,
      'atoll' | 'poly_land' | 'poly_sea' | 'poly_mountain' | 'poly_flatten'
    >,
    pt0: Pt2,
    pt1: Pt2,
    radiusNorm: number,
    strength: number,
    opRoughness: number = rough,
  ) => {
    const rRad = Math.max(1e-6, radiusNorm * boundRad);
    const p0 = toSphere(pt0);
    const p1 = toSphere(pt1);
    brushOps.push({
      id: `${groupId}_b${opSeq++}`,
      kind,
      p0,
      p1,
      radiusRad: rRad,
      radiusKm: Math.max(0.01, rRad * config.radiusKm),
      strength,
      roughness: clamp(opRoughness, 0, 1),
      seed: ((seed * 31 + opSeq * 97 + Math.floor(rng() * 500)) % 997) + 1,
      label: presetDef.label,
      groupId,
      areaKm2: totalAreaKm2,
      createdAt: now,
    });
  };

  const pushPoly = (
    kind: 'poly_land' | 'poly_sea' | 'poly_mountain' | 'poly_flatten',
    pts2D: Pt2[],
    strength: number,
    opRoughness: number = rough,
    edgeSoftFrac: number = 0.085,
  ) => {
    if (pts2D.length < 3) return;
    const sphereVerts = simplifySphericalPolygon(pts2D.map(toSphere), 26);
    if (sphereVerts.length < 3) return;
    const pMeta = computePolygonMeta(sphereVerts);
    const edgeSoftnessRad = Math.max(
      1e-7,
      Math.min(pMeta.boundRad * 0.16, Math.max(pMeta.boundRad * edgeSoftFrac, 1e-6)),
    );
    polyOps.push({
      id: `${groupId}_p${opSeq++}`,
      kind,
      p0: { ...pMeta.center },
      p1: { ...pMeta.center },
      radiusRad: pMeta.boundRad,
      radiusKm: Math.max(0.02, pMeta.boundRad * config.radiusKm),
      strength,
      roughness: clamp(opRoughness, 0, 1),
      seed: ((seed * 53 + opSeq * 131 + Math.floor(rng() * 500)) % 991) + 1,
      label: presetDef.label,
      groupId,
      polygon: sphereVerts,
      polyCenter: pMeta.center,
      polyBoundRad: pMeta.boundRad,
      edgeSoftnessRad,
      areaKm2: totalAreaKm2,
      createdAt: now,
    });
  };

  // Calibrated island brush strength so an `island` stamp reliably rises cleanly above sea level
  // Remember shader: elev = max(elev, -0.06) + strength * (cone * detailMul - caldera * 0.4)
  const islandAboveSeaBase = Math.max(0.06, seaShiftNorm + 0.065);

  switch (preset) {
    // -------------------------------------------------------------------------
    // 1. RUGGED ISLAND: Fractal sculpted coast + off-center mountain spine + sea stacks
    // -------------------------------------------------------------------------
    case 'island': {
      const mainPoly = buildOrganicSubPoly2D(
        poly2D,
        geom.inCenter,
        22,
        0.84,
        Math.max(0.45, rough),
        rng,
      );

      // 3 to 6 offshore coastal islets / sea stacks tucked between main island and lasso edge
      const isletCount = 3 + Math.floor(rng() * 4);
      for (let i = 0; i < isletCount; i++) {
        const ang = (i / isletCount) * Math.PI * 2 + (rng() - 0.5) * 0.7;
        // Walk outward from inCenter until just outside mainPoly but still inside user's lasso
        let placed: Pt2 | null = null;
        for (let step = 0.58; step <= 0.92; step += 0.06) {
          const cand = {
            x: geom.inCenter.x + Math.cos(ang) * geom.majorHalfSpan * step,
            y: geom.inCenter.y + Math.sin(ang) * geom.minorHalfSpan * step,
          };
          const sdLasso = signedDistPoly2D(cand.x, cand.y, poly2D);
          const sdMain = signedDistPoly2D(cand.x, cand.y, mainPoly);
          if (sdLasso < -0.06 && sdMain > 0.03) {
            placed = cand;
            break;
          }
        }
        if (placed) {
          const r = clamp(0.055 + rng() * 0.065, 0.045, geom.inRadius * 0.28);
          const str = islandAboveSeaBase + (0.045 + rng() * 0.06) * sizeRelief * strMul;
          pushBrush('island', placed, placed, r, str, Math.min(0.95, rough + 0.15));
        }
      }

      // Main rugged island body
      pushPoly(
        'poly_land',
        mainPoly,
        clamp(0.48 * strMul, 0.28, 0.95),
        clamp(rough + 0.18, 0.35, 0.98),
        0.075,
      );

      // Asymmetric off-center highland spine inside the island (realistic tectonic tilt!)
      const spineAngle = Math.atan2(geom.axisMajor.y, geom.axisMajor.x) + (rng() - 0.5) * 0.35;
      const offsetSide = (rng() < 0.5 ? -1 : 1) * geom.inRadius * (0.14 + rng() * 0.12);
      const ridgeCenter: Pt2 = {
        x: geom.inCenter.x + geom.axisMinor.x * offsetSide,
        y: geom.inCenter.y + geom.axisMinor.y * offsetSide,
      };
      const ridgePoly = buildOrganicLobe2D(
        ridgeCenter.x,
        ridgeCenter.y,
        geom.inRadius * (0.62 + rng() * 0.22),
        geom.inRadius * (0.24 + rng() * 0.12),
        spineAngle,
        12,
        0.65,
        rng,
        mainPoly,
      );
      pushPoly(
        'poly_mountain',
        ridgePoly,
        clamp((0.28 + 0.26 * sizeRelief) * strMul, 0.16, 0.72),
        clamp(rough + 0.1, 0.3, 0.95),
        0.13,
      );

      // Carve 1 natural sheltered coastal harbor/bay into one edge of the island
      const bayAng = rng() * Math.PI * 2;
      let bayEdge: Pt2 | null = null;
      for (let t = 0.2; t <= 1.25; t += 0.06) {
        const pt = {
          x: geom.inCenter.x + Math.cos(bayAng) * geom.majorHalfSpan * t,
          y: geom.inCenter.y + Math.sin(bayAng) * geom.minorHalfSpan * t,
        };
        if (signedDistPoly2D(pt.x, pt.y, mainPoly) >= -0.02) {
          bayEdge = pt;
          break;
        }
      }
      if (bayEdge) {
        const bayPoly = buildOrganicLobe2D(
          bayEdge.x,
          bayEdge.y,
          geom.inRadius * (0.22 + rng() * 0.1),
          geom.inRadius * (0.15 + rng() * 0.08),
          bayAng + (rng() - 0.5) * 0.5,
          10,
          0.55,
          rng,
        );
        pushPoly('poly_sea', bayPoly, clamp(0.24 * strMul, 0.15, 0.45), rough, 0.09);
      }
      break;
    }

    // -------------------------------------------------------------------------
    // 2. ARCHIPELAGO: Curved tectonic island arc + primary islands + islets & shoals
    // -------------------------------------------------------------------------
    case 'archipelago': {
      // Trace a curved island arc spine across the lasso's major axis
      const bendDir = rng() < 0.5 ? 1 : -1;
      const bendAmp = geom.minorHalfSpan * (0.22 + rng() * 0.25) * bendDir;
      const arcPoint = (u: number): Pt2 => {
        // u in [-1, 1]
        const along = u * geom.majorHalfSpan * 0.78;
        const across = (1 - u * u) * bendAmp - bendAmp * 0.35;
        return {
          x: geom.inCenter.x + geom.axisMajor.x * along + geom.axisMinor.x * across,
          y: geom.inCenter.y + geom.axisMajor.y * along + geom.axisMinor.y * across,
        };
      };

      const placedCenters: { pt: Pt2; r: number }[] = [];

      // Choose 1 or 2 flagship polygon islands along the main arc (with crisp fractal coastlines!)
      const majorCount = boundKm > 60 ? 2 : 1;
      const majorUs =
        majorCount === 2 ? [-0.36 + (rng() - 0.5) * 0.14, 0.32 + (rng() - 0.5) * 0.16] : [(rng() - 0.5) * 0.2];
      const majorPolys: { pts: Pt2[]; center: Pt2; r: number; angle: number }[] = [];

      for (let m = 0; m < majorUs.length; m++) {
        let basePt = arcPoint(majorUs[m]);
        // Pull inside if lasso is concave
        if (signedDistPoly2D(basePt.x, basePt.y, poly2D) > -0.1) {
          basePt = {
            x: (basePt.x + geom.inCenter.x) * 0.5,
            y: (basePt.y + geom.inCenter.y) * 0.5,
          };
        }
        const avail = Math.max(0.14, -signedDistPoly2D(basePt.x, basePt.y, poly2D));
        const rx = clamp(avail * (m === 0 ? 0.68 : 0.52), 0.14, 0.36);
        const ry = rx * (0.48 + rng() * 0.28);
        const tangentAng = Math.atan2(geom.axisMajor.y, geom.axisMajor.x) + (rng() - 0.5) * 0.45;
        const pts = buildOrganicLobe2D(basePt.x, basePt.y, rx, ry, tangentAng, 14, 0.85, rng, poly2D);
        majorPolys.push({ pts, center: basePt, r: rx, angle: tangentAng });
        placedCenters.push({ pt: basePt, r: rx * 0.95 });
      }

      // Place 6–11 medium & small volcanic/coastal satellite islands strictly inside the lasso
      const targetSatellites = 7 + Math.floor(rng() * 5);
      for (let attempt = 0; attempt < 95 && placedCenters.length < targetSatellites + majorCount; attempt++) {
        // Bias 65% along the curved tectonic arc, 35% scattered across the lasso
        let cand: Pt2;
        if (rng() < 0.65) {
          const u = (rng() * 2 - 1) * 0.94;
          const base = arcPoint(u);
          const jitter = geom.minorHalfSpan * (0.28 + rng() * 0.35);
          const jAng = rng() * Math.PI * 2;
          cand = {
            x: base.x + Math.cos(jAng) * jitter,
            y: base.y + Math.sin(jAng) * jitter,
          };
        } else {
          cand = {
            x: geom.minX + rng() * (geom.maxX - geom.minX),
            y: geom.minY + rng() * (geom.maxY - geom.minY),
          };
        }

        const depthInside = -signedDistPoly2D(cand.x, cand.y, poly2D);
        if (depthInside < 0.065) continue;

        // Taper island size progressively (power-law Zipf distribution like real archipelagos!)
        const rank = placedCenters.length - majorCount;
        const sizeFrac = Math.pow(0.84, rank);
        const rad = clamp(
          (0.08 + rng() * 0.085) * sizeFrac,
          0.042,
          Math.min(0.20, depthInside * 0.85),
        );

        // Enforce realistic navigable straits/channels between islands
        let overlaps = false;
        for (const ex of placedCenters) {
          const d = Math.hypot(cand.x - ex.pt.x, cand.y - ex.pt.y);
          if (d < (rad + ex.r) * 0.88) {
            overlaps = true;
            break;
          }
        }
        if (overlaps) continue;

        placedCenters.push({ pt: cand, r: rad });

        // Make elongated ribbon islands for medium ones, circular cones for small islets
        const islandHeight =
          islandAboveSeaBase +
          (0.055 + 0.13 * sizeFrac * (0.65 + rng() * 0.55)) * sizeRelief * strMul;

        if (rad > 0.085 && rng() < 0.65) {
          const elong = rad * (0.45 + rng() * 0.45);
          const ang = Math.atan2(geom.axisMajor.y, geom.axisMajor.x) + (rng() - 0.5) * 0.9;
          const pA = { x: cand.x - Math.cos(ang) * elong, y: cand.y - Math.sin(ang) * elong };
          const pB = { x: cand.x + Math.cos(ang) * elong, y: cand.y + Math.sin(ang) * elong };
          if (
            signedDistPoly2D(pA.x, pA.y, poly2D) < -0.03 &&
            signedDistPoly2D(pB.x, pB.y, poly2D) < -0.03
          ) {
            pushBrush('island', pA, pB, rad * 0.85, islandHeight, Math.min(0.95, rough + 0.2));
            // Small ridge crest on medium satellite islands
            pushBrush(
              'mountain',
              pA,
              pB,
              rad * 0.52,
              (0.04 + 0.07 * sizeRelief) * strMul,
              rough,
            );
          } else {
            pushBrush('island', cand, cand, rad, islandHeight, Math.min(0.95, rough + 0.2));
          }
        } else {
          pushBrush('island', cand, cand, rad, islandHeight, Math.min(0.95, rough + 0.22));
        }
      }

      // Emit the flagship polygon islands AFTER brush ops (GPU/CPU parity!)
      for (let m = 0; m < majorPolys.length; m++) {
        const mp = majorPolys[m];
        pushPoly(
          'poly_land',
          mp.pts,
          clamp((m === 0 ? 0.46 : 0.36) * strMul, 0.24, 0.85),
          clamp(rough + 0.2, 0.4, 0.98),
          0.085,
        );
        if (m === 0) {
          const spine = buildOrganicLobe2D(
            mp.center.x,
            mp.center.y,
            mp.r * 0.65,
            mp.r * 0.24,
            mp.angle,
            10,
            0.6,
            rng,
            mp.pts,
          );
          pushPoly(
            'poly_mountain',
            spine,
            clamp((0.24 + 0.2 * sizeRelief) * strMul, 0.14, 0.62),
            rough,
            0.14,
          );
        }
      }
      break;
    }

    // -------------------------------------------------------------------------
    // 3. CORAL ATOLL: True-scale (5–42 km) analytical Darwinian Coral Atoll(s)!
    //    - Small/local lasso -> 1 crisp photorealistic reef atoll or barrier reef
    //    - Large regional lasso -> Maldives / Tuamotu-style chain of realistic tiny atolls
    // -------------------------------------------------------------------------
    case 'atoll': {
      const inRadiusKm = geom.inRadius * boundKm;
      const planetR = Math.max(2000, config.radiusKm);
      const isChainScale = inRadiusKm > 28;
      const featureLabel = isChainScale ? 'Coral Atoll Chain' : 'Coral Atoll';

      const pushAtoll = (pos2D: Pt2, outerRadiusKm: number, hasPeak: boolean) => {
        const clampedKm = clamp(outerRadiusKm, 2.5, 21.0); // Real Earth atoll diameters: 5 km to 42 km!
        const outerRadiusRad = clampedKm / planetR;
        const spherePos = toSphere(pos2D);
        const atollObj: CoralAtoll = {
          id: `${groupId}_at${opSeq}`,
          position: spherePos,
          outerRadiusRad,
          rimWidthRad: outerRadiusRad * (0.145 + rng() * 0.07),
          lagoonDepthNorm: 0.0065 + rng() * 0.0085,
          rimHeightNorm: (0.0048 + rng() * 0.0046) * clamp(0.75 + userStrength * 0.55, 0.75, 1.35),
          hasCentralPeak: hasPeak,
          peakHeightNorm: hasPeak
            ? (0.032 + rng() * 0.048) * clamp(0.7 + userStrength * 0.7, 0.7, 1.4)
            : 0,
          passAngle: rng() * Math.PI * 2,
          seed: ((seed * 37 + opSeq * 71) % 997) + rng() * 50,
        };
        brushOps.push({
          id: `${groupId}_a${opSeq++}`,
          kind: 'atoll',
          p0: spherePos,
          p1: spherePos,
          radiusRad: outerRadiusRad * 1.65,
          radiusKm: clampedKm,
          strength: userStrength,
          roughness: rough,
          seed: Math.floor(atollObj.seed),
          label: featureLabel,
          groupId,
          atoll: atollObj,
          areaKm2: totalAreaKm2,
          createdAt: now,
        });
      };

      if (!isChainScale) {
        // Local/Close-up lasso: 1 realistic Darwinian coral atoll sized cleanly inside the selection
        const outerKm = clamp(inRadiusKm * (0.68 + rng() * 0.16), 2.8, 20.5);
        const hasPeak = rng() < 0.42; // 42% Bora-Bora barrier reef stage, 58% classic open lagoon atoll
        pushAtoll(geom.inCenter, outerKm, hasPeak);
      } else {
        // Regional/Large ocean lasso: Realistic Maldives / Tuamotu / Marshall Islands Atoll Chain!
        // Each individual atoll stays strictly true-to-life (8–42 km diameter), spaced along a submerged ridge.
        const bendDir = rng() < 0.5 ? 1 : -1;
        const bendAmp = geom.minorHalfSpan * (0.24 + rng() * 0.22) * bendDir;
        const arcPt = (u: number): Pt2 => {
          const along = u * geom.majorHalfSpan * 0.84;
          const across = (1 - u * u) * bendAmp - bendAmp * 0.35;
          return {
            x: geom.inCenter.x + geom.axisMajor.x * along + geom.axisMinor.x * across,
            y: geom.inCenter.y + geom.axisMajor.y * along + geom.axisMinor.y * across,
          };
        };

        const targetCount = clamp(
          Math.round(5 + Math.sqrt(inRadiusKm / 26) * 2.2),
          6,
          16,
        );
        const placed: { pt: Pt2; rNorm: number }[] = [];
        let barrierPeaksPlaced = 0;

        for (let attempt = 0; attempt < 180 && placed.length < targetCount; attempt++) {
          let cand: Pt2;
          if (rng() < 0.72) {
            // Follow curved submerged seamount ridge inside the lasso
            const u = (rng() * 2 - 1) * 0.94;
            const base = arcPt(u);
            const spread = geom.minorHalfSpan * (0.18 + rng() * 0.34);
            const ang = rng() * Math.PI * 2;
            cand = {
              x: base.x + Math.cos(ang) * spread,
              y: base.y + Math.sin(ang) * spread,
            };
          } else {
            // Scatter secondary atolls inside wider basins (Tuamotu-style scatter)
            cand = {
              x: geom.minX + rng() * (geom.maxX - geom.minX),
              y: geom.minY + rng() * (geom.maxY - geom.minY),
            };
          }

          const outerKm = clamp(5.5 + rng() * 14.5, 5.5, 20.5); // 11 km to 41 km diameter!
          const outerNorm = outerKm / boundKm;
          const marginNorm = Math.max(0.035, outerNorm * 1.45);
          if (signedDistPoly2D(cand.x, cand.y, poly2D) > -marginNorm) continue;

          // Ensure open deep-blue ocean channels between neighboring atolls (never overlap!)
          let tooClose = false;
          for (const ex of placed) {
            const minGap = Math.max(0.11, (outerNorm + ex.rNorm) * 2.35);
            if (Math.hypot(cand.x - ex.pt.x, cand.y - ex.pt.y) < minGap) {
              tooClose = true;
              break;
            }
          }
          if (tooClose) continue;

          placed.push({ pt: cand, rNorm: outerNorm });
          const makeBarrier = barrierPeaksPlaced < 2 && rng() < 0.22;
          if (makeBarrier) barrierPeaksPlaced++;
          pushAtoll(cand, outerKm, makeBarrier);
        }

        // Guarantee at least 1 atoll if the lasso was unusually narrow/concave
        if (placed.length === 0) {
          pushAtoll(geom.inCenter, clamp(inRadiusKm * 0.6, 5.5, 18.0), rng() < 0.35);
        }
      }
      break;
    }

    // -------------------------------------------------------------------------
    // 4. VOLCANIC CALDERA: Stratified flanks + radial ribs + breached caldera + cone
    // -------------------------------------------------------------------------
    case 'volcano': {
      const vc = {
        x: geom.inCenter.x + (rng() - 0.5) * geom.inRadius * 0.1,
        y: geom.inCenter.y + (rng() - 0.5) * geom.inRadius * 0.1,
      };
      const baseR = geom.inRadius * 0.92;

      // 1) Broad volcanic shield/edifice
      if (isMostlyOcean) {
        pushBrush(
          'island',
          vc,
          vc,
          baseR,
          islandAboveSeaBase + (0.20 + 0.24 * sizeRelief) * strMul,
          clamp(rough + 0.15, 0.45, 0.95),
        );
      } else {
        pushBrush(
          'raise',
          vc,
          vc,
          baseR,
          (0.18 + 0.24 * sizeRelief) * strMul,
          clamp(rough + 0.15, 0.4, 0.92),
        );
      }

      // 2) 5–7 radial eroded volcanic flank ridges
      const ribCount = 5 + Math.floor(rng() * 3);
      const baseAngle = rng() * Math.PI * 2;
      for (let r = 0; r < ribCount; r++) {
        const ang = baseAngle + (r / ribCount) * Math.PI * 2 + (rng() - 0.5) * 0.32;
        const len = baseR * (0.58 + rng() * 0.28);
        const start = { x: vc.x + Math.cos(ang) * baseR * 0.14, y: vc.y + Math.sin(ang) * baseR * 0.14 };
        const end = { x: vc.x + Math.cos(ang) * len, y: vc.y + Math.sin(ang) * len };
        if (signedDistPoly2D(end.x, end.y, poly2D) < 0) {
          pushBrush(
            'mountain',
            start,
            end,
            baseR * (0.17 + rng() * 0.06),
            (0.08 + 0.12 * sizeRelief) * strMul,
            0.78,
          );
        }
      }

      // 3) Summit caldera depression + rim
      const calderaR = baseR * (0.34 + rng() * 0.08);
      pushBrush('crater', vc, vc, calderaR, (0.14 + 0.18 * sizeRelief) * strMul, 0.62);

      // 4) Optional breached caldera outlet (Santorini / Crater-bay style!)
      const breachAng = baseAngle + rng() * Math.PI * 2;
      const breachOut = {
        x: vc.x + Math.cos(breachAng) * baseR * 0.95,
        y: vc.y + Math.sin(breachAng) * baseR * 0.95,
      };
      if (rng() < 0.65) {
        pushBrush('river', vc, breachOut, calderaR * 0.42, (0.09 + 0.10 * sizeRelief) * strMul, 0.55);
      }

      // 5) Small parasitic cone / resurgent dome inside or on flank
      const coneAng = breachAng + Math.PI * (0.6 + rng() * 0.8);
      const conePt = {
        x: vc.x + Math.cos(coneAng) * baseR * (rng() < 0.5 ? 0.08 : 0.48),
        y: vc.y + Math.sin(coneAng) * baseR * (rng() < 0.5 ? 0.08 : 0.48),
      };
      if (signedDistPoly2D(conePt.x, conePt.y, poly2D) < -0.05) {
        pushBrush('mountain', conePt, conePt, baseR * 0.18, (0.08 + 0.09 * sizeRelief) * strMul, 0.72);
      }
      break;
    }

    // -------------------------------------------------------------------------
    // 5. MOUNTAIN RANGE: Sinuous alpine cordillera + branching spurs + valleys
    // -------------------------------------------------------------------------
    case 'mountain_range': {
      // Build a sinuous main ridge chain along the lasso's principal axis
      const spineNodes: Pt2[] = [];
      const segs = 6;
      const bendDir = rng() < 0.5 ? 1 : -1;
      const phase = rng() * Math.PI * 2;
      for (let i = 0; i <= segs; i++) {
        const u = (i / segs) * 2 - 1; // -1 .. 1
        const along = u * geom.majorHalfSpan * 0.84;
        const sway =
          Math.sin(u * Math.PI * 0.95 + phase * 0.25) * geom.minorHalfSpan * 0.22 * bendDir;
        let pt: Pt2 = {
          x: geom.inCenter.x + geom.axisMajor.x * along + geom.axisMinor.x * sway,
          y: geom.inCenter.y + geom.axisMajor.y * along + geom.axisMinor.y * sway,
        };
        // Keep strictly inside polygon
        let pulls = 0;
        while (signedDistPoly2D(pt.x, pt.y, poly2D) > -0.08 && pulls < 8) {
          pt = {
            x: geom.inCenter.x + (pt.x - geom.inCenter.x) * 0.82,
            y: geom.inCenter.y + (pt.y - geom.inCenter.y) * 0.82,
          };
          pulls++;
        }
        spineNodes.push(pt);
      }

      // If drawn over ocean, lift a tectonic highland base first so mountains rise out of the sea
      if (isMostlyOcean) {
        for (let i = 0; i < spineNodes.length - 1; i++) {
          const taper = 1 - Math.abs(((i + 0.5) / segs) * 2 - 1) * 0.45;
          pushBrush(
            'island',
            spineNodes[i],
            spineNodes[i + 1],
            geom.inRadius * (0.48 + 0.22 * taper),
            islandAboveSeaBase + 0.08 * sizeRelief * strMul,
            rough,
          );
        }
      }

      // Main alpine cordillera segments
      for (let i = 0; i < spineNodes.length - 1; i++) {
        const midU = ((i + 0.5) / segs) * 2 - 1;
        const arch = Math.cos(midU * Math.PI * 0.45); // tallest in center, tapers at ends
        const w = clamp(geom.minorHalfSpan * (0.34 + 0.22 * arch), 0.08, geom.inRadius * 0.65);
        const h = (0.14 + 0.24 * sizeRelief) * (0.65 + 0.55 * arch) * strMul;
        pushBrush('mountain', spineNodes[i], spineNodes[i + 1], w, h, clamp(rough + 0.15, 0.45, 0.98));
      }

      // 5–7 branching transverse alpine spurs + glacial valley cuts between them
      for (let i = 1; i < spineNodes.length - 1; i++) {
        for (const side of [-1, 1]) {
          if (rng() > 0.72) continue;
          const node = spineNodes[i];
          const spurAng =
            Math.atan2(geom.axisMinor.y * side, geom.axisMinor.x * side) + (rng() - 0.5) * 0.65;
          const spurLen = geom.minorHalfSpan * (0.45 + rng() * 0.35);
          let tip: Pt2 = {
            x: node.x + Math.cos(spurAng) * spurLen,
            y: node.y + Math.sin(spurAng) * spurLen,
          };
          while (signedDistPoly2D(tip.x, tip.y, poly2D) > -0.05) {
            tip = { x: node.x + (tip.x - node.x) * 0.78, y: node.y + (tip.y - node.y) * 0.78 };
            if (Math.hypot(tip.x - node.x, tip.y - node.y) < 0.05) break;
          }
          const len = Math.hypot(tip.x - node.x, tip.y - node.y);
          if (len > 0.07) {
            pushBrush(
              'mountain',
              node,
              tip,
              clamp(len * 0.42, 0.06, 0.22),
              (0.08 + 0.12 * sizeRelief) * strMul,
              0.82,
            );
          }

          // Carve an offset glacial valley parallel to the spur
          const valAng = spurAng + (rng() < 0.5 ? 0.38 : -0.38);
          const valStart = {
            x: node.x + Math.cos(valAng) * 0.08,
            y: node.y + Math.sin(valAng) * 0.08,
          };
          const valEnd = {
            x: node.x + Math.cos(valAng) * spurLen * 0.95,
            y: node.y + Math.sin(valAng) * spurLen * 0.95,
          };
          if (signedDistPoly2D(valEnd.x, valEnd.y, poly2D) < 0.02) {
            pushBrush('river', valStart, valEnd, clamp(geom.inRadius * 0.13, 0.035, 0.12), 0.065 * sizeRelief * strMul, 0.5);
          }
        }
      }
      break;
    }

    // -------------------------------------------------------------------------
    // 6. FJORD COAST: Highland landmass deeply incised by branching glacial sea inlets
    // -------------------------------------------------------------------------
    case 'fjord_coast': {
      // Find which direction around the lasso has the lowest / ocean-facing elevation
      let lowestElev = Infinity;
      let oceanDirAng = rng() * Math.PI * 2;
      for (let k = 0; k < 8; k++) {
        const ang = (k / 8) * Math.PI * 2;
        const probePt = {
          x: geom.inCenter.x + Math.cos(ang) * 1.18,
          y: geom.inCenter.y + Math.sin(ang) * 1.18,
        };
        const pr = evaluateSurfaceAtPoint(toSphere(probePt), config, tectonicField, existingEdits);
        if (pr.elevationKm < lowestElev) {
          lowestElev = pr.elevationKm;
          oceanDirAng = ang;
        }
      }

      // 1) Rugged coastal highland landmass
      const landPoly = buildOrganicSubPoly2D(poly2D, geom.inCenter, 22, 0.88, 0.85, rng);
      pushPoly('poly_land', landPoly, clamp(0.55 * strMul, 0.32, 0.95), 0.9, 0.06);

      // 2) Coastal mountain plateau behind the fjords
      const inlandCenter = {
        x: geom.inCenter.x - Math.cos(oceanDirAng) * geom.inRadius * 0.18,
        y: geom.inCenter.y - Math.sin(oceanDirAng) * geom.inRadius * 0.18,
      };
      const plateauPoly = buildOrganicLobe2D(
        inlandCenter.x,
        inlandCenter.y,
        geom.inRadius * 0.72,
        geom.inRadius * 0.44,
        oceanDirAng + Math.PI * 0.5,
        12,
        0.55,
        rng,
        landPoly,
      );
      pushPoly(
        'poly_mountain',
        plateauPoly,
        clamp((0.28 + 0.24 * sizeRelief) * strMul, 0.16, 0.68),
        0.82,
        0.11,
      );

      // 3) Carve 3–4 deep narrow glacial fjord inlets from the ocean-facing rim inward!
      const fjordCount = 3 + (rng() < 0.55 ? 1 : 0);
      for (let f = 0; f < fjordCount; f++) {
        const spread = ((f + 0.5) / fjordCount - 0.5) * 2.05; // angular spread across ocean-facing side
        const entryAng = oceanDirAng + spread + (rng() - 0.5) * 0.22;

        // Locate boundary exit point along entryAng
        let mouth: Pt2 = {
          x: geom.inCenter.x + Math.cos(entryAng) * geom.majorHalfSpan,
          y: geom.inCenter.y + Math.sin(entryAng) * geom.minorHalfSpan,
        };
        for (let t = 0.25; t <= 1.35; t += 0.05) {
          const cand = {
            x: geom.inCenter.x + Math.cos(entryAng) * geom.majorHalfSpan * t,
            y: geom.inCenter.y + Math.sin(entryAng) * geom.minorHalfSpan * t,
          };
          if (signedDistPoly2D(cand.x, cand.y, landPoly) >= 0.01) {
            mouth = cand;
            break;
          }
        }

        // Trace a slightly crooked glacial fjord finger inward 55%–78% of the way
        const inwardAng = Math.atan2(geom.inCenter.y - mouth.y, geom.inCenter.x - mouth.x) + (rng() - 0.5) * 0.35;
        const fjordLen = geom.inRadius * (0.85 + rng() * 0.55);
        const perpX = -Math.sin(inwardAng);
        const perpY = Math.cos(inwardAng);
        const mouthHalfW = geom.inRadius * (0.095 + rng() * 0.04);
        const headHalfW = mouthHalfW * 0.36;
        const kink = (rng() - 0.5) * geom.inRadius * 0.18;

        const p0 = { x: mouth.x - Math.cos(inwardAng) * 0.08, y: mouth.y - Math.sin(inwardAng) * 0.08 };
        const pMid = {
          x: mouth.x + Math.cos(inwardAng) * fjordLen * 0.52 + perpX * kink,
          y: mouth.y + Math.sin(inwardAng) * fjordLen * 0.52 + perpY * kink,
        };
        const pHead = {
          x: mouth.x + Math.cos(inwardAng) * fjordLen + perpX * kink * 0.4,
          y: mouth.y + Math.sin(inwardAng) * fjordLen + perpY * kink * 0.4,
        };

        const fjordPoly: Pt2[] = [
          { x: p0.x - perpX * mouthHalfW, y: p0.y - perpY * mouthHalfW },
          { x: pMid.x - perpX * (mouthHalfW * 0.65), y: pMid.y - perpY * (mouthHalfW * 0.65) },
          { x: pHead.x - perpX * headHalfW, y: pHead.y - perpY * headHalfW },
          { x: pHead.x + Math.cos(inwardAng) * headHalfW, y: pHead.y + Math.sin(inwardAng) * headHalfW },
          { x: pHead.x + perpX * headHalfW, y: pHead.y + perpY * headHalfW },
          { x: pMid.x + perpX * (mouthHalfW * 0.65), y: pMid.y + perpY * (mouthHalfW * 0.65) },
          { x: p0.x + perpX * mouthHalfW, y: p0.y + perpY * mouthHalfW },
        ];
        pushPoly('poly_sea', fjordPoly, clamp(0.42 * strMul, 0.25, 0.72), 0.75, 0.055);
      }
      break;
    }

    // -------------------------------------------------------------------------
    // 7. LAKE / INLAND SEA: Indented natural basin + watershed rim + lake islets
    // -------------------------------------------------------------------------
    case 'lake_basin': {
      const basinPoly = buildOrganicSubPoly2D(
        poly2D,
        geom.inCenter,
        22,
        0.84,
        Math.max(0.5, rough),
        rng,
      );

      // 1) Subtle raised shoreline / surrounding watershed hills (runs BEFORE poly_sea)
      if (!isMostlyOcean) {
        const rimNodes = resampleClosedPoly2D(poly2D, 8);
        for (let i = 0; i < rimNodes.length; i++) {
          if (rng() < 0.3) continue;
          const a = rimNodes[i];
          const b = rimNodes[(i + 1) % rimNodes.length];
          pushBrush(
            'raise',
            a,
            b,
            geom.inRadius * 0.24,
            (0.03 + 0.05 * sizeRelief) * strMul,
            0.65,
          );
        }
      }

      // 2) Carve the natural organic lake / inland sea basin
      pushPoly(
        'poly_sea',
        basinPoly,
        clamp((0.36 + 0.34 * sizeRelief) * strMul, 0.22, 0.85),
        clamp(rough + 0.16, 0.35, 0.95),
        0.07,
      );

      // 3) Place 1–2 small natural islands inside the lake (emitted AFTER poly_sea!)
      const lakeIslands = rng() < 0.75 ? (boundKm > 45 ? 2 : 1) : 0;
      for (let li = 0; li < lakeIslands; li++) {
        const ang = rng() * Math.PI * 2;
        const dist = geom.inRadius * (0.12 + rng() * 0.26);
        const ic = {
          x: geom.inCenter.x + Math.cos(ang) * dist,
          y: geom.inCenter.y + Math.sin(ang) * dist,
        };
        if (signedDistPoly2D(ic.x, ic.y, basinPoly) < -geom.inRadius * 0.2) {
          const rx = geom.inRadius * (0.14 + rng() * 0.08);
          const ry = rx * (0.55 + rng() * 0.35);
          const islePoly = buildOrganicLobe2D(ic.x, ic.y, rx, ry, rng() * Math.PI, 10, 0.65, rng, basinPoly);
          pushPoly('poly_land', islePoly, clamp(0.28 * strMul, 0.18, 0.55), rough, 0.09);
        }
      }
      break;
    }

    // -------------------------------------------------------------------------
    // 8. RIFT CANYON: Uplifted rift shoulders + sinuous gorge + dendritic tributaries
    // -------------------------------------------------------------------------
    case 'canyon_rift': {
      // Build sinuous main gorge polyline along the lasso's principal axis
      const nodes: Pt2[] = [];
      const segs = 7;
      const swayPhase = rng() * Math.PI * 2;
      const swayFreq = 1.4 + rng() * 1.1;
      for (let i = 0; i <= segs; i++) {
        const u = (i / segs) * 2 - 1;
        const along = u * geom.majorHalfSpan * 0.88;
        const sway = Math.sin(u * Math.PI * swayFreq + swayPhase) * geom.minorHalfSpan * 0.24;
        let pt: Pt2 = {
          x: geom.inCenter.x + geom.axisMajor.x * along + geom.axisMinor.x * sway,
          y: geom.inCenter.y + geom.axisMajor.y * along + geom.axisMinor.y * sway,
        };
        let pulls = 0;
        while (signedDistPoly2D(pt.x, pt.y, poly2D) > -0.05 && pulls < 8) {
          pt = {
            x: geom.inCenter.x + (pt.x - geom.inCenter.x) * 0.84,
            y: geom.inCenter.y + (pt.y - geom.inCenter.y) * 0.84,
          };
          pulls++;
        }
        nodes.push(pt);
      }

      // 1) Gently uplift flanking rift shoulders / plateau walls first
      const shoulderOff = clamp(geom.minorHalfSpan * 0.34, 0.09, 0.26);
      for (let i = 0; i < nodes.length - 1; i++) {
        const a = nodes[i];
        const b = nodes[i + 1];
        for (const side of [-1, 1]) {
          const sa = { x: a.x + geom.axisMinor.x * shoulderOff * side, y: a.y + geom.axisMinor.y * shoulderOff * side };
          const sb = { x: b.x + geom.axisMinor.x * shoulderOff * side, y: b.y + geom.axisMinor.y * shoulderOff * side };
          if (signedDistPoly2D(sa.x, sa.y, poly2D) < 0.04 && signedDistPoly2D(sb.x, sb.y, poly2D) < 0.04) {
            pushBrush('raise', sa, sb, shoulderOff * 0.85, (0.045 + 0.075 * sizeRelief) * strMul, 0.72);
          }
        }
      }

      // 2) Carve main tectonic gorge / canyon
      const gorgeW = clamp(geom.minorHalfSpan * 0.24, 0.055, 0.22);
      const gorgeDepth = (0.14 + 0.22 * sizeRelief) * strMul;
      for (let i = 0; i < nodes.length - 1; i++) {
        const midU = Math.abs(((i + 0.5) / segs) * 2 - 1);
        const w = gorgeW * (1.12 - midU * 0.38);
        pushBrush('river', nodes[i], nodes[i + 1], w, gorgeDepth * (1.05 - midU * 0.25), 0.72);
      }

      // 3) Carve 4–6 dendritic side-canyons joining the main gorge at acute angles
      for (let i = 1; i < nodes.length - 1; i++) {
        const side = i % 2 === 0 ? 1 : -1;
        const junc = nodes[i];
        const dirAngle =
          Math.atan2(geom.axisMinor.y * side, geom.axisMinor.x * side) +
          (rng() - 0.5) * 0.55 -
          0.32 * side;
        const tribLen = geom.minorHalfSpan * (0.48 + rng() * 0.34);
        let tip = {
          x: junc.x + Math.cos(dirAngle) * tribLen,
          y: junc.y + Math.sin(dirAngle) * tribLen,
        };
        while (signedDistPoly2D(tip.x, tip.y, poly2D) > -0.04) {
          tip = { x: junc.x + (tip.x - junc.x) * 0.8, y: junc.y + (tip.y - junc.y) * 0.8 };
          if (Math.hypot(tip.x - junc.x, tip.y - junc.y) < 0.05) break;
        }
        if (Math.hypot(tip.x - junc.x, tip.y - junc.y) > 0.08) {
          const mid = {
            x: (junc.x + tip.x) * 0.5 + (rng() - 0.5) * 0.06,
            y: (junc.y + tip.y) * 0.5 + (rng() - 0.5) * 0.06,
          };
          pushBrush('river', junc, mid, gorgeW * 0.58, gorgeDepth * 0.65, 0.68);
          pushBrush('river', mid, tip, gorgeW * 0.42, gorgeDepth * 0.45, 0.65);
        }
      }
      break;
    }

    // -------------------------------------------------------------------------
    // 9. IMPACT CRATER: Primary impact bowl + irregular ejecta rim + central rebound peak
    // -------------------------------------------------------------------------
    case 'crater': {
      const cR = geom.inRadius * 0.94;
      const depth = (0.18 + 0.28 * sizeRelief) * strMul;

      // 1) Primary multi-ring impact depression & ejecta rim
      pushBrush('crater', geom.inCenter, geom.inCenter, cR, depth, clamp(rough + 0.1, 0.35, 0.95));

      // 2) Fractured irregular terraced rim segments (weathered geological realism!)
      const rimArcs = 6;
      const rimStart = rng() * Math.PI * 2;
      for (let k = 0; k < rimArcs; k++) {
        if (rng() < 0.18) continue; // slight natural rim breach
        const a0 = rimStart + (k / rimArcs) * Math.PI * 2;
        const a1 = a0 + (Math.PI * 2) / (rimArcs * 1.35);
        const rOff = cR * (0.72 + (rng() - 0.5) * 0.06);
        const p0 = { x: geom.inCenter.x + Math.cos(a0) * rOff, y: geom.inCenter.y + Math.sin(a0) * rOff };
        const p1 = { x: geom.inCenter.x + Math.cos(a1) * rOff, y: geom.inCenter.y + Math.sin(a1) * rOff };
        if (signedDistPoly2D(p0.x, p0.y, poly2D) < 0.04 && signedDistPoly2D(p1.x, p1.y, poly2D) < 0.04) {
          pushBrush(
            'mountain',
            p0,
            p1,
            cR * 0.18,
            (0.04 + 0.065 * sizeRelief) * strMul * (0.7 + rng() * 0.5),
            0.85,
          );
        }
      }

      // 3) Central rebound peak (complex crater when diameter > ~15 km or over land)
      if (boundKm > 8 || meanElevKm / maxReliefKm > -0.15) {
        const peakR = cR * (0.20 + rng() * 0.06);
        pushBrush(
          'mountain',
          geom.inCenter,
          geom.inCenter,
          peakR,
          depth * (0.48 + rng() * 0.18),
          0.72,
        );
      }
      break;
    }
  }

  // Always emit brushOps BEFORE polyOps for 100% GPU (`planetShader.ts`) & CPU (`tectonics.ts`) parity!
  return {
    ops: [...brushOps, ...polyOps],
    groupId,
    label: presetDef.label,
  };
}
