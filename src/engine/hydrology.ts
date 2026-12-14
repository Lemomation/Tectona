import type { RiverSegment, Vec3 } from '../types/planet';
import { mulberry32 } from './noise';

export const CURRENTS_GRID_W = 128;
export const CURRENTS_GRID_H = 64;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function normVec3(v: Vec3): Vec3 {
  const len = Math.hypot(v.x, v.y, v.z) || 1;
  return { x: v.x / len, y: v.y / len, z: v.z / len };
}

function dot3(a: Vec3, b: Vec3): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

function cross3(a: Vec3, b: Vec3): Vec3 {
  return {
    x: a.y * b.z - a.z * b.y,
    y: a.z * b.x - a.x * b.z,
    z: a.x * b.y - a.y * b.x,
  };
}

// ---------------------------------------------------------------------------
// Exact JS match of Ashima 3D Simplex Noise from planetShader.ts
// Guarantees the river solver sees the EXACT same mountains, ridges, bays,
// and inland lakes that the GPU shader renders!
// ---------------------------------------------------------------------------
function mod289Scalar(x: number): number {
  return x - Math.floor(x * (1.0 / 289.0)) * 289.0;
}

function permuteScalar(x: number): number {
  return mod289Scalar((x * 34.0 + 10.0) * x);
}

function taylorInvSqrtScalar(r: number): number {
  return 1.79284291400159 - 0.85373472095314 * r;
}

function snoise3(vx: number, vy: number, vz: number): number {
  const C1 = 1.0 / 6.0;
  const C2 = 1.0 / 3.0;

  const s = (vx + vy + vz) * C2;
  const ix = Math.floor(vx + s);
  const iy = Math.floor(vy + s);
  const iz = Math.floor(vz + s);

  const t = (ix + iy + iz) * C1;
  const x0x = vx - ix + t;
  const x0y = vy - iy + t;
  const x0z = vz - iz + t;

  const gx = x0y <= x0x ? 1.0 : 0.0;
  const gy = x0z <= x0y ? 1.0 : 0.0;
  const gz = x0x <= x0z ? 1.0 : 0.0;
  const lx = 1.0 - gx;
  const ly = 1.0 - gy;
  const lz = 1.0 - gz;

  const i1x = Math.min(gx, lz);
  const i1y = Math.min(gy, lx);
  const i1z = Math.min(gz, ly);

  const i2x = Math.max(gx, lz);
  const i2y = Math.max(gy, lx);
  const i2z = Math.max(gz, ly);

  const x1x = x0x - i1x + C1;
  const x1y = x0y - i1y + C1;
  const x1z = x0z - i1z + C1;

  const x2x = x0x - i2x + C2;
  const x2y = x0y - i2y + C2;
  const x2z = x0z - i2z + C2;

  const x3x = x0x - 0.5;
  const x3y = x0y - 0.5;
  const x3z = x0z - 0.5;

  const mix = mod289Scalar(ix);
  const miy = mod289Scalar(iy);
  const miz = mod289Scalar(iz);

  const p0 = permuteScalar(permuteScalar(permuteScalar(miz) + miy) + mix);
  const p1 = permuteScalar(permuteScalar(permuteScalar(miz + i1z) + miy + i1y) + mix + i1x);
  const p2 = permuteScalar(permuteScalar(permuteScalar(miz + i2z) + miy + i2y) + mix + i2x);
  const p3 = permuteScalar(permuteScalar(permuteScalar(miz + 1.0) + miy + 1.0) + mix + 1.0);

  const nsx = 2.0 * 0.142857142857;
  const nsy = 0.5 * 0.142857142857 - 1.0;
  const nsz = 0.142857142857;
  const nsz2 = nsz * nsz;

  const evalGradDot = (pVal: number, xx: number, xy: number, xz: number): number => {
    const j = pVal - 49.0 * Math.floor(pVal * nsz2);
    const x_ = Math.floor(j * nsz);
    const y_ = Math.floor(j - 7.0 * x_);
    const gx0 = x_ * nsx + nsy;
    const gy0 = y_ * nsx + nsy;
    const h = 1.0 - Math.abs(gx0) - Math.abs(gy0);
    const sx = Math.floor(gx0) * 2.0 + 1.0;
    const sy = Math.floor(gy0) * 2.0 + 1.0;
    const sh = h < 0.0 ? -1.0 : 0.0;
    let px = gx0 + sx * sh;
    let py = gy0 + sy * sh;
    let pz = h;
    const invN = taylorInvSqrtScalar(px * px + py * py + pz * pz);
    px *= invN;
    py *= invN;
    pz *= invN;
    let m = Math.max(0.5 - (xx * xx + xy * xy + xz * xz), 0.0);
    m = m * m;
    return m * m * (px * xx + py * xy + pz * xz);
  };

  return (
    105.0 *
    (evalGradDot(p0, x0x, x0y, x0z) +
      evalGradDot(p1, x1x, x1y, x1z) +
      evalGradDot(p2, x2x, x2y, x2z) +
      evalGradDot(p3, x3x, x3y, x3z))
  );
}

function fbmSimplex4(px: number, py: number, pz: number): number {
  let sum = 0;
  let amp = 0.5;
  let freq = 1.0;
  let norm = 0;
  for (let i = 0; i < 4; i++) {
    sum += amp * snoise3(px * freq, py * freq, pz * freq);
    norm += amp;
    freq *= 2.03;
    amp *= 0.5;
  }
  return sum / norm;
}

function alpineRidgedOctaves(
  px: number,
  py: number,
  pz: number,
  octaves: number,
): number {
  let sum = 0;
  let norm = 0;
  let amp = 0.52;
  let weight = 1.0;
  let qx = px;
  let qy = py;
  let qz = pz;

  for (let i = 0; i < octaves; i++) {
    const n = snoise3(qx, qy, qz);
    let r = clamp(1.0 - Math.sqrt(n * n + 0.004), 0.0, 1.0);
    r = r * r;
    r *= weight;
    weight = clamp(r * 1.95, 0.12, 1.0);
    sum += r * amp;
    norm += amp;

    // Exact 3D orthonormal golden octave rotation (matches GLSL OCT_ROT: columns (0,-0.8,-0.6), (0.8,0.36,-0.48), (0.6,-0.48,0.64))
    const rx = (0.8 * qy + 0.6 * qz) * 2.08 + 13.7;
    const ry = (-0.8 * qx + 0.36 * qy - 0.48 * qz) * 2.08 - 9.3;
    const rz = (-0.6 * qx - 0.48 * qy + 0.64 * qz) * 2.08 + 5.1;
    qx = rx;
    qy = ry;
    qz = rz;
    amp *= 0.48;
  }
  return sum / norm;
}

/**
 * Local tangent basis (east, north) at any unit-sphere point p.
 */
function localTangent(p: Vec3): { east: Vec3; north: Vec3 } {
  const upRef: Vec3 = Math.abs(p.y) < 0.96 ? { x: 0, y: 1, z: 0 } : { x: 1, y: 0, z: 0 };
  const east = normVec3(cross3(upRef, p));
  const north = normVec3(cross3(p, east));
  return { east, north };
}

/**
 * Exact JS match of planetShader.ts macro terrain + swirl-free alpine ridged erosion.
 * Shared between river hydrology and CPU hover surface probes for 100% visual consistency.
 */
export function evalMacroSurfaceDelta(
  p: Vec3,
  baseElev: number,
  stress: number,
  seedOff: [number, number, number],
): number {
  const [ox, oy, oz] = seedOff;
  const f1 = fbmSimplex4(p.x * 8.5 + ox, p.y * 8.5 + oy, p.z * 8.5 + oz);
  const landMask = smoothstep(-0.06, 0.14, baseElev);
  const uplandMask = smoothstep(0.19, 0.46, baseElev);
  const orogenyMask = smoothstep(0.05, 0.48, Math.max(0, stress)) * smoothstep(0.01, 0.18, baseElev);
  const mStrength = Math.max(uplandMask, orogenyMask);

  let alpineRelief = 0;
  if (mStrength > 0.002) {
    const rMain = alpineRidgedOctaves(
      p.x * 13.0 - ox,
      p.y * 13.0 + oy,
      p.z * 13.0 - oz,
      5,
    );
    const rRib = alpineRidgedOctaves(
      p.x * 29.0 + oz + 7.1,
      p.y * 29.0 - ox - 4.3,
      p.z * 29.0 + oy + 9.2,
      3,
    );
    const spurGate = smoothstep(0.14, 0.66, rMain);
    const profile = rMain * 0.78 + rRib * 0.22 * spurGate - 0.34;
    const alpineAmp = 0.17 * uplandMask + 0.32 * orogenyMask;
    alpineRelief = profile * alpineAmp * 1.65;
  }

  return f1 * (0.044 + 0.032 * landMask) + alpineRelief;
}

/**
 * Scientifically grounded Continuous Spherical Mountain-to-Sea River Network Solver:
 *
 * Completely eliminates D8 grid staircases, flat-fill parallel comb lines,
 * mid-plain random spawns, and lake/coastline mismatches:
 * 1. Samples the EXACT continuous surface elevation (tectonic heightfield + GPU macro FBM/ridges),
 *    so rivers see every real mountain peak, valley, bay, and inland lake!
 * 2. Seeds headwaters strictly on mountain peaks, alpine ridges, and wet upland hills
 *    with Poisson-disk angular separation (parallel rivers cannot spawn side-by-side).
 * 3. Traces continuous spherical steepest-descent with inertia + water-gap saddle escape,
 *    stopping accurately at the exact shoreline of oceans, bays, and lakes (elev <= 0).
 * 4. Active dendritic tributary capture: secondary mountain/hill streams naturally bend
 *    downhill and join existing lower rivers at acute downstream confluence angles,
 *    propagating precipitation-weighted discharge Q downstream (Leopold-Maddock width W ∝ Q^0.40).
 * 5. Smooth Catmull-Rom splines + safe lowland-only Leopold-Wolman meandering (verified on land),
 *    plus subtle alluvial valley carving directly into the tectonic heightfield.
 */
export function solveRivers(
  rawElev: Float32Array,
  stressArr: Float32Array,
  precipArr: Float32Array,
  W: number,
  H: number,
  radiusKm: number,
  seed: number,
  seedOff: [number, number, number],
  seaShiftNorm = 0,
): RiverSegment[] {
  // Smooth bilinear sampler on tectonic grid
  const sampleGrid = (arr: Float32Array, p: Vec3): number => {
    const lon = Math.atan2(p.z, p.x);
    const lat = Math.asin(clamp(p.y, -1, 1));
    const u = (lon / (Math.PI * 2) + 0.5) * W - 0.5;
    const v = (0.5 - lat / Math.PI) * H - 0.5;

    const x0 = ((Math.floor(u) % W) + W) % W;
    const x1 = (x0 + 1) % W;
    const y0 = clamp(Math.floor(v), 0, H - 1);
    const y1 = Math.min(H - 1, y0 + 1);
    const fx = u - Math.floor(u);
    const fy = clamp(v - Math.floor(v), 0, 1);

    const a = arr[y0 * W + x0] + (arr[y0 * W + x1] - arr[y0 * W + x0]) * fx;
    const b = arr[y1 * W + x0] + (arr[y1 * W + x1] - arr[y1 * W + x0]) * fx;
    return a + (b - a) * fy;
  };

  // Exact continuous rendered elevation matching planetShader.ts evaluateElevation!
  const evalSurfaceElev = (p: Vec3): number => {
    const baseElev = sampleGrid(rawElev, p);
    const stress = sampleGrid(stressArr, p);
    return baseElev + evalMacroSurfaceDelta(p, baseElev, stress, seedOff) - seaShiftNorm;
  };

  // Smooth tangent-plane downhill gradient on the sphere
  const evalDownhillDir = (
    p: Vec3,
    east: Vec3,
    north: Vec3,
    eps: number,
  ): { dir: Vec3; slope: number } => {
    const pE = normVec3({ x: p.x + east.x * eps, y: p.y + east.y * eps, z: p.z + east.z * eps });
    const pW = normVec3({ x: p.x - east.x * eps, y: p.y - east.y * eps, z: p.z - east.z * eps });
    const pN = normVec3({ x: p.x + north.x * eps, y: p.y + north.y * eps, z: p.z + north.z * eps });
    const pS = normVec3({ x: p.x - north.x * eps, y: p.y - north.y * eps, z: p.z - north.z * eps });

    const dEdE = (evalSurfaceElev(pE) - evalSurfaceElev(pW)) / (2 * eps);
    const dEdN = (evalSurfaceElev(pN) - evalSurfaceElev(pS)) / (2 * eps);

    // Downhill = negative gradient
    const gx = -(east.x * dEdE + north.x * dEdN);
    const gy = -(east.y * dEdE + north.y * dEdN);
    const gz = -(east.z * dEdE + north.z * dEdN);
    const slope = Math.hypot(dEdE, dEdN);
    if (slope < 1e-6) {
      return { dir: east, slope: 0 };
    }
    return { dir: normVec3({ x: gx, y: gy, z: gz }), slope };
  };

  // -------------------------------------------------------------------------
  // Step 1: Discover genuine Mountain & Highland Headwater Candidates
  // Uniform Fibonacci sphere sampling -> ZERO polar or grid bias!
  // -------------------------------------------------------------------------
  const rng = mulberry32(seed ^ 0x517cc1b7);
  const fibSamples = 4200;
  const goldenAngle = Math.PI * (3 - Math.sqrt(5));

  interface HeadwaterCand {
    pos: Vec3;
    elev: number;
    precip: number;
    score: number;
    isMountain: boolean;
  }

  const mountainCands: HeadwaterCand[] = [];
  const uplandCands: HeadwaterCand[] = [];

  for (let i = 0; i < fibSamples; i++) {
    const y = 1 - ((i + 0.5) / fibSamples) * 2;
    if (Math.abs(y) > 0.94) continue; // skip extreme polar ice caps (>70 deg)
    const r = Math.sqrt(Math.max(0, 1 - y * y));
    const theta = goldenAngle * i + rng() * 0.08;
    const pos: Vec3 = {
      x: Math.cos(theta) * r,
      y,
      z: Math.sin(theta) * r,
    };

    const elev = evalSurfaceElev(pos);
    if (elev < 0.065) continue; // NEVER spawn rivers in flat coastal lowlands!

    const precip = sampleGrid(precipArr, pos);
    if (precip < 0.14) continue; // skip hyper-arid desert centers without mountains

    // Verify point sits on a real mountain flank / ridge crest / highland (not bottom of a flat trough)
    const { east, north } = localTangent(pos);
    const probeR = 0.022;
    let lowerNeighbors = 0;
    for (let k = 0; k < 6; k++) {
      const a = (k / 6) * Math.PI * 2;
      const ca = Math.cos(a) * probeR;
      const sa = Math.sin(a) * probeR;
      const q = normVec3({
        x: pos.x + east.x * ca + north.x * sa,
        y: pos.y + east.y * ca + north.y * sa,
        z: pos.z + east.z * ca + north.z * sa,
      });
      if (evalSurfaceElev(q) < elev - 0.004) {
        lowerNeighbors++;
      }
    }
    if (lowerNeighbors < 3) continue; // must clearly sit above surrounding terrain!

    const stress = Math.max(0, sampleGrid(stressArr, pos));
    const isMountain = elev >= 0.135;
    const score =
      (elev * 2.4 + stress * 0.65) *
      Math.pow(Math.max(0.15, precip), 1.1) *
      (0.85 + rng() * 0.3);

    if (isMountain) {
      mountainCands.push({ pos, elev, precip, score, isMountain: true });
    } else if (precip > 0.34) {
      uplandCands.push({ pos, elev, precip, score, isMountain: false });
    }
  }

  mountainCands.sort((a, b) => b.score - a.score);
  uplandCands.sort((a, b) => b.score - a.score);

  // Poisson-disk select spaced headwaters: primary mountains first, then secondary mountain/upland tributaries
  const selectedStarts: HeadwaterCand[] = [];
  const acceptWithSpacing = (
    cands: HeadwaterCand[],
    minDistRad: number,
    maxCount: number,
  ) => {
    const minDistSq = minDistRad * minDistRad;
    for (let i = 0; i < cands.length && selectedStarts.length < maxCount; i++) {
      const c = cands[i];
      let tooClose = false;
      for (let j = 0; j < selectedStarts.length; j++) {
        const s = selectedStarts[j].pos;
        const dx = c.pos.x - s.x;
        const dy = c.pos.y - s.y;
        const dz = c.pos.z - s.z;
        if (dx * dx + dy * dy + dz * dz < minDistSq) {
          tooClose = true;
          break;
        }
      }
      if (!tooClose) selectedStarts.push(c);
    }
  };

  // Tier 1: Major continental mountain headwaters (well spaced -> distinct mainstems)
  acceptWithSpacing(mountainCands, 0.145, 34);
  // Tier 2: Secondary alpine peaks (form dendritic tributaries feeding the mainstems!)
  acceptWithSpacing(mountainCands, 0.072, 76);
  // Tier 3: Wet upland hills far from mountains (so broad green continents still drain naturally)
  acceptWithSpacing(uplandCands, 0.13, 98);

  // -------------------------------------------------------------------------
  // Step 2: Trace Continuous Downhill Rivers with Dendritic Confluence Capture
  // -------------------------------------------------------------------------
  interface RiverNode {
    pos: Vec3;
    elev: number;
    slope: number;
    precip: number;
    tang: Vec3;
    discharge: number;
  }

  interface TracedRiver {
    id: number;
    nodes: RiverNode[];
    parentRiverId: number; // -1 if ends in ocean/lake
    parentNodeIdx: number;
    isMountainOrigin: boolean;
  }

  const rivers: TracedRiver[] = [];
  const allNodes: { pos: Vec3; elev: number; riverId: number; nodeIdx: number; tang: Vec3 }[] = [];

  const STEP_RAD = 0.0135; // ~86 km continuous step on Earth -> silky smooth after Catmull-Rom
  const MAX_STEPS = 125;
  const CAPTURE_SNAP_RAD = 0.025;
  const CAPTURE_STEER_RAD = 0.056;

  for (let sIdx = 0; sIdx < selectedStarts.length; sIdx++) {
    const start = selectedStarts[sIdx];
    const nodes: RiverNode[] = [];
    let curP = start.pos;
    let curE = start.elev;
    let prevDir: Vec3 | null = null;
    let endedInWater = false;
    let parentRiverId = -1;
    let parentNodeIdx = -1;
    let parallelConflictCount = 0;

    for (let step = 0; step < MAX_STEPS; step++) {
      const { east, north } = localTangent(curP);
      // Blend fine + regional terrain gradient so rivers follow true valleys & avoid micro-traps
      const gFine = evalDownhillDir(curP, east, north, 0.009);
      const gWide = evalDownhillDir(curP, east, north, 0.026);

      let flowDir = normVec3({
        x: gFine.dir.x * 0.65 + gWide.dir.x * 0.35,
        y: gFine.dir.y * 0.65 + gWide.dir.y * 0.35,
        z: gFine.dir.z * 0.65 + gWide.dir.z * 0.35,
      });

      if (prevDir) {
        // Gentle hydrological inertia prevents sharp zigzags
        flowDir = normVec3({
          x: prevDir.x * 0.34 + flowDir.x * 0.66,
          y: prevDir.y * 0.34 + flowDir.y * 0.66,
          z: prevDir.z * 0.34 + flowDir.z * 0.66,
        });
      }

      // Check existing rivers for dendritic tributary capture (strictly downhill & downstream-aligned!)
      if (step >= 2 && allNodes.length > 0) {
        let bestDist = CAPTURE_STEER_RAD;
        let bestNode: (typeof allNodes)[number] | null = null;
        let tooCloseSameLevel = false;

        for (let i = 0; i < allNodes.length; i++) {
          const an = allNodes[i];
          const dx = an.pos.x - curP.x;
          const dy = an.pos.y - curP.y;
          const dz = an.pos.z - curP.z;
          const dist = Math.hypot(dx, dy, dz);
          if (dist < CAPTURE_STEER_RAD) {
            if (an.elev < curE + 0.008) {
              // Ensure acute downstream confluence angle (avoid flowing backwards into parent!)
              const toNode = normVec3({ x: dx, y: dy, z: dz });
              const align = dot3(toNode, an.tang);
              if (align > -0.25 && dist < bestDist) {
                bestDist = dist;
                bestNode = an;
              }
            } else if (dist < 0.032) {
              tooCloseSameLevel = true;
            }
          }
        }

        if (bestNode) {
          if (bestDist <= CAPTURE_SNAP_RAD) {
            // Cleanly connect into parent river confluence!
            nodes.push({
              pos: curP,
              elev: curE,
              slope: gFine.slope,
              precip: sampleGrid(precipArr, curP),
              tang: flowDir,
              discharge: 0,
            });
            nodes.push({
              pos: bestNode.pos,
              elev: bestNode.elev,
              slope: gFine.slope,
              precip: sampleGrid(precipArr, bestNode.pos),
              tang: bestNode.tang,
              discharge: 0,
            });
            parentRiverId = bestNode.riverId;
            parentNodeIdx = bestNode.nodeIdx;
            break;
          } else {
            // Smoothly steer valley downhill toward parent confluence!
            const toParent = normVec3({
              x: bestNode.pos.x - curP.x,
              y: bestNode.pos.y - curP.y,
              z: bestNode.pos.z - curP.z,
            });
            const pull = smoothstep(CAPTURE_STEER_RAD, CAPTURE_SNAP_RAD, bestDist) * 0.62;
            flowDir = normVec3({
              x: flowDir.x * (1 - pull) + toParent.x * pull,
              y: flowDir.y * (1 - pull) + toParent.y * pull,
              z: flowDir.z * (1 - pull) + toParent.z * pull,
            });
          }
        } else if (tooCloseSameLevel) {
          parallelConflictCount++;
          if (parallelConflictCount >= 3) break; // reject parallel duplicate stream!
        }
      }

      nodes.push({
        pos: curP,
        elev: curE,
        slope: gFine.slope,
        precip: sampleGrid(precipArr, curP),
        tang: flowDir,
        discharge: 0,
      });

      // Candidate next position along smooth downhill tangent
      let nextP = normVec3({
        x: curP.x + flowDir.x * STEP_RAD,
        y: curP.y + flowDir.y * STEP_RAD,
        z: curP.z + flowDir.z * STEP_RAD,
      });
      let nextE = evalSurfaceElev(nextP);

      // If we hit a local depression or ridge rim (nextE >= curE - eps), search radially for the lowest valley escape (water gap)!
      if (nextE >= curE - 0.0006 && nextE > 0.0) {
        let bestEscapeP: Vec3 | null = null;
        let bestEscapeE = curE - 0.0012;
        const radii = [STEP_RAD * 1.4, STEP_RAD * 2.8, STEP_RAD * 4.8];

        for (let ri = 0; ri < radii.length && !bestEscapeP; ri++) {
          const rad = radii[ri];
          for (let aIdx = 0; aIdx < 16; aIdx++) {
            const ang = (aIdx / 16) * Math.PI * 2;
            const ca = Math.cos(ang);
            const sa = Math.sin(ang);
            const candDir = {
              x: east.x * ca + north.x * sa,
              y: east.y * ca + north.y * sa,
              z: east.z * ca + north.z * sa,
            };
            // Don't U-turn straight back up our own valley
            if (prevDir && dot3(candDir, prevDir) < -0.55) continue;

            const testP = normVec3({
              x: curP.x + candDir.x * rad,
              y: curP.y + candDir.y * rad,
              z: curP.z + candDir.z * rad,
            });
            const testE = evalSurfaceElev(testP);
            if (testE < bestEscapeE) {
              bestEscapeE = testE;
              bestEscapeP = normVec3({
                x: curP.x + candDir.x * STEP_RAD,
                y: curP.y + candDir.y * STEP_RAD,
                z: curP.z + candDir.z * STEP_RAD,
              });
            }
          }
        }

        if (bestEscapeP) {
          flowDir = normVec3({
            x: bestEscapeP.x - curP.x,
            y: bestEscapeP.y - curP.y,
            z: bestEscapeP.z - curP.z,
          });
          nextP = bestEscapeP;
          nextE = evalSurfaceElev(nextP);
        } else {
          // True closed highland depression with no outlet -> abort incomplete puddle trace
          break;
        }
      }

      // Check self-loop prevention
      let selfHit = false;
      for (let k = 0; k < nodes.length - 3; k++) {
        const np = nodes[k].pos;
        const d = Math.hypot(nextP.x - np.x, nextP.y - np.y, nextP.z - np.z);
        if (d < STEP_RAD * 1.15) {
          selfHit = true;
          break;
        }
      }
      if (selfHit) break;

      // Exact Ocean / Bay / Lake Shoreline Termination!
      if (nextE <= 0.0) {
        // Binary search exact water boundary (elev == 0)
        let loP = curP;
        let hiP = nextP;
        for (let b = 0; b < 5; b++) {
          const midP = normVec3({
            x: (loP.x + hiP.x) * 0.5,
            y: (loP.y + hiP.y) * 0.5,
            z: (loP.z + hiP.z) * 0.5,
          });
          if (evalSurfaceElev(midP) > 0.0) loP = midP;
          else hiP = midP;
        }
        // Step slightly past shoreline into the water so river mouth blends seamlessly into lake/ocean!
        const mouthP = normVec3({
          x: hiP.x + flowDir.x * 0.0035,
          y: hiP.y + flowDir.y * 0.0035,
          z: hiP.z + flowDir.z * 0.0035,
        });
        nodes.push({
          pos: mouthP,
          elev: evalSurfaceElev(mouthP),
          slope: gFine.slope,
          precip: sampleGrid(precipArr, mouthP),
          tang: flowDir,
          discharge: 0,
        });
        endedInWater = true;
        break;
      }

      prevDir = flowDir;
      curP = nextP;
      curE = nextE;
    }

    // Only accept rivers that reach an ocean/lake OR merge cleanly into a valid parent river!
    const minNodes = parentRiverId >= 0 ? 4 : 6;
    if ((endedInWater || parentRiverId >= 0) && nodes.length >= minNodes) {
      const riverId = rivers.length;
      rivers.push({
        id: riverId,
        nodes,
        parentRiverId,
        parentNodeIdx,
        isMountainOrigin: start.isMountain,
      });

      // Register nodes (skip the very last mouth/confluence point so new tributaries join upstream cleanly)
      for (let i = 1; i < nodes.length - 1; i++) {
        allNodes.push({
          pos: nodes[i].pos,
          elev: nodes[i].elev,
          riverId,
          nodeIdx: i,
          tang: nodes[i].tang,
        });
      }
    }
  }

  if (rivers.length === 0) return [];

  // -------------------------------------------------------------------------
  // Step 3: Exact Topological Downstream Discharge Propagation (Tributaries -> Mainstem)
  // -------------------------------------------------------------------------
  // Process in reverse creation order (tributaries were created after their parents!)
  for (let r = rivers.length - 1; r >= 0; r--) {
    const riv = rivers[r];
    let accQ = riv.isMountainOrigin ? 1.8 : 0.9; // Alpine snowmelt/spring headwater discharge
    for (let i = 0; i < riv.nodes.length; i++) {
      const n = riv.nodes[i];
      accQ += Math.pow(Math.max(0.08, n.precip), 1.35) * 1.15 + 0.12;
      n.discharge += accQ;
    }

    // Transfer total tributary discharge into its parent river from the confluence downstream!
    if (riv.parentRiverId >= 0 && riv.parentRiverId < r) {
      const parent = rivers[riv.parentRiverId];
      const tribTotalQ = riv.nodes[riv.nodes.length - 1].discharge;
      for (let j = riv.parentNodeIdx; j < parent.nodes.length; j++) {
        parent.nodes[j].discharge += tribTotalQ;
      }
    }
  }

  // Keep the most significant river basins cleanly capped so total segments fit 100% inside GPU buffer (<= 1000)
  // -> ZERO disappearing/reappearing segments at any zoom level!
  const rankedRivers = rivers
    .map((riv) => ({
      riv,
      mouthQ: riv.nodes[riv.nodes.length - 1].discharge,
      isMain: riv.parentRiverId < 0,
    }))
    .sort((a, b) => {
      if (a.isMain !== b.isMain) return a.isMain ? -1 : 1;
      return b.mouthQ - a.mouthQ;
    });

  // -------------------------------------------------------------------------
  // Step 4: Smooth Catmull-Rom Splines + Safe Lowland Meandering + Valley Carving
  // -------------------------------------------------------------------------
  const segments: RiverSegment[] = [];
  const MAX_TOTAL_SEGMENTS = 940;

  for (let k = 0; k < rankedRivers.length; k++) {
    if (segments.length >= MAX_TOTAL_SEGMENTS) break;
    const { riv, mouthQ } = rankedRivers[k];
    const pts = riv.nodes;
    if (pts.length < 3) continue;

    // 1-pass gentle Laplacian smoothing on interior control points (keeps endpoints pinned!)
    const ctrlPts: Vec3[] = pts.map((n) => n.pos);
    const smoothed: Vec3[] = [ctrlPts[0]];
    for (let i = 1; i < ctrlPts.length - 1; i++) {
      smoothed.push(
        normVec3({
          x: ctrlPts[i - 1].x * 0.22 + ctrlPts[i].x * 0.56 + ctrlPts[i + 1].x * 0.22,
          y: ctrlPts[i - 1].y * 0.22 + ctrlPts[i].y * 0.56 + ctrlPts[i + 1].y * 0.22,
          z: ctrlPts[i - 1].z * 0.22 + ctrlPts[i].z * 0.56 + ctrlPts[i + 1].z * 0.22,
        }),
      );
    }
    smoothed.push(ctrlPts[ctrlPts.length - 1]);

    // Convert discharge Q to realistic physical channel width (Leopold-Maddock W ∝ Q^0.40)
    const widths: number[] = pts.map((n, idx) => {
      // Taper gently at the mountain headwater source
      const headTaper = idx === 0 ? 0.45 : idx === 1 ? 0.72 : 1.0;
      const widthKm = clamp(0.65 * Math.pow(Math.max(0.8, n.discharge), 0.42) * headTaper, 0.5, 22.0);
      return widthKm / Math.max(1200, radiusKm);
    });

    // Subdivide spans with Catmull-Rom cubic curves + gentle lowland-only meanders!
    const finalPts: Vec3[] = [smoothed[0]];
    const finalWidths: number[] = [widths[0]];
    const meanderPhase = rng() * Math.PI * 2;
    let arcLen = 0;

    // Adapt subdivision density so long rivers stay silky without blowing the segment budget
    const subDiv = pts.length > 26 ? 2 : 3;

    for (let i = 0; i < smoothed.length - 1; i++) {
      const p0 = smoothed[Math.max(0, i - 1)];
      const p1 = smoothed[i];
      const p2 = smoothed[i + 1];
      const p3 = smoothed[Math.min(smoothed.length - 1, i + 2)];

      const segLen = Math.hypot(p2.x - p1.x, p2.y - p1.y, p2.z - p1.z);
      if (segLen < 1e-6) continue;

      const avgSlope = (pts[i].slope + pts[i + 1].slope) * 0.5;
      const avgElev = (pts[i].elev + pts[i + 1].elev) * 0.5;
      const avgW = (widths[i] + widths[i + 1]) * 0.5;

      // Real Langbein-Leopold meandering: ONLY in flat lowland floodplains (low slope & low elevation)!
      const flatSlope = smoothstep(2.2, 0.25, avgSlope);
      const lowElev = smoothstep(0.16, 0.02, avgElev);
      const plainFactor = flatSlope * lowElev;

      // Pin meanders to 0 near headwater, confluence, and ocean/lake mouth
      const endFade =
        i === 0 || i === smoothed.length - 2
          ? 0.0
          : i === 1 || i === smoothed.length - 3
            ? 0.45
            : 1.0;

      const tang = normVec3({ x: p2.x - p1.x, y: p2.y - p1.y, z: p2.z - p1.z });
      const mid = normVec3({ x: p1.x + p2.x, y: p1.y + p2.y, z: p1.z + p2.z });
      const perp = normVec3(cross3(mid, tang));

      const wavelength = Math.max(STEP_RAD * 1.9, avgW * 16.0);
      const maxAmp = Math.min(STEP_RAD * 0.42, avgW * 4.5) * plainFactor * endFade;

      for (let s = 1; s <= subDiv; s++) {
        const t = s / subDiv;
        const t2 = t * t;
        const t3 = t2 * t;

        // Catmull-Rom spline position on the sphere
        const cr = (a: number, b: number, c: number, d: number) =>
          0.5 *
          (2 * b +
            (-a + c) * t +
            (2 * a - 5 * b + 4 * c - d) * t2 +
            (-a + 3 * b - 3 * c + d) * t3);

        let pt = normVec3({
          x: cr(p0.x, p1.x, p2.x, p3.x),
          y: cr(p0.y, p1.y, p2.y, p3.y),
          z: cr(p0.z, p1.z, p2.z, p3.z),
        });

        // Apply gentle lowland meander ONLY if the meandered point stays safely on land!
        const isVeryEnd = i === smoothed.length - 2 && s === subDiv;
        if (maxAmp > 1e-5 && !isVeryEnd) {
          const curArc = arcLen + segLen * t;
          const theta = (curArc / wavelength) * Math.PI * 2 + meanderPhase;
          const latShift = (Math.sin(theta) * 0.8 + Math.sin(theta * 2 + 0.7) * 0.2) * maxAmp;
          const shifted = normVec3({
            x: pt.x + perp.x * latShift,
            y: pt.y + perp.y * latShift,
            z: pt.z + perp.z * latShift,
          });
          if (evalSurfaceElev(shifted) > 0.008) {
            pt = shifted;
          }
        }

        finalPts.push(pt);
        finalWidths.push(widths[i] + (widths[i + 1] - widths[i]) * t);
      }

      arcLen += segLen;
    }

    // Subtle physical valley carving directly into rawElev so the terrain gently dips into river valleys!
    for (let i = 0; i < finalPts.length; i++) {
      const p = finalPts[i];
      const lon = Math.atan2(p.z, p.x);
      const lat = Math.asin(clamp(p.y, -1, 1));
      const gx = Math.round((lon / (Math.PI * 2) + 0.5) * W) % W;
      const gy = clamp(Math.round((0.5 - lat / Math.PI) * H), 1, H - 2);
      const wRad = finalWidths[i];
      const carveDepth = Math.min(0.022, 0.005 + wRad * 3.8);

      for (let dy = -1; dy <= 1; dy++) {
        const ny = gy + dy;
        if (ny < 0 || ny >= H) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const nx = (gx + dx + W) % W;
          const idx = ny * W + nx;
          if (rawElev[idx] > 0.02) {
            const fall = dx === 0 && dy === 0 ? 1.0 : 0.42;
            rawElev[idx] = Math.max(0.008, rawElev[idx] - carveDepth * fall);
          }
        }
      }
    }

    const order = mouthQ > 42 ? 4 : mouthQ > 20 ? 3 : mouthQ > 9 ? 2 : 1;

    for (let i = 0; i < finalPts.length - 1; i++) {
      if (segments.length >= MAX_TOTAL_SEGMENTS) break;
      segments.push({
        p0: finalPts[i],
        p1: finalPts[i + 1],
        width0Rad: finalWidths[i],
        width1Rad: finalWidths[i + 1],
        order,
        // Never pop segments in/out abruptly when zooming!
        minAltitudeKm: 999999,
      });
    }
  }

  return segments;
}

/**
 * Scientifically grounded 2D Spherical Barotropic Ocean Circulation Solver:
 * Solves the wind-driven vorticity / streamfunction PDE:
 *     ∇²ψ - β ∂ψ/∂x = -curl_z(τ_wind)   with strict Dirichlet boundary ψ = 0 on ALL landmasses!
 *
 * Output Float32Array(128 * 64 * 4):
 *   R = uEast (normalized [-1, 1])
 *   G = vNorth (normalized [-1, 1])
 *   B = speed [0, 1]
 *   A = thermalAnomaly [-1 = cold polar current, +1 = warm equatorial current]
 */
export function solveOceanCurrents(
  rawElev: Float32Array,
  srcW: number,
  srcH: number,
): Float32Array {
  const W = CURRENTS_GRID_W;
  const H = CURRENTS_GRID_H;
  const N = W * H;

  const isOcean = new Uint8Array(N);
  for (let y = 0; y < H; y++) {
    const sy = Math.min(srcH - 1, Math.floor(((y + 0.5) / H) * srcH));
    for (let x = 0; x < W; x++) {
      const sx = Math.min(srcW - 1, Math.floor(((x + 0.5) / W) * srcW));
      if (y > 0 && y < H - 1 && rawElev[sy * srcW + sx] < 0.0) {
        isOcean[y * W + x] = 1;
      }
    }
  }

  const forcing = new Float32Array(H);
  const cosLatArr = new Float32Array(H);
  const dLat = Math.PI / H;
  const dLon = (Math.PI * 2) / W;

  for (let y = 0; y < H; y++) {
    const lat = (0.5 - (y + 0.5) / H) * Math.PI;
    cosLatArr[y] = Math.max(0.18, Math.cos(lat));
    const eps = 0.01;
    const tauPlus = -Math.cos(3 * (lat + eps)) * Math.cos(lat + eps);
    const tauMinus = -Math.cos(3 * (lat - eps)) * Math.cos(lat - eps);
    const dTauDLat = (tauPlus - tauMinus) / (2 * eps);
    const coriolisSign = Math.tanh(lat * 4.5);
    forcing[y] = -dTauDLat * coriolisSign * 0.9;
  }

  const psi = new Float32Array(N);
  const omega = 1.62;
  const invDLat2 = 1 / (dLat * dLat);

  for (let iter = 0; iter < 95; iter++) {
    for (let parity = 0; parity < 2; parity++) {
      for (let y = 1; y < H - 1; y++) {
        const cLat = cosLatArr[y];
        const invDLon2 = 1 / (dLon * dLon * cLat * cLat);
        const betaTerm = 0.35 / (dLon * cLat);
        const denom = 2 * invDLat2 + 2 * invDLon2 + 0.12;
        const fVal = forcing[y];

        for (let x = (y + parity) & 1; x < W; x += 2) {
          const idx = y * W + x;
          if (!isOcean[idx]) continue;

          const xL = x === 0 ? W - 1 : x - 1;
          const xR = x === W - 1 ? 0 : x + 1;
          const pL = psi[y * W + xL];
          const pR = psi[y * W + xR];
          const pU = psi[(y - 1) * W + x];
          const pD = psi[(y + 1) * W + x];

          const rhs =
            (pU + pD) * invDLat2 +
            (pL + pR) * invDLon2 +
            betaTerm * (pR - pL) * 0.5 -
            fVal;
          const target = rhs / denom;
          psi[idx] = psi[idx] + omega * (target - psi[idx]);
        }
      }
    }
  }

  const uArr = new Float32Array(N);
  const vArr = new Float32Array(N);
  let maxSpeed = 1e-4;

  for (let y = 1; y < H - 1; y++) {
    const cLat = cosLatArr[y];
    for (let x = 0; x < W; x++) {
      const idx = y * W + x;
      if (!isOcean[idx]) continue;

      const xL = x === 0 ? W - 1 : x - 1;
      const xR = x === W - 1 ? 0 : x + 1;

      const dPsiDLat = (psi[(y - 1) * W + x] - psi[(y + 1) * W + x]) / (2 * dLat);
      const dPsiDLon = (psi[y * W + xR] - psi[y * W + xL]) / (2 * dLon * cLat);

      const u = -dPsiDLat;
      const v = dPsiDLon;
      uArr[idx] = u;
      vArr[idx] = v;
      const spd = Math.hypot(u, v);
      if (spd > maxSpeed) maxSpeed = spd;
    }
  }

  const sst = new Float32Array(N);
  const sstBase = new Float32Array(N);
  for (let y = 0; y < H; y++) {
    const lat = (0.5 - (y + 0.5) / H) * Math.PI;
    const eqTemp = Math.cos(lat) * 2.0 - 1.0;
    for (let x = 0; x < W; x++) {
      const idx = y * W + x;
      sst[idx] = eqTemp;
      sstBase[idx] = eqTemp;
    }
  }

  const sstNext = new Float32Array(N);
  const invMax = 1 / maxSpeed;
  for (let step = 0; step < 18; step++) {
    for (let y = 1; y < H - 1; y++) {
      for (let x = 0; x < W; x++) {
        const idx = y * W + x;
        if (!isOcean[idx]) {
          sstNext[idx] = sstBase[idx];
          continue;
        }
        const u = uArr[idx] * invMax;
        const v = vArr[idx] * invMax;
        const srcX = (((x - u * 1.45) % W) + W) % W;
        const srcY = Math.max(1, Math.min(H - 2, y + v * 1.45));
        const ix = Math.floor(srcX);
        const iy = Math.floor(srcY);
        const fx = srcX - ix;
        const fy = srcY - iy;
        const ix1 = (ix + 1) % W;
        const iy1 = Math.min(H - 1, iy + 1);

        const s00 = sst[iy * W + ix];
        const s10 = sst[iy * W + ix1];
        const s01 = sst[iy1 * W + ix];
        const s11 = sst[iy1 * W + ix1];
        const advected = (s00 + (s10 - s00) * fx) * (1 - fy) + (s01 + (s11 - s01) * fx) * fy;
        sstNext[idx] = advected * 0.88 + sstBase[idx] * 0.12;
      }
    }
    sst.set(sstNext);
  }

  const out = new Float32Array(N * 4);
  for (let y = 0; y < H; y++) {
    const lat = (0.5 - (y + 0.5) / H) * Math.PI;
    const eqWarmth = Math.cos(lat) * 2.0 - 1.0;
    for (let x = 0; x < W; x++) {
      const idx = y * W + x;
      const o = idx * 4;
      if (!isOcean[idx]) {
        out[o] = 0;
        out[o + 1] = 0;
        out[o + 2] = 0;
        out[o + 3] = 0;
        continue;
      }
      const u = uArr[idx] * invMax;
      const v = vArr[idx] * invMax;
      const spd = Math.min(1.0, Math.pow(Math.hypot(u, v), 0.65));
      const anomaly = (sst[idx] - sstBase[idx]) * 3.8;
      const thermal = Math.max(-1, Math.min(1, anomaly * 0.72 + eqWarmth * 0.45));
      out[o] = u;
      out[o + 1] = v;
      out[o + 2] = spd;
      out[o + 3] = thermal;
    }
  }

  return out;
}
