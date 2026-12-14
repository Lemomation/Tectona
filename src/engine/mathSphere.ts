import type {
  CameraViewState,
  CivilizationEra,
  CoralAtoll,
  EditOpKind,
  ProjectionMode,
  RiverSegment,
  Settlement,
  SettlementTier,
  TerrainEditOp,
  Vec3,
} from '../types/planet';

export const MAX_ACTIVE_GPU_EDITS = 1024;
export const MAX_ACTIVE_GPU_RIVERS = 1024;
export const MAX_ACTIVE_GPU_ATOLLS = 64;
export const MAX_ACTIVE_GPU_POLYS = 128;
export const MAX_GPU_POLY_EDGES = 2048;
export const MAX_GPU_POLY_VERTS = 44;
export const MAX_ACTIVE_GPU_CITIES = 32;

export function isPolygonEditKind(kind: EditOpKind): boolean {
  return (
    kind === 'poly_land' ||
    kind === 'poly_sea' ||
    kind === 'poly_mountain' ||
    kind === 'poly_flatten'
  );
}

export interface TangentBasis {
  east: Vec3;
  north: Vec3;
  up: Vec3; // exact focus unit vector F
}

export function buildTangentBasis(latRad: number, lonRad: number): TangentBasis {
  const cosLat = Math.cos(latRad);
  const sinLat = Math.sin(latRad);
  const cosLon = Math.cos(lonRad);
  const sinLon = Math.sin(lonRad);

  // Unit vector pointing to focus point F on sphere
  const up: Vec3 = {
    x: cosLat * cosLon,
    y: sinLat,
    z: cosLat * sinLon,
  };
  // East tangent (increasing longitude: dF/dlon normalized)
  const east: Vec3 = {
    x: -sinLon,
    y: 0,
    z: cosLon,
  };
  // North tangent (increasing latitude: dF/dlat)
  const north: Vec3 = {
    x: -sinLat * cosLon,
    y: cosLat,
    z: -sinLat * sinLon,
  };
  return { east, north, up };
}

/**
 * Projects a Float64 unit-sphere point `p` into exact Float64 local tangent coordinates
 * relative to the focus point `basis.up`:
 * relLocal = [dot(p - up, east), dot(p - up, north), dot(p - up, up)]
 */
export function worldToRelLocal(p: Vec3, basis: TangentBasis): Vec3 {
  const dx = p.x - basis.up.x;
  const dy = p.y - basis.up.y;
  const dz = p.z - basis.up.z;
  return {
    x: dx * basis.east.x + dy * basis.east.y + dz * basis.east.z,
    y: dx * basis.north.x + dy * basis.north.y + dz * basis.north.z,
    z: dx * basis.up.x + dy * basis.up.y + dz * basis.up.z,
  };
}

/**
 * Converts a local tangent offset `relLocal` back to exact unit-sphere Float64 world vector.
 */
export function relLocalToWorld(rel: Vec3, basis: TangentBasis): Vec3 {
  const x = basis.east.x * rel.x + basis.north.x * rel.y + basis.up.x * (1 + rel.z);
  const y = basis.east.y * rel.x + basis.north.y * rel.y + basis.up.y * (1 + rel.z);
  const z = basis.east.z * rel.x + basis.north.z * rel.y + basis.up.z * (1 + rel.z);
  const len = Math.hypot(x, y, z) || 1;
  return { x: x / len, y: y / len, z: z / len };
}

export function normalizeLon(lonRad: number): number {
  let l = lonRad % (Math.PI * 2);
  if (l > Math.PI) l -= Math.PI * 2;
  if (l < -Math.PI) l += Math.PI * 2;
  return l;
}

export function clampLat(latRad: number): number {
  const limit = Math.PI * 0.5 - 1e-4;
  return Math.max(-limit, Math.min(limit, latRad));
}

/**
 * Exact Float64 ray-sphere (Globe) or Equirectangular (Flat 2D) screen-to-surface picker.
 * Matches the GLSL fragment shader to sub-millimeter precision at any zoom level!
 */
export function screenNdcToSurface(
  ndcX: number,
  ndcY: number,
  aspect: number,
  tanHalfFov: number,
  camera: CameraViewState,
  radiusKm: number,
  projection: ProjectionMode,
): { hit: boolean; unitPos: Vec3; relLocal: Vec3 } {
  const basis = buildTangentBasis(camera.focusLat, camera.focusLon);

  if (projection === 'flat2d') {
    const flatZoomRad = altitudeToFlatZoomRad(camera.altitudeKm, radiusKm);
    const dLon = ndcX * aspect * flatZoomRad;
    const dLat = ndcY * flatZoomRad;
    const lat = camera.focusLat + dLat;
    if (Math.abs(lat) > Math.PI * 0.5) {
      return { hit: false, unitPos: basis.up, relLocal: { x: 0, y: 0, z: 0 } };
    }
    const lon = normalizeLon(camera.focusLon + dLon);
    const cosLat = Math.cos(lat);
    const unitPos: Vec3 = {
      x: cosLat * Math.cos(lon),
      y: Math.sin(lat),
      z: cosLat * Math.sin(lon),
    };
    const relLocal = worldToRelLocal(unitPos, basis);
    return { hit: true, unitPos, relLocal };
  }

  // Globe mode: Citardauq exact analytical ray-sphere intersection relative to surface focus
  const h = Math.max(1e-6, camera.altitudeKm / radiusKm);
  const rx = ndcX * aspect * tanHalfFov;
  const ry = ndcY * tanHalfFov;
  const rz = -1.0;
  const rLen = Math.hypot(rx, ry, rz);
  const dx = rx / rLen;
  const dy = ry / rLen;
  const dz = rz / rLen;

  const b = -dz * (1.0 + h);
  const c = h * (2.0 + h);
  const disc = b * b - c;

  if (disc < 0) {
    return { hit: false, unitPos: basis.up, relLocal: { x: 0, y: 0, z: 0 } };
  }

  const t = c / (b + Math.sqrt(disc));
  const relLocal: Vec3 = {
    x: t * dx,
    y: t * dy,
    z: h + t * dz,
  };
  const unitPos = relLocalToWorld(relLocal, basis);
  return { hit: true, unitPos, relLocal };
}

/**
 * Maps camera altitudeKm smoothly to vertical half-span in radians for Flat 2D Equirectangular mode.
 */
export function altitudeToFlatZoomRad(altitudeKm: number, radiusKm: number): number {
  const h = altitudeKm / radiusKm;
  // At 14,000 km -> ~1.65 rad (whole globe height); at 0.25 km -> exact tangent scale
  return Math.min(Math.PI * 0.62, h * 0.52);
}

/**
 * Great-circle geodesic distance between two unit-sphere vectors in km.
 */
export function geodesicDistanceKm(a: Vec3, b: Vec3, radiusKm: number): number {
  const chord = Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
  const angle = 2 * Math.asin(Math.min(1, chord * 0.5));
  return angle * radiusKm;
}

/**
 * Spherical linear interpolation (slerp) between two unit vectors.
 */
export function slerpUnit(a: Vec3, b: Vec3, t: number): Vec3 {
  let d = a.x * b.x + a.y * b.y + a.z * b.z;
  d = Math.max(-1, Math.min(1, d));
  const omega = Math.acos(d);
  if (omega < 1e-6) {
    const x = a.x + (b.x - a.x) * t;
    const y = a.y + (b.y - a.y) * t;
    const z = a.z + (b.z - a.z) * t;
    const l = Math.hypot(x, y, z) || 1;
    return { x: x / l, y: y / l, z: z / l };
  }
  const sinO = Math.sin(omega);
  const w0 = Math.sin((1 - t) * omega) / sinO;
  const w1 = Math.sin(t * omega) / sinO;
  return {
    x: a.x * w0 + b.x * w1,
    y: a.y * w0 + b.y * w1,
    z: a.z * w0 + b.z * w1,
  };
}

const EDIT_KIND_TO_CODE: Record<EditOpKind, number> = {
  raise: 1,
  lower: 2,
  mountain: 3,
  island: 4,
  river: 5,
  flatten: 6,
  smooth: 7,
  crater: 8,
  atoll: 9,
  poly_land: 11,
  poly_sea: 12,
  poly_mountain: 13,
  poly_flatten: 14,
};

/**
 * Frustum-culls the planet's brush edit stack to the visible surface cone & packs up to 256 active edits
 * in Float64-recentered local tangent coordinates into a `256 x 3 x 4` Float32Array GPU texture!
 */
export function packVisibleEditsToTexture(
  edits: TerrainEditOp[],
  camera: CameraViewState,
  radiusKm: number,
  projection: ProjectionMode,
  aspect: number,
  tanHalfFov: number,
  outBuffer: Float32Array,
): number {
  if (edits.length === 0) return 0;

  const basis = buildTangentBasis(camera.focusLat, camera.focusLon);

  // Compute exact visibility bounds (with Globe backside-hemisphere horizon culling!)
  let viewRadiusChord = 2.1; // full globe fallback for flat2d
  let maxGlobeViewAngle = Math.PI;
  if (projection === 'globe') {
    const h = Math.max(1e-6, camera.altitudeKm / radiusKm);
    const horizonAngle = Math.acos(1.0 / (1.0 + h));
    const cornerTan = Math.hypot(aspect, 1) * tanHalfFov;
    const coneAngle = h * cornerTan * 1.45 + 0.04;
    // Generous +0.08 rad margin so features touching the limb never clip
    maxGlobeViewAngle = Math.min(Math.PI, Math.min(horizonAngle, coneAngle) + 0.08);
  } else {
    const flatZoom = altitudeToFlatZoomRad(camera.altitudeKm, radiusKm);
    if (flatZoom < 0.85) {
      viewRadiusChord = Math.min(2.1, flatZoom * Math.hypot(aspect, 1) * 1.9 + 0.03);
    }
  }

  // Filter brush edits that intersect the visible viewport / front hemisphere
  const visible: { op: TerrainEditOp; rel0: Vec3; rel1: Vec3; origIdx: number }[] = [];
  for (let i = 0; i < edits.length; i++) {
    const op = edits[i];
    if (isPolygonEditKind(op.kind) || op.kind === 'atoll') continue;

    const halfSeg = Math.hypot(op.p1.x - op.p0.x, op.p1.y - op.p0.y, op.p1.z - op.p0.z) * 0.5;
    let isVisible = false;
    if (projection === 'globe') {
      const mx = (op.p0.x + op.p1.x) * 0.5;
      const my = (op.p0.y + op.p1.y) * 0.5;
      const mz = (op.p0.z + op.p1.z) * 0.5;
      const mLen = Math.hypot(mx, my, mz) || 1;
      const dotUp = Math.max(
        -1,
        Math.min(1, (mx * basis.up.x + my * basis.up.y + mz * basis.up.z) / mLen),
      );
      const centerAngle = Math.acos(dotUp);
      isVisible = centerAngle <= maxGlobeViewAngle + op.radiusRad + halfSeg;
    } else {
      const mx = (op.p0.x + op.p1.x) * 0.5 - basis.up.x;
      const my = (op.p0.y + op.p1.y) * 0.5 - basis.up.y;
      const mz = (op.p0.z + op.p1.z) * 0.5 - basis.up.z;
      const distToFocus = Math.hypot(mx, my, mz);
      isVisible = distToFocus <= viewRadiusChord + op.radiusRad + halfSeg;
    }

    if (isVisible) {
      const rel0 = worldToRelLocal(op.p0, basis);
      const rel1 = worldToRelLocal(op.p1, basis);
      visible.push({ op, rel0, rel1, origIdx: i });
    }
  }

  let selected = visible;
  if (visible.length > MAX_ACTIVE_GPU_EDITS) {
    // Only when overflowing 1,024 simultaneous visible strokes:
    // prioritize purely by stroke world radius (camera-invariant -> zero pan/zoom flicker!),
    // then restore exact chronological order so layering never shifts.
    const sorted = [...visible].sort(
      (a, b) => b.op.radiusRad - a.op.radiusRad || b.origIdx - a.origIdx,
    );
    const kept = sorted.slice(0, MAX_ACTIVE_GPU_EDITS);
    kept.sort((a, b) => a.origIdx - b.origIdx);
    selected = kept;
  }

  const count = selected.length;
  const W = MAX_ACTIVE_GPU_EDITS;

  for (let i = 0; i < count; i++) {
    const { op, rel0, rel1 } = selected[i];

    // Row 0: relP0.xyz, radiusRad
    const r0 = i * 4;
    outBuffer[r0] = rel0.x;
    outBuffer[r0 + 1] = rel0.y;
    outBuffer[r0 + 2] = rel0.z;
    outBuffer[r0 + 3] = op.radiusRad;

    // Row 1: relP1.xyz, strength
    const r1 = (W + i) * 4;
    outBuffer[r1] = rel1.x;
    outBuffer[r1 + 1] = rel1.y;
    outBuffer[r1 + 2] = rel1.z;
    outBuffer[r1 + 3] = op.strength;

    // Row 2: kindCode, roughness, seed, 0
    const r2 = (W * 2 + i) * 4;
    outBuffer[r2] = EDIT_KIND_TO_CODE[op.kind];
    outBuffer[r2 + 1] = op.roughness;
    outBuffer[r2 + 2] = op.seed;
    outBuffer[r2 + 3] = 0;
  }

  return count;
}

/**
 * Packs frustum-culled visible river segments in Float64-recentered local tangent coords
 * into a MAX_ACTIVE_GPU_RIVERS x 2 RGBA32F DataTexture:
 *   Row 0: (relP0.x, relP0.y, relP0.z, width0Rad)
 *   Row 1: (relP1.x, relP1.y, relP1.z, width1Rad)
 */
export function packVisibleRiversToTexture(
  rivers: RiverSegment[],
  camera: CameraViewState,
  radiusKm: number,
  projection: ProjectionMode,
  aspect: number,
  tanHalfFov: number,
  outBuffer: Float32Array,
): number {
  if (rivers.length === 0) return 0;

  const basis = buildTangentBasis(camera.focusLat, camera.focusLon);
  const h = Math.max(1e-6, camera.altitudeKm / radiusKm);

  let viewRadiusChord = 2.1;
  if (projection === 'globe') {
    const cornerTan = Math.hypot(aspect, 1) * tanHalfFov;
    const visibleAngle = Math.min(Math.PI, h * cornerTan * 1.45 + 0.025);
    if (h < 0.72) {
      viewRadiusChord = Math.min(2.1, visibleAngle * 1.38);
    }
  } else {
    const flatZoom = altitudeToFlatZoomRad(camera.altitudeKm, radiusKm);
    if (flatZoom < 0.85) {
      viewRadiusChord = Math.min(2.1, flatZoom * Math.hypot(aspect, 1) * 1.9 + 0.025);
    }
  }

  const visible: { seg: RiverSegment; rel0: Vec3; rel1: Vec3; priority: number }[] = [];
  for (let i = 0; i < rivers.length; i++) {
    const seg = rivers[i];
    const rel0 = worldToRelLocal(seg.p0, basis);
    const rel1 = worldToRelLocal(seg.p1, basis);
    const midX = (rel0.x + rel1.x) * 0.5;
    const midY = (rel0.y + rel1.y) * 0.5;
    const midZ = (rel0.z + rel1.z) * 0.5;
    // Cull backside of globe cleanly when zoomed in or out
    if (projection === 'globe' && midZ < -1.15) continue;
    const halfSeg = Math.hypot(rel1.x - rel0.x, rel1.y - rel0.y, rel1.z - rel0.z) * 0.5;
    const distToFocus = Math.hypot(midX, midY, midZ);
    const maxW = Math.max(seg.width0Rad, seg.width1Rad);

    if (distToFocus <= viewRadiusChord + halfSeg + maxW * 5.0) {
      visible.push({
        seg,
        rel0,
        rel1,
        priority: (seg.order * 2.0 + maxW * 400) / Math.max(0.01, distToFocus + 0.05),
      });
    }
  }

  let selected = visible;
  if (visible.length > MAX_ACTIVE_GPU_RIVERS) {
    visible.sort((a, b) => b.priority - a.priority);
    selected = visible.slice(0, MAX_ACTIVE_GPU_RIVERS);
  }

  const count = selected.length;
  const W = MAX_ACTIVE_GPU_RIVERS;
  for (let i = 0; i < count; i++) {
    const { seg, rel0, rel1 } = selected[i];
    const r0 = i * 4;
    outBuffer[r0] = rel0.x;
    outBuffer[r0 + 1] = rel0.y;
    outBuffer[r0 + 2] = rel0.z;
    outBuffer[r0 + 3] = seg.width0Rad;

    const r1 = (W + i) * 4;
    outBuffer[r1] = rel1.x;
    outBuffer[r1 + 1] = rel1.y;
    outBuffer[r1 + 2] = rel1.z;
    outBuffer[r1 + 3] = seg.width1Rad;
  }

  return count;
}

/**
 * Packs frustum-culled visible analytical Coral Atolls into a MAX_ACTIVE_GPU_ATOLLS x 3 RGBA32F DataTexture:
 *   Row 0: (relPos.x, relPos.y, relPos.z, outerRadiusRad)
 *   Row 1: (rimWidthRad, lagoonDepthNorm, rimHeightNorm, peakHeightNorm)
 *   Row 2: (passAngle, seed, 0, 0)
 */
export function packVisibleAtollsToTexture(
  atolls: CoralAtoll[],
  camera: CameraViewState,
  radiusKm: number,
  projection: ProjectionMode,
  aspect: number,
  tanHalfFov: number,
  outBuffer: Float32Array,
): number {
  if (atolls.length === 0) return 0;

  const basis = buildTangentBasis(camera.focusLat, camera.focusLon);
  const h = Math.max(1e-6, camera.altitudeKm / radiusKm);

  let viewRadiusChord = 2.1;
  if (projection === 'globe') {
    const cornerTan = Math.hypot(aspect, 1) * tanHalfFov;
    const visibleAngle = Math.min(Math.PI, h * cornerTan * 1.45 + 0.02);
    if (h < 0.72) {
      viewRadiusChord = Math.min(2.1, visibleAngle * 1.38);
    }
  } else {
    const flatZoom = altitudeToFlatZoomRad(camera.altitudeKm, radiusKm);
    if (flatZoom < 0.85) {
      viewRadiusChord = Math.min(2.1, flatZoom * Math.hypot(aspect, 1) * 1.9 + 0.02);
    }
  }

  const visible: { at: CoralAtoll; rel: Vec3; dist: number }[] = [];
  for (let i = 0; i < atolls.length; i++) {
    const at = atolls[i];
    const rel = worldToRelLocal(at.position, basis);
    const dist = Math.hypot(rel.x, rel.y, rel.z);
    if (dist > viewRadiusChord + at.outerRadiusRad * 2.4) continue;
    visible.push({ at, rel, dist });
  }

  if (visible.length === 0) return 0;
  if (visible.length > MAX_ACTIVE_GPU_ATOLLS) {
    visible.sort((a, b) => a.dist - b.dist);
  }

  const count = Math.min(MAX_ACTIVE_GPU_ATOLLS, visible.length);
  const W = MAX_ACTIVE_GPU_ATOLLS;
  for (let i = 0; i < count; i++) {
    const { at, rel } = visible[i];
    const r0 = i * 4;
    outBuffer[r0] = rel.x;
    outBuffer[r0 + 1] = rel.y;
    outBuffer[r0 + 2] = rel.z;
    outBuffer[r0 + 3] = at.outerRadiusRad;

    const r1 = (W + i) * 4;
    outBuffer[r1] = at.rimWidthRad;
    outBuffer[r1 + 1] = at.lagoonDepthNorm;
    outBuffer[r1 + 2] = at.rimHeightNorm;
    outBuffer[r1 + 3] = at.hasCentralPeak ? at.peakHeightNorm : 0.0;

    const r2 = (W * 2 + i) * 4;
    outBuffer[r2] = at.passAngle;
    outBuffer[r2 + 1] = at.seed;
    outBuffer[r2 + 2] = 0;
    outBuffer[r2 + 3] = 0;
  }
  return count;
}

/**
 * Formats physical distances nicely across planetary (km) and sub-kilometer (m) scales.
 */
export function formatScaleDistance(km: number): string {
  if (km >= 100) return `${Math.round(km).toLocaleString()} km`;
  if (km >= 10) return `${km.toFixed(1)} km`;
  if (km >= 1) return `${km.toFixed(2)} km`;
  const meters = km * 1000;
  if (meters >= 10) return `${Math.round(meters)} m`;
  return `${meters.toFixed(1)} m`;
}

/**
 * Computes a clean round map scale bar width (in pixels) and label (e.g., "500 km", "2 km", "250 m").
 */
export function computeScaleBar(
  altitudeKm: number,
  radiusKm: number,
  projection: ProjectionMode,
  tanHalfFov: number,
  viewportHeightPx: number,
): { label: string; widthPx: number; metersPerPixel: number } {
  const pixelRad =
    projection === 'globe'
      ? ((altitudeKm / radiusKm) * 2 * tanHalfFov) / Math.max(1, viewportHeightPx)
      : (2 * altitudeToFlatZoomRad(altitudeKm, radiusKm)) / Math.max(1, viewportHeightPx);
  const kmPerPx = pixelRad * radiusKm;
  const targetKm = kmPerPx * 115;

  const niceStepsKm = [
    0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000,
  ];
  let chosen = niceStepsKm[0];
  for (let i = 0; i < niceStepsKm.length; i++) {
    if (niceStepsKm[i] <= targetKm * 1.35) {
      chosen = niceStepsKm[i];
    }
  }
  const widthPx = Math.max(38, Math.min(180, Math.round(chosen / Math.max(1e-9, kmPerPx))));
  return {
    label: formatScaleDistance(chosen),
    widthPx,
    metersPerPixel: kmPerPx * 1000,
  };
}

/**
 * Exact Float64 inverse of screenNdcToSurface: projects a unit-sphere point into viewport pixel coordinates.
 */
export function unitPosToScreenPx(
  unitPos: Vec3,
  camera: CameraViewState,
  radiusKm: number,
  projection: ProjectionMode,
  widthPx: number,
  heightPx: number,
  tanHalfFov: number,
): { visible: boolean; x: number; y: number } {
  const aspect = Math.max(0.2, widthPx / Math.max(1, heightPx));

  if (projection === 'flat2d') {
    const lat = Math.asin(Math.max(-1, Math.min(1, unitPos.y)));
    const lon = Math.atan2(unitPos.z, unitPos.x);
    const dLon = normalizeLon(lon - camera.focusLon);
    const dLat = lat - camera.focusLat;
    const flatZoomRad = altitudeToFlatZoomRad(camera.altitudeKm, radiusKm);
    const ndcX = dLon / Math.max(1e-9, aspect * flatZoomRad);
    const ndcY = dLat / Math.max(1e-9, flatZoomRad);
    return {
      visible: true,
      x: (ndcX * 0.5 + 0.5) * widthPx,
      y: (0.5 - ndcY * 0.5) * heightPx,
    };
  }

  const basis = buildTangentBasis(camera.focusLat, camera.focusLon);
  const rel = worldToRelLocal(unitPos, basis);
  const h = Math.max(1e-6, camera.altitudeKm / radiusKm);

  // Exact analytical sphere horizon check: dot(P_local, camera - P_local) >= 0 <=> rel.z >= -h / (1 + h)
  const horizonZ = -h / (1.0 + h);
  if (rel.z < horizonZ - 1e-4) {
    return { visible: false, x: -9999, y: -9999 };
  }

  const dz = rel.z - h;
  if (dz >= -1e-9) {
    return { visible: false, x: -9999, y: -9999 };
  }

  const ndcX = (rel.x / -dz) / (aspect * tanHalfFov);
  const ndcY = (rel.y / -dz) / tanHalfFov;
  return {
    visible: true,
    x: (ndcX * 0.5 + 0.5) * widthPx,
    y: (0.5 - ndcY * 0.5) * heightPx,
  };
}

/**
 * Exact spherical polygon area in km^2 using the Oosterom-Strackee signed solid angle triangle fan.
 * Accurate across all scales (from 100 m^2 ponds to 100M km^2 supercontinents) and concave shapes!
 */
export function sphericalPolygonAreaKm2(points: Vec3[], radiusKm: number): number {
  const n = points.length;
  if (n < 3) return 0;

  const v0 = points[0];
  let totalOmega = 0;

  for (let i = 1; i < n - 1; i++) {
    const a = v0;
    const b = points[i];
    const c = points[i + 1];

    // Relative edge vectors avoid catastrophic cancellation on tiny sub-km polygons
    const ux = b.x - a.x;
    const uy = b.y - a.y;
    const uz = b.z - a.z;
    const vx = c.x - a.x;
    const vy = c.y - a.y;
    const vz = c.z - a.z;

    const ucvx = uy * vz - uz * vy;
    const ucvy = uz * vx - ux * vz;
    const ucvz = ux * vy - uy * vx;

    const num = a.x * ucvx + a.y * ucvy + a.z * ucvz;
    const ab = a.x * b.x + a.y * b.y + a.z * b.z;
    const bc = b.x * c.x + b.y * c.y + b.z * c.z;
    const ca = c.x * a.x + c.y * a.y + c.z * a.z;
    const denom = 1.0 + ab + bc + ca;

    totalOmega += 2.0 * Math.atan2(num, denom);
  }

  const absOmega = Math.min(Math.PI * 4, Math.abs(totalOmega));
  return absOmega * radiusKm * radiusKm;
}

/**
 * Formats physical surface areas cleanly across m^2, hectares, km^2, and M km^2.
 */
export function formatScaleArea(km2: number): string {
  if (km2 >= 1_000_000) return `${(km2 / 1_000_000).toFixed(2)}M km²`;
  if (km2 >= 10_000) return `${Math.round(km2).toLocaleString()} km²`;
  if (km2 >= 100) return `${km2.toFixed(1)} km²`;
  if (km2 >= 1) return `${km2.toFixed(2)} km²`;
  const hectares = km2 * 100;
  if (hectares >= 1) return `${hectares.toFixed(1)} ha`;
  const m2 = km2 * 1_000_000;
  return `${Math.round(m2).toLocaleString()} m²`;
}

/**
 * Deterministic tangent frame for a spherical polygon centered at unit vector `center`.
 * MUST match GLSL `buildPolyFrame(vec3 C)` identically!
 */
export function buildPolyTangentFrame(center: Vec3): { east: Vec3; north: Vec3 } {
  const horiz = Math.hypot(center.x, center.z);
  let east: Vec3;
  if (horiz > 1e-4) {
    east = { x: -center.z / horiz, y: 0, z: center.x / horiz };
  } else {
    east = { x: 1, y: 0, z: 0 };
  }
  // north = east x center
  const nx = east.y * center.z - east.z * center.y;
  const ny = east.z * center.x - east.x * center.z;
  const nz = east.x * center.y - east.y * center.x;
  const nLen = Math.hypot(nx, ny, nz) || 1;
  return {
    east,
    north: { x: nx / nLen, y: ny / nLen, z: nz / nLen },
  };
}

/**
 * Computes unit-sphere centroid and maximum chord bounding radius for a polygon.
 */
export function computePolygonMeta(points: Vec3[]): { center: Vec3; boundRad: number } {
  if (points.length === 0) {
    return { center: { x: 1, y: 0, z: 0 }, boundRad: 0.01 };
  }
  let sx = 0;
  let sy = 0;
  let sz = 0;
  for (let i = 0; i < points.length; i++) {
    sx += points[i].x;
    sy += points[i].y;
    sz += points[i].z;
  }
  const len = Math.hypot(sx, sy, sz);
  const center: Vec3 =
    len > 1e-9
      ? { x: sx / len, y: sy / len, z: sz / len }
      : { ...points[0] };

  let maxChord = 0;
  for (let i = 0; i < points.length; i++) {
    const d = Math.hypot(
      points[i].x - center.x,
      points[i].y - center.y,
      points[i].z - center.z,
    );
    if (d > maxChord) maxChord = d;
  }
  return { center, boundRad: Math.max(1e-7, maxChord) };
}

function pointSegDistSq3D(p: Vec3, a: Vec3, b: Vec3): number {
  const abx = b.x - a.x;
  const aby = b.y - a.y;
  const abz = b.z - a.z;
  const abLenSq = abx * abx + aby * aby + abz * abz;
  let t = 0;
  if (abLenSq > 1e-18) {
    t = Math.max(
      0,
      Math.min(1, ((p.x - a.x) * abx + (p.y - a.y) * aby + (p.z - a.z) * abz) / abLenSq),
    );
  }
  const dx = a.x + abx * t - p.x;
  const dy = a.y + aby * t - p.y;
  const dz = a.z + abz * t - p.z;
  return dx * dx + dy * dy + dz * dz;
}

function dpSimplifyOpen(pts: Vec3[], epsSq: number): Vec3[] {
  if (pts.length <= 2) return pts;
  let maxD2 = -1;
  let splitIdx = 0;
  const first = pts[0];
  const last = pts[pts.length - 1];
  for (let i = 1; i < pts.length - 1; i++) {
    const d2 = pointSegDistSq3D(pts[i], first, last);
    if (d2 > maxD2) {
      maxD2 = d2;
      splitIdx = i;
    }
  }
  if (maxD2 > epsSq && splitIdx > 0) {
    const left = dpSimplifyOpen(pts.slice(0, splitIdx + 1), epsSq);
    const right = dpSimplifyOpen(pts.slice(splitIdx), epsSq);
    return [...left.slice(0, -1), ...right];
  }
  return [first, last];
}

/**
 * Adaptively simplifies a closed freehand spherical polygon to at most `maxVerts` vertices
 * while preserving bays, peninsulas, and sharp corners!
 */
export function simplifySphericalPolygon(
  points: Vec3[],
  maxVerts = MAX_GPU_POLY_VERTS,
): Vec3[] {
  if (points.length <= 3) return points.map((p) => ({ ...p }));

  // Remove near-duplicate consecutive samples first
  const { boundRad } = computePolygonMeta(points);
  const minStep = boundRad * 0.008;
  const cleaned: Vec3[] = [points[0]];
  for (let i = 1; i < points.length; i++) {
    const prev = cleaned[cleaned.length - 1];
    const p = points[i];
    if (Math.hypot(p.x - prev.x, p.y - prev.y, p.z - prev.z) >= minStep) {
      cleaned.push(p);
    }
  }
  if (cleaned.length > 3) {
    const first = cleaned[0];
    const last = cleaned[cleaned.length - 1];
    if (Math.hypot(last.x - first.x, last.y - first.y, last.z - first.z) < minStep) {
      cleaned.pop();
    }
  }
  if (cleaned.length <= maxVerts) return cleaned;

  // Binary search Douglas-Peucker epsilon so closed contour lands cleanly <= maxVerts
  const closed = [...cleaned, cleaned[0]];
  let lo = 0;
  let hi = boundRad * 0.4;
  let best = cleaned;

  for (let iter = 0; iter < 14; iter++) {
    const mid = (lo + hi) * 0.5;
    const simp = dpSimplifyOpen(closed, mid * mid);
    const openSimp = simp.length > 1 ? simp.slice(0, -1) : simp;
    if (openSimp.length <= maxVerts) {
      best = openSimp;
      hi = mid;
    } else {
      lo = mid;
    }
  }

  if (best.length > maxVerts) {
    const stride = best.length / maxVerts;
    const out: Vec3[] = [];
    for (let i = 0; i < maxVerts; i++) {
      out.push(best[Math.floor(i * stride)]);
    }
    return out;
  }
  return best.length >= 3 ? best : cleaned.slice(0, 3);
}

const POLY_KIND_TO_MODE: Partial<Record<EditOpKind, number>> = {
  poly_land: 1,
  poly_sea: 2,
  poly_mountain: 3,
  poly_flatten: 4,
};

/**
 * Packs up to MAX_ACTIVE_GPU_POLYS (16) frustum-culled analytical polygon landmass edits
 * into TWO flat NearestFilter RGBA32F textures so the fragment shader runs a SINGLE
 * zero-nesting flat edge loop (instant compilation on Windows ANGLE/D3D11/FXC!).
 *
 * Header texture (`16 x 3` RGBA32F):
 *   Row 0: (centerRelWorld.x, centerRelWorld.y, centerRelWorld.z, boundRad)
 *   Row 1: (centerUnit.x, centerUnit.y, centerUnit.z, modeCode)
 *   Row 2: (strength, edgeSoftRad, roughness, targetNorm)
 *
 * Edge texture (`192 x 2` RGBA32F):
 *   Row 0: (ax, ay, bx, by) — exact 2D edge endpoints in polygon's tangent plane
 *   Row 1: (polyIdxFloat, isFirstEdge, isLastEdge, 0)
 */
export function packVisiblePolygonsToTexture(
  edits: TerrainEditOp[],
  camera: CameraViewState,
  radiusKm: number,
  projection: ProjectionMode,
  aspect: number,
  tanHalfFov: number,
  outHeaderBuf: Float32Array,
  outEdgeBuf: Float32Array,
): { polyCount: number; edgeCount: number } {
  const basis = buildTangentBasis(camera.focusLat, camera.focusLon);

  let viewRadiusChord = 2.1;
  let maxGlobeViewAngle = Math.PI;
  if (projection === 'globe') {
    const h = Math.max(1e-6, camera.altitudeKm / radiusKm);
    const horizonAngle = Math.acos(1.0 / (1.0 + h));
    const cornerTan = Math.hypot(aspect, 1) * tanHalfFov;
    const coneAngle = h * cornerTan * 1.45 + 0.04;
    // Exact front-hemisphere horizon culling + generous limb margin so continents never pop!
    maxGlobeViewAngle = Math.min(Math.PI, Math.min(horizonAngle, coneAngle) + 0.09);
  } else {
    const flatZoom = altitudeToFlatZoomRad(camera.altitudeKm, radiusKm);
    if (flatZoom < 0.85) {
      viewRadiusChord = Math.min(2.1, flatZoom * Math.hypot(aspect, 1) * 1.9 + 0.03);
    }
  }

  const visible: { op: TerrainEditOp; origIdx: number; boundRad: number; vLen: number }[] = [];
  let totalVisibleEdges = 0;
  for (let i = 0; i < edits.length; i++) {
    const op = edits[i];
    if (!isPolygonEditKind(op.kind) || !op.polygon || op.polygon.length < 3) continue;
    const vLen = Math.min(MAX_GPU_POLY_VERTS, op.polygon.length);
    if (vLen < 3) continue;
    const center = op.polyCenter ?? op.p0;
    const boundRad = Math.max(1e-7, op.polyBoundRad ?? op.radiusRad);
    const edgeSoft = op.edgeSoftnessRad ?? Math.max(1e-7, boundRad * 0.10);

    let isVisible = false;
    if (projection === 'globe') {
      const dotUp = Math.max(
        -1,
        Math.min(1, center.x * basis.up.x + center.y * basis.up.y + center.z * basis.up.z),
      );
      const centerAngle = Math.acos(dotUp);
      isVisible = centerAngle <= maxGlobeViewAngle + boundRad + edgeSoft * 3.0;
    } else {
      const dist = Math.hypot(
        center.x - basis.up.x,
        center.y - basis.up.y,
        center.z - basis.up.z,
      );
      isVisible = dist <= viewRadiusChord + boundRad + edgeSoft * 3.0;
    }

    if (isVisible) {
      visible.push({ op, origIdx: i, boundRad, vLen });
      totalVisibleEdges += vLen;
    }
  }

  // Keep ALL visible polygons when within budget (up to 128 polys / 2,048 edges on the visible hemisphere!).
  // Only if overflowing, prioritize largest angular features first (so major continents & central fills
  // are never evicted by tiny sub-pixel islets), then restore chronological order for exact layering!
  let chosen: TerrainEditOp[];
  if (visible.length <= MAX_ACTIVE_GPU_POLYS && totalVisibleEdges <= MAX_GPU_POLY_EDGES) {
    chosen = visible.map((v) => v.op);
  } else {
    const bySize = [...visible].sort(
      (a, b) => b.boundRad - a.boundRad || b.origIdx - a.origIdx,
    );
    const picked: typeof visible = [];
    let edgesUsed = 0;
    for (let i = 0; i < bySize.length; i++) {
      if (picked.length >= MAX_ACTIVE_GPU_POLYS) break;
      const item = bySize[i];
      if (edgesUsed + item.vLen > MAX_GPU_POLY_EDGES) continue;
      picked.push(item);
      edgesUsed += item.vLen;
    }
    picked.sort((a, b) => a.origIdx - b.origIdx);
    chosen = picked.map((v) => v.op);
  }

  const polyCount = chosen.length;
  let edgeCursor = 0;

  for (let pIdx = 0; pIdx < polyCount; pIdx++) {
    const op = chosen[pIdx];
    const verts = op.polygon!;
    const vCount = Math.min(MAX_GPU_POLY_VERTS, verts.length);
    const meta =
      op.polyCenter && op.polyBoundRad
        ? { center: op.polyCenter, boundRad: op.polyBoundRad }
        : computePolygonMeta(verts);
    const center = meta.center;
    const boundRad = Math.max(1e-7, meta.boundRad);
    const invRad = 1.0 / boundRad;
    const edgeSoft = Math.max(1e-7, op.edgeSoftnessRad ?? boundRad * 0.10);
    const frame = buildPolyTangentFrame(center);
    const seedPacked = ((op.seed % 97) + 97) % 97;

    // Header Row 0: centerRelWorld + boundRad
    const h0 = (0 * MAX_ACTIVE_GPU_POLYS + pIdx) * 4;
    outHeaderBuf[h0 + 0] = center.x - basis.up.x;
    outHeaderBuf[h0 + 1] = center.y - basis.up.y;
    outHeaderBuf[h0 + 2] = center.z - basis.up.z;
    outHeaderBuf[h0 + 3] = boundRad;

    // Header Row 1: centerUnit + modeCode
    const h1 = (1 * MAX_ACTIVE_GPU_POLYS + pIdx) * 4;
    outHeaderBuf[h1 + 0] = center.x;
    outHeaderBuf[h1 + 1] = center.y;
    outHeaderBuf[h1 + 2] = center.z;
    outHeaderBuf[h1 + 3] = POLY_KIND_TO_MODE[op.kind] ?? 1;

    // Header Row 2: strength, edgeSoftRad, roughness, targetNorm
    const h2 = (2 * MAX_ACTIVE_GPU_POLYS + pIdx) * 4;
    outHeaderBuf[h2 + 0] = op.strength;
    outHeaderBuf[h2 + 1] = edgeSoft;
    outHeaderBuf[h2 + 2] = op.roughness;
    outHeaderBuf[h2 + 3] = op.kind === 'poly_flatten' ? op.strength : 0;

    // Project vertices into unit-radius normalized tangent plane [-1, 1] for full Float32 precision at any scale!
    const vx = new Float32Array(vCount);
    const vy = new Float32Array(vCount);
    for (let v = 0; v < vCount; v++) {
      const pt = verts[v];
      const dx = pt.x - center.x;
      const dy = pt.y - center.y;
      const dz = pt.z - center.z;
      vx[v] = (dx * frame.east.x + dy * frame.east.y + dz * frame.east.z) * invRad;
      vy[v] = (dx * frame.north.x + dy * frame.north.y + dz * frame.north.z) * invRad;
    }

    // Emit flat edge segments sequentially
    for (let v = 0; v < vCount; v++) {
      const next = (v + 1) % vCount;
      const e0 = (0 * MAX_GPU_POLY_EDGES + edgeCursor) * 4;
      outEdgeBuf[e0 + 0] = vx[v];
      outEdgeBuf[e0 + 1] = vy[v];
      outEdgeBuf[e0 + 2] = vx[next];
      outEdgeBuf[e0 + 3] = vy[next];

      const e1 = (1 * MAX_GPU_POLY_EDGES + edgeCursor) * 4;
      outEdgeBuf[e1 + 0] = pIdx;
      outEdgeBuf[e1 + 1] = v === 0 ? vCount : 0;
      outEdgeBuf[e1 + 2] = v === vCount - 1 ? 1 : 0;
      outEdgeBuf[e1 + 3] = seedPacked;

      edgeCursor++;
    }
  }

  return { polyCount, edgeCount: edgeCursor };
}

const CITY_TIER_TO_CODE: Record<SettlementTier, number> = {
  hamlet: 1,
  town: 2,
  city: 3,
  metropolis: 4,
  capital: 5,
};

const ERA_TO_CODE: Record<CivilizationEra, number> = {
  ancient: 0,
  sail: 1,
  industrial: 2,
  modern: 3,
};

/**
 * Packs up to MAX_ACTIVE_GPU_CITIES (32) frustum-culled settlements into a compact
 * 32 x 3 RGBA32F DataTexture in Float64-recentered world delta coordinates for
 * razor-sharp GPU procedural urban footprints, street grids, farmland, and port piers!
 *
 *   Row 0: (posRelWorld.x, posRelWorld.y, posRelWorld.z, urbanRadiusRad)
 *   Row 1: (harborRelWorld.x, harborRelWorld.y, harborRelWorld.z, isPortFloat)
 *   Row 2: (tierCode, seedAngleRad, eraCode, densityFactor)
 */
export function packVisibleCitiesToTexture(
  settlements: Settlement[],
  era: CivilizationEra,
  camera: CameraViewState,
  radiusKm: number,
  projection: ProjectionMode,
  aspect: number,
  tanHalfFov: number,
  outBuf: Float32Array,
): number {
  if (settlements.length === 0) return 0;

  // Urban footprints only appear once zoomed below ~1,200 km altitude
  if (camera.altitudeKm > 1200) return 0;

  const basis = buildTangentBasis(camera.focusLat, camera.focusLon);

  let viewRadiusChord = 2.1;
  if (projection === 'globe') {
    const h = camera.altitudeKm / radiusKm;
    const cornerTan = Math.hypot(aspect, 1) * tanHalfFov;
    const visibleAngle = Math.min(Math.PI, h * cornerTan * 1.45 + 0.02);
    if (h < 0.72) {
      viewRadiusChord = Math.min(2.1, visibleAngle * 1.42);
    }
  } else {
    const flatZoom = altitudeToFlatZoomRad(camera.altitudeKm, radiusKm);
    if (flatZoom < 0.85) {
      viewRadiusChord = Math.min(2.1, flatZoom * Math.hypot(aspect, 1) * 1.9 + 0.02);
    }
  }

  const visible: { s: Settlement; dist: number; rad: number }[] = [];
  for (let i = 0; i < settlements.length; i++) {
    const s = settlements[i];
    const rad = Math.max(0.00004, s.urbanRadiusKm / Math.max(1000, radiusKm));
    const dist = Math.hypot(
      s.position.x - basis.up.x,
      s.position.y - basis.up.y,
      s.position.z - basis.up.z,
    );
    if (dist <= viewRadiusChord + rad * 3.5) {
      visible.push({ s, dist, rad });
    }
  }

  if (visible.length === 0) return 0;

  // Prioritize closest / largest settlements when more than 32 are in view
  visible.sort((a, b) => a.dist - b.dist);
  const count = Math.min(MAX_ACTIVE_GPU_CITIES, visible.length);
  const eraCode = ERA_TO_CODE[era] ?? 1;

  for (let i = 0; i < count; i++) {
    const { s, rad } = visible[i];
    const r0 = (0 * MAX_ACTIVE_GPU_CITIES + i) * 4;
    outBuf[r0 + 0] = s.position.x - basis.up.x;
    outBuf[r0 + 1] = s.position.y - basis.up.y;
    outBuf[r0 + 2] = s.position.z - basis.up.z;
    outBuf[r0 + 3] = rad;

    const hp = s.isPort && s.harborPos ? s.harborPos : s.position;
    const r1 = (1 * MAX_ACTIVE_GPU_CITIES + i) * 4;
    outBuf[r1 + 0] = hp.x - basis.up.x;
    outBuf[r1 + 1] = hp.y - basis.up.y;
    outBuf[r1 + 2] = hp.z - basis.up.z;
    outBuf[r1 + 3] = s.isPort && s.harborPos ? 1.0 : 0.0;

    const r2 = (2 * MAX_ACTIVE_GPU_CITIES + i) * 4;
    outBuf[r2 + 0] = CITY_TIER_TO_CODE[s.tier] ?? 2;
    outBuf[r2 + 1] = ((s.seed % 360) * Math.PI) / 180;
    outBuf[r2 + 2] = eraCode;
    outBuf[r2 + 3] = Math.min(1.0, Math.max(0.25, s.habitability * 0.75 + 0.35));
  }

  return count;
}
