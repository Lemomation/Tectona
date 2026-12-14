import type { HabitabilityField } from './civilization';
import {
  altitudeToFlatZoomRad,
  buildTangentBasis,
  unitPosToScreenPx,
} from './mathSphere';
import type { TectonicField } from './tectonics';
import type {
  CameraViewState,
  MapStylePreset,
  OverlayToggles,
  PlanetConfig,
  ProjectionMode,
  TerrainEditOp,
} from '../types/planet';

const PI = Math.PI;
const TWO_PI = Math.PI * 2;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function mix(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function sampleFieldBilinear(
  data: Float32Array,
  w: number,
  h: number,
  u: number,
  v: number,
  channel: number,
): number {
  const fx = (((u * w - 0.5) % w) + w) % w;
  const fy = clamp(v * h - 0.5, 0, h - 1.0001);
  const x0 = Math.floor(fx);
  const y0 = Math.floor(fy);
  const x1 = (x0 + 1) % w;
  const y1 = Math.min(h - 1, y0 + 1);
  const tx = fx - x0;
  const ty = fy - y0;

  const v00 = data[(y0 * w + x0) * 4 + channel];
  const v10 = data[(y0 * w + x1) * 4 + channel];
  const v01 = data[(y1 * w + x0) * 4 + channel];
  const v11 = data[(y1 * w + x1) * 4 + channel];
  return mix(mix(v00, v10, tx), mix(v01, v11, tx), ty);
}

function computeBiomeRgb(
  elevKm: number,
  tempC: number,
  precipMm: number,
  maxReliefKm: number,
  style: MapStylePreset,
  out: [number, number, number],
): void {
  if (style === 'blueprint') {
    if (elevKm < 0) {
      const d = clamp(-elevKm / (maxReliefKm * 0.65), 0, 1);
      out[0] = mix(0.08, 0.03, d);
      out[1] = mix(0.24, 0.10, d);
      out[2] = mix(0.42, 0.22, d);
    } else {
      const h = clamp(elevKm / (maxReliefKm * 0.72), 0, 1);
      out[0] = mix(0.11, 0.34, h);
      out[1] = mix(0.32, 0.68, h);
      out[2] = mix(0.54, 0.88, h);
    }
    return;
  }

  if (elevKm < 0) {
    const depth = clamp(-elevKm / (maxReliefKm * 0.62), 0, 1);
    const shelf = 1 - smoothstep(0, 0.14, depth);
    if (style === 'medieval') {
      out[0] = mix(0.58, 0.44, depth) + shelf * 0.06;
      out[1] = mix(0.54, 0.43, depth) + shelf * 0.05;
      out[2] = mix(0.44, 0.36, depth) + shelf * 0.04;
      return;
    }
    if (style === 'flat') {
      out[0] = mix(0.34, 0.17, depth);
      out[1] = mix(0.66, 0.41, depth);
      out[2] = mix(0.82, 0.64, depth);
      return;
    }
    // Deep ocean -> shelf turquoise
    out[0] = mix(0.06, 0.02, depth) + shelf * 0.11;
    out[1] = mix(0.24, 0.08, depth) + shelf * 0.24;
    out[2] = mix(0.42, 0.19, depth) + shelf * 0.20;

    // Polar sea ice
    if (tempC < -6) {
      const ice = smoothstep(-6, -15, tempC);
      out[0] = mix(out[0], 0.82, ice);
      out[1] = mix(out[1], 0.89, ice);
      out[2] = mix(out[2], 0.94, ice);
    }
    return;
  }

  // Land biome palette
  const snow = smoothstep(2.5, -5.5, tempC);
  const dry = 1 - smoothstep(180, 920, precipMm);
  const lush = smoothstep(550, 1800, precipMm) * smoothstep(2, 18, tempC);
  const alpine = smoothstep(2.2, 4.8, elevKm);

  // Base grassland / forest
  let r = mix(0.30, 0.15, lush);
  let g = mix(0.48, 0.37, lush);
  let b = mix(0.22, 0.17, lush);

  // Arid desert / steppe
  const desertR = tempC > 12 ? 0.76 : 0.62;
  const desertG = tempC > 12 ? 0.66 : 0.56;
  const desertB = tempC > 12 ? 0.46 : 0.43;
  r = mix(r, desertR, dry);
  g = mix(g, desertG, dry);
  b = mix(b, desertB, dry);

  // Cold boreal / tundra tint
  const tundra = smoothstep(6, -2, tempC) * (1 - snow);
  r = mix(r, 0.42, tundra * 0.65);
  g = mix(g, 0.45, tundra * 0.65);
  b = mix(b, 0.36, tundra * 0.65);

  // Exposed alpine rock
  r = mix(r, 0.46, alpine * 0.75);
  g = mix(g, 0.44, alpine * 0.75);
  b = mix(b, 0.41, alpine * 0.75);

  // Snow & glaciers
  r = mix(r, 0.91, snow);
  g = mix(g, 0.94, snow);
  b = mix(b, 0.97, snow);

  if (style === 'medieval') {
    const luma = r * 0.3 + g * 0.55 + b * 0.15;
    r = mix(0.75, 0.54, alpine) * (0.76 + luma * 0.32);
    g = mix(0.67, 0.45, alpine) * (0.74 + luma * 0.30);
    b = mix(0.49, 0.33, alpine) * (0.72 + luma * 0.28);
  } else if (style === 'flat') {
    r = mix(r, 0.74, 0.18);
    g = mix(g, 0.76, 0.18);
    b = mix(b, 0.68, 0.18);
  }

  out[0] = clamp(r, 0, 1);
  out[1] = clamp(g, 0, 1);
  out[2] = clamp(b, 0, 1);
}

function computeAtlasRgb(
  elevKm: number,
  maxReliefKm: number,
  out: [number, number, number],
): void {
  if (elevKm < 0) {
    const d = clamp(-elevKm / (maxReliefKm * 0.65), 0, 1);
    out[0] = mix(0.32, 0.05, d);
    out[1] = mix(0.62, 0.16, d);
    out[2] = mix(0.78, 0.36, d);
    return;
  }
  const h = clamp(elevKm / (maxReliefKm * 0.72), 0, 1);
  if (h < 0.25) {
    const t = h / 0.25;
    out[0] = mix(0.24, 0.54, t);
    out[1] = mix(0.56, 0.68, t);
    out[2] = mix(0.28, 0.34, t);
  } else if (h < 0.55) {
    const t = (h - 0.25) / 0.3;
    out[0] = mix(0.54, 0.76, t);
    out[1] = mix(0.68, 0.54, t);
    out[2] = mix(0.34, 0.28, t);
  } else if (h < 0.82) {
    const t = (h - 0.55) / 0.27;
    out[0] = mix(0.76, 0.54, t);
    out[1] = mix(0.54, 0.38, t);
    out[2] = mix(0.28, 0.30, t);
  } else {
    const t = (h - 0.82) / 0.18;
    out[0] = mix(0.54, 0.94, t);
    out[1] = mix(0.38, 0.95, t);
    out[2] = mix(0.30, 0.97, t);
  }
}

function computeHabitabilityRgb(
  hab: number,
  harbor: number,
  out: [number, number, number],
): void {
  const t1 = smoothstep(0.02, 0.28, hab);
  const t2 = smoothstep(0.28, 0.58, hab);
  const t3 = smoothstep(0.58, 0.90, hab);
  let r = mix(0.09, 0.49, t1);
  let g = mix(0.12, 0.39, t1);
  let b = mix(0.17, 0.25, t1);
  r = mix(r, 0.32, t2);
  g = mix(g, 0.56, t2);
  b = mix(b, 0.34, t2);
  r = mix(r, 0.11, t3);
  g = mix(g, 0.78, t3);
  b = mix(b, 0.62, t3);
  const glow = smoothstep(0.52, 0.90, harbor) * smoothstep(0.25, 0.60, hab) * 0.35;
  out[0] = mix(r, 0.22, glow);
  out[1] = mix(g, 0.92, glow);
  out[2] = mix(b, 0.96, glow);
}

function evalEditsFallback(
  ux: number,
  uy: number,
  uz: number,
  baseElev: number,
  edits: TerrainEditOp[],
): number {
  let e = baseElev;
  for (let i = 0; i < edits.length; i++) {
    const op = edits[i];
    if (op.radiusRad <= 0) continue;
    const dx = ux - op.p0.x;
    const dy = uy - op.p0.y;
    const dz = uz - op.p0.z;
    const d2 = dx * dx + dy * dy + dz * dz;
    const r = op.radiusRad;
    if (d2 >= r * r) continue;
    if (op.kind === 'atoll' && op.atoll) {
      const at = op.atoll;
      const dist = Math.sqrt(d2);
      const outerMask = 1 - smoothstep(at.outerRadiusRad * 1.05, at.outerRadiusRad * 1.65, dist);
      if (outerMask > 0.01) {
        const rimDist = Math.abs(dist - at.outerRadiusRad);
        const rimGauss = Math.exp(-Math.pow(rimDist / Math.max(1e-5, at.rimWidthRad), 2));
        let atollElev = -at.lagoonDepthNorm + rimGauss * (at.rimHeightNorm + at.lagoonDepthNorm);
        if (at.hasCentralPeak && dist < at.outerRadiusRad * 0.52) {
          const cone = Math.exp(-Math.pow(dist / (at.outerRadiusRad * 0.24), 2));
          atollElev = Math.max(atollElev, -at.lagoonDepthNorm + at.peakHeightNorm * cone);
        }
        e = mix(e, atollElev, outerMask);
      }
      continue;
    }
    const t = 1 - Math.sqrt(d2) / r;
    const w = t * t * (3 - 2 * t);
    if (op.kind === 'flatten' || op.kind === 'poly_flatten') {
      e = mix(e, op.strength, w * 0.85);
    } else if (op.kind === 'lower' || op.kind === 'river' || op.kind === 'poly_sea') {
      e -= Math.abs(op.strength) * w;
    } else if (op.kind === 'crater') {
      const rn = 1 - t;
      const bowl = rn < 0.72 ? -0.85 * (1 - (rn / 0.72) ** 2) : 0.35 * Math.sin(((rn - 0.72) / 0.28) * PI);
      e += Math.abs(op.strength) * bowl;
    } else {
      e += op.strength * w;
    }
  }
  return e;
}

export interface SoftwareRenderParams {
  config: PlanetConfig;
  tectonicField: TectonicField;
  habitabilityField: HabitabilityField | null;
  edits: TerrainEditOp[];
  cam: CameraViewState;
  projection: ProjectionMode;
  overlays: OverlayToggles;
  mapStyle: MapStylePreset;
  tanHalfFov: number;
  heightmapOnly?: boolean;
}

/**
 * Zero-WebGL Canvas 2D software renderer fallback used automatically when the
 * browser's GPU / WebGL subsystem is disabled (`GL_VENDOR = Disabled`).
 * Uses the exact same camera basis & projection equations as the GPU shaders so
 * every interactive tool, probe, settlement, road, and shipping lane aligns 1:1.
 */
export class SoftwarePlanetRenderer {
  private readonly displayCanvas: HTMLCanvasElement;
  private readonly displayCtx: CanvasRenderingContext2D | null;
  private readonly bufferCanvas: HTMLCanvasElement;
  private readonly bufferCtx: CanvasRenderingContext2D | null;
  private imageData: ImageData | null = null;
  private bufW = 0;
  private bufH = 0;

  constructor(canvas: HTMLCanvasElement) {
    this.displayCanvas = canvas;
    this.displayCtx = canvas.getContext('2d', { alpha: false });
    this.bufferCanvas = document.createElement('canvas');
    this.bufferCtx = this.bufferCanvas.getContext('2d');
  }

  public setSize(cssW: number, cssH: number): void {
    const w = Math.max(1, Math.round(cssW));
    const h = Math.max(1, Math.round(cssH));
    if (this.displayCanvas.width !== w || this.displayCanvas.height !== h) {
      this.displayCanvas.width = w;
      this.displayCanvas.height = h;
    }
  }

  public render(params: SoftwareRenderParams, maxResolution = 560): void {
    const dCtx = this.displayCtx;
    const bCtx = this.bufferCtx;
    if (!dCtx || !bCtx) return;

    const dispW = this.displayCanvas.width || 1;
    const dispH = this.displayCanvas.height || 1;
    const scale = Math.min(1, maxResolution / Math.max(dispW, dispH));
    const rw = Math.max(2, Math.round(dispW * scale));
    const rh = Math.max(2, Math.round(dispH * scale));

    if (rw !== this.bufW || rh !== this.bufH || !this.imageData) {
      this.bufW = rw;
      this.bufH = rh;
      this.bufferCanvas.width = rw;
      this.bufferCanvas.height = rh;
      this.imageData = bCtx.createImageData(rw, rh);
    }

    const pixels = this.imageData.data;
    const {
      config,
      tectonicField,
      habitabilityField,
      edits,
      cam,
      projection,
      overlays,
      mapStyle,
      tanHalfFov,
      heightmapOnly,
    } = params;

    const fieldW = tectonicField.width;
    const fieldH = tectonicField.height;
    const rgba = tectonicField.rgbaData;
    const maxRelief = tectonicField.maxReliefKm;
    const seaShiftNorm = config.climate.seaLevelOffsetKm / Math.max(1, maxRelief);
    const tiltFactor = 1 + (config.climate.axialTiltDeg - 23.4) * 0.004;
    const solarFlux = config.climate.solarFlux;
    const greenhouse = config.climate.greenhouse;
    const moisture = config.climate.moisture;

    const aspect = rw / rh;
    const basis = buildTangentBasis(cam.focusLat, cam.focusLon);
    const altNorm = Math.max(1e-6, cam.altitudeKm / config.radiusKm);
    const flatZoomRad = altitudeToFlatZoomRad(cam.altitudeKm, config.radiusKm);

    const hasHab = Boolean(overlays.habitability && habitabilityField);
    const hasEdits = edits.length > 0;
    const rgb: [number, number, number] = [0, 0, 0];
    const tmpRgb: [number, number, number] = [0, 0, 0];

    const bgR = mapStyle === 'medieval' ? 16 : mapStyle === 'blueprint' ? 5 : 7;
    const bgG = mapStyle === 'medieval' ? 13 : mapStyle === 'blueprint' ? 10 : 10;
    const bgB = mapStyle === 'medieval' ? 10 : mapStyle === 'blueprint' ? 19 : 16;

    const invW = 1 / rw;
    const invH = 1 / rh;

    for (let py = 0; py < rh; py++) {
      const ndcY = 1 - (py + 0.5) * invH * 2;
      for (let px = 0; px < rw; px++) {
        const ndcX = (px + 0.5) * invW * 2 - 1;
        const outIdx = (py * rw + px) * 4;

        let ux = 0;
        let uy = 0;
        let uz = 0;
        let eqU = 0;
        let eqV = 0;
        let limb = 1;

        if (projection === 'globe') {
          const dx = ndcX * aspect * tanHalfFov;
          const dy = ndcY * tanHalfFov;
          const dz = -1;
          const invLen = 1 / Math.hypot(dx, dy, dz);
          const Dx = dx * invLen;
          const Dy = dy * invLen;
          const Dz = dz * invLen;
          const b = -Dz * (1 + altNorm);
          const c = altNorm * (2 + altNorm);
          const disc = b * b - c;
          if (disc < 0) {
            const missDist = Math.sqrt(Math.max(1, 1 + c - b * b));
            const atmo = Math.exp(-(missDist - 1) / 0.028) * 0.48;
            pixels[outIdx] = clamp(Math.round(bgR + 55 * atmo), 0, 255);
            pixels[outIdx + 1] = clamp(Math.round(bgG + 165 * atmo), 0, 255);
            pixels[outIdx + 2] = clamp(Math.round(bgB + 235 * atmo), 0, 255);
            pixels[outIdx + 3] = 255;
            continue;
          }
          const t = c / (b + Math.sqrt(disc));
          const rx = t * Dx;
          const ry = t * Dy;
          const rz = altNorm + t * Dz;
          const wx = basis.east.x * rx + basis.north.x * ry + basis.up.x * rz;
          const wy = basis.east.y * rx + basis.north.y * ry + basis.up.y * rz;
          const wz = basis.east.z * rx + basis.north.z * ry + basis.up.z * rz;
          const pRawX = basis.up.x + wx;
          const pRawY = basis.up.y + wy;
          const pRawZ = basis.up.z + wz;
          const pLen = 1 / (Math.hypot(pRawX, pRawY, pRawZ) || 1);
          ux = pRawX * pLen;
          uy = pRawY * pLen;
          uz = pRawZ * pLen;
          const lat = Math.asin(clamp(uy, -1, 1));
          const lon = Math.atan2(uz, ux);
          eqU = ((lon / TWO_PI + 0.5) % 1 + 1) % 1;
          eqV = clamp(0.5 - lat / PI, 0.0005, 0.9995);
          const nLen = 1 / (Math.hypot(rx, ry, 1 + rz) || 1);
          limb = Math.max(0, (rx * -Dx + ry * -Dy + (1 + rz) * -Dz) * nLen);
        } else {
          const lat = cam.focusLat + ndcY * flatZoomRad;
          if (Math.abs(lat) > PI * 0.5) {
            pixels[outIdx] = bgR;
            pixels[outIdx + 1] = bgG;
            pixels[outIdx + 2] = bgB;
            pixels[outIdx + 3] = 255;
            continue;
          }
          const lon = cam.focusLon + ndcX * aspect * flatZoomRad;
          const cosLat = Math.cos(lat);
          ux = cosLat * Math.cos(lon);
          uy = Math.sin(lat);
          uz = cosLat * Math.sin(lon);
          eqU = ((lon / TWO_PI + 0.5) % 1 + 1) % 1;
          eqV = clamp(0.5 - lat / PI, 0.0005, 0.9995);
        }

        let elevNorm = sampleFieldBilinear(rgba, fieldW, fieldH, eqU, eqV, 0) - seaShiftNorm;
        if (hasEdits) {
          elevNorm = evalEditsFallback(ux, uy, uz, elevNorm, edits);
        }

        if (heightmapOnly) {
          const g = clamp(Math.round((elevNorm * 0.5 + 0.5) * 255), 0, 255);
          pixels[outIdx] = g;
          pixels[outIdx + 1] = g;
          pixels[outIdx + 2] = g;
          pixels[outIdx + 3] = 255;
          continue;
        }

        const stress = sampleFieldBilinear(rgba, fieldW, fieldH, eqU, eqV, 1);
        const precipNorm = sampleFieldBilinear(rgba, fieldW, fieldH, eqU, eqV, 3);
        const elevKm = elevNorm * maxRelief;

        // Fast finite-difference hillshade from tectonic grid
        const du = 1 / fieldW;
        const dv = 1 / fieldH;
        const eR = sampleFieldBilinear(rgba, fieldW, fieldH, eqU + du, eqV, 0);
        const eL = sampleFieldBilinear(rgba, fieldW, fieldH, eqU - du, eqV, 0);
        const eU = sampleFieldBilinear(rgba, fieldW, fieldH, eqU, clamp(eqV - dv, 0.001, 0.999), 0);
        const eD = sampleFieldBilinear(rgba, fieldW, fieldH, eqU, clamp(eqV + dv, 0.001, 0.999), 0);
        const gx = (eR - eL) * 4.5;
        const gy = (eU - eD) * 4.5;
        const diff = clamp(0.58 + (-gx * 0.55 + gy * 0.65), 0.15, 1.0);

        const cosLat = Math.sqrt(Math.max(0, 1 - uy * uy));
        const tempC =
          -26 +
          57 * Math.pow(Math.max(0, cosLat), 0.78 * tiltFactor) * solarFlux +
          (greenhouse - 1) * 18 -
          Math.max(0, elevKm) * 6.4;
        const precipMm = clamp(precipNorm * 2650 * moisture, 20, 4200);

        if (overlays.atlas) {
          computeAtlasRgb(elevKm, maxRelief, rgb);
        } else {
          computeBiomeRgb(elevKm, tempC, precipMm, maxRelief, mapStyle, rgb);
        }

        if (overlays.hillshade && mapStyle !== 'flat' && mapStyle !== 'blueprint') {
          const shade = elevKm >= 0 ? 0.68 + 0.44 * diff : 0.92 + 0.10 * diff;
          rgb[0] *= shade;
          rgb[1] *= shade;
          rgb[2] *= shade;
        }

        if (hasHab && elevKm >= 0 && habitabilityField) {
          const hab = sampleFieldBilinear(
            habitabilityField.rgbaData,
            habitabilityField.width,
            habitabilityField.height,
            eqU,
            eqV,
            0,
          );
          const harbor = sampleFieldBilinear(
            habitabilityField.rgbaData,
            habitabilityField.width,
            habitabilityField.height,
            eqU,
            eqV,
            1,
          );
          computeHabitabilityRgb(hab, harbor, tmpRgb);
          const s = 0.78 + 0.26 * diff;
          rgb[0] = mix(rgb[0], tmpRgb[0] * s, 0.74);
          rgb[1] = mix(rgb[1], tmpRgb[1] * s, 0.74);
          rgb[2] = mix(rgb[2], tmpRgb[2] * s, 0.74);
        }

        if (overlays.plates) {
          const gxIdx = Math.floor(eqU * fieldW) % fieldW;
          const gyIdx = clamp(Math.floor(eqV * fieldH), 0, fieldH - 1);
          const plate = tectonicField.plates[tectonicField.plateIds[gyIdx * fieldW + gxIdx]];
          if (plate) {
            const a = elevKm >= 0 ? 0.55 : 0.38;
            rgb[0] = mix(rgb[0], plate.color[0], a);
            rgb[1] = mix(rgb[1], plate.color[1], a);
            rgb[2] = mix(rgb[2], plate.color[2], a);
          }
        }

        if (overlays.temperature) {
          const tn = clamp((tempC + 35) / 72, 0, 1);
          const tr = smoothstep(0.38, 0.85, tn);
          const tg = 1 - Math.abs(tn - 0.52) * 1.9;
          const tb = 1 - smoothstep(0.18, 0.66, tn);
          const a = elevKm >= 0 ? 0.62 : 0.45;
          rgb[0] = mix(rgb[0], clamp(tr, 0, 1), a);
          rgb[1] = mix(rgb[1], clamp(tg, 0, 1), a);
          rgb[2] = mix(rgb[2], clamp(tb, 0, 1), a);
        }

        if (overlays.precipitation && elevKm >= 0) {
          const pn = clamp(precipNorm, 0, 1);
          rgb[0] = mix(rgb[0], mix(0.74, 0.09, pn), 0.66);
          rgb[1] = mix(rgb[1], mix(0.58, 0.44, pn), 0.66);
          rgb[2] = mix(rgb[2], mix(0.32, 0.72, pn), 0.66);
        }

        if (overlays.stress) {
          if (stress > 0.05) {
            const a = smoothstep(0.05, 0.72, stress) * 0.76;
            rgb[0] = mix(rgb[0], 0.96, a);
            rgb[1] = mix(rgb[1], 0.34, a);
            rgb[2] = mix(rgb[2], 0.18, a);
          } else if (stress < -0.05) {
            const a = smoothstep(0.05, 0.72, -stress) * 0.72;
            rgb[0] = mix(rgb[0], 0.16, a);
            rgb[1] = mix(rgb[1], 0.82, a);
            rgb[2] = mix(rgb[2], 0.96, a);
          }
        }

        if (overlays.currents && elevKm < 0) {
          const spd = sampleFieldBilinear(
            tectonicField.currentsData,
            tectonicField.currentsW,
            tectonicField.currentsH,
            eqU,
            eqV,
            2,
          );
          const therm = sampleFieldBilinear(
            tectonicField.currentsData,
            tectonicField.currentsW,
            tectonicField.currentsH,
            eqU,
            eqV,
            3,
          );
          const a = smoothstep(0.06, 0.65, spd) * 0.45;
          rgb[0] = mix(rgb[0], therm >= 0 ? 0.96 : 0.18, a);
          rgb[1] = mix(rgb[1], therm >= 0 ? 0.48 : 0.76, a);
          rgb[2] = mix(rgb[2], therm >= 0 ? 0.22 : 0.98, a);
        }

        if (overlays.plateBoundaries || overlays.plates) {
          const gxIdx = Math.floor(eqU * fieldW) % fieldW;
          const gyIdx = clamp(Math.floor(eqV * fieldH), 0, fieldH - 1);
          const bMask = tectonicField.boundaryData[gyIdx * fieldW + gxIdx];
          if (bMask > 0.2) {
            const a = smoothstep(0.2, 0.72, bMask) * (overlays.plateBoundaries ? 0.78 : 0.42);
            rgb[0] = mix(rgb[0], stress >= 0 ? 0.98 : 0.22, a);
            rgb[1] = mix(rgb[1], stress >= 0 ? 0.42 : 0.85, a);
            rgb[2] = mix(rgb[2], stress >= 0 ? 0.24 : 0.96, a);
          }
        }

        // Crisp coastline outline
        if (Math.abs(elevNorm) < 0.0085) {
          rgb[0] *= 0.55;
          rgb[1] *= 0.62;
          rgb[2] *= 0.68;
        }

        // Subtle atmospheric limb glow in globe mode
        if (projection === 'globe') {
          const fresnel = Math.pow(Math.max(0, 1 - limb), 3) * smoothstep(0.03, 0.25, altNorm);
          rgb[0] = mix(rgb[0], 0.30, fresnel * 0.36);
          rgb[1] = mix(rgb[1], 0.68, fresnel * 0.36);
          rgb[2] = mix(rgb[2], 0.94, fresnel * 0.36);
        }

        pixels[outIdx] = clamp(Math.round(rgb[0] * 255), 0, 255);
        pixels[outIdx + 1] = clamp(Math.round(rgb[1] * 255), 0, 255);
        pixels[outIdx + 2] = clamp(Math.round(rgb[2] * 255), 0, 255);
        pixels[outIdx + 3] = 255;
      }
    }

    bCtx.putImageData(this.imageData, 0, 0);
    dCtx.imageSmoothingEnabled = true;
    dCtx.drawImage(this.bufferCanvas, 0, 0, dispW, dispH);

    // Draw rivers cleanly on the 2D canvas when enabled
    if (!heightmapOnly && overlays.rivers && tectonicField.rivers.length > 0) {
      dCtx.save();
      dCtx.strokeStyle =
        mapStyle === 'medieval'
          ? 'rgba(82, 102, 106, 0.72)'
          : mapStyle === 'blueprint'
            ? 'rgba(116, 232, 255, 0.78)'
            : 'rgba(42, 134, 186, 0.78)';
      dCtx.lineCap = 'round';
      for (let i = 0; i < tectonicField.rivers.length; i++) {
        const seg = tectonicField.rivers[i];
        const a = unitPosToScreenPx(
          seg.p0,
          cam,
          config.radiusKm,
          projection,
          dispW,
          dispH,
          tanHalfFov,
        );
        if (!a.visible) continue;
        const b = unitPosToScreenPx(
          seg.p1,
          cam,
          config.radiusKm,
          projection,
          dispW,
          dispH,
          tanHalfFov,
        );
        if (!b.visible) continue;
        if (projection === 'flat2d' && Math.abs(b.x - a.x) > dispW * 0.4) continue;
        dCtx.lineWidth = Math.max(0.7, Math.min(2.2, 0.65 + seg.order * 0.35));
        dCtx.beginPath();
        dCtx.moveTo(a.x, a.y);
        dCtx.lineTo(b.x, b.y);
        dCtx.stroke();
      }
      dCtx.restore();
    }
  }
}
