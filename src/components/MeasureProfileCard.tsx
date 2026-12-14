import React, { useMemo } from 'react';
import { Check, Undo2, X } from 'lucide-react';
import {
  formatScaleArea,
  formatScaleDistance,
  geodesicDistanceKm,
  slerpUnit,
  sphericalPolygonAreaKm2,
} from '../engine/mathSphere';
import { evaluateSurfaceAtPoint, type TectonicField } from '../engine/tectonics';
import type {
  MeasurePoint,
  PlanetConfig,
  TerrainEditOp,
} from '../types/planet';

interface MeasureProfileCardProps {
  points: MeasurePoint[];
  closed: boolean;
  config: PlanetConfig;
  tectonicField: TectonicField;
  edits: TerrainEditOp[];
  onToggleClosed: () => void;
  onUndoPoint: () => void;
  onClear: () => void;
}

export const MeasureProfileCard: React.FC<MeasureProfileCardProps> = ({
  points,
  closed,
  config,
  tectonicField,
  edits,
  onToggleClosed,
  onUndoPoint,
  onClear,
}) => {
  const analysis = useMemo(() => {
    if (points.length < 2) return null;

    const segCount = closed && points.length >= 3 ? points.length : points.length - 1;
    const segDists: number[] = [];
    let totalDistKm = 0;

    for (let i = 0; i < segCount; i++) {
      const a = points[i].unitPos;
      const b = points[(i + 1) % points.length].unitPos;
      const d = geodesicDistanceKm(a, b, config.radiusKm);
      segDists.push(d);
      totalDistKm += d;
    }

    const totalSamples = 72;
    const elevs: number[] = [];
    const vertexFracs: number[] = [0];
    let minE = Infinity;
    let maxE = -Infinity;
    let sumE = 0;

    let cumDist = 0;
    for (let i = 0; i < segCount; i++) {
      cumDist += segDists[i];
      vertexFracs.push(totalDistKm > 1e-9 ? cumDist / totalDistKm : (i + 1) / segCount);
    }

    // Sample evenly by arc distance along the multi-point great-circle path / perimeter
    for (let s = 0; s <= totalSamples; s++) {
      const targetD = (s / totalSamples) * totalDistKm;
      let segIdx = 0;
      let accD = 0;
      while (segIdx < segCount - 1 && accD + segDists[segIdx] < targetD) {
        accD += segDists[segIdx];
        segIdx++;
      }
      const segLen = segDists[segIdx];
      const localT = segLen > 1e-9 ? Math.max(0, Math.min(1, (targetD - accD) / segLen)) : 0;
      const a = points[segIdx].unitPos;
      const b = points[(segIdx + 1) % points.length].unitPos;
      const p = slerpUnit(a, b, localT);
      const pr = evaluateSurfaceAtPoint(p, config, tectonicField, edits);
      elevs.push(pr.elevationKm);
      if (pr.elevationKm < minE) minE = pr.elevationKm;
      if (pr.elevationKm > maxE) maxE = pr.elevationKm;
      sumE += pr.elevationKm;
    }

    const areaKm2 =
      closed && points.length >= 3
        ? sphericalPolygonAreaKm2(
            points.map((pt) => pt.unitPos),
            config.radiusKm,
          )
        : 0;
    const planetAreaKm2 = 4 * Math.PI * config.radiusKm * config.radiusKm;
    const worldPct = planetAreaKm2 > 0 ? (areaKm2 / planetAreaKm2) * 100 : 0;

    return {
      totalDistKm,
      lastSegKm: segDists[segDists.length - 1] ?? 0,
      elevs,
      vertexFracs,
      minE,
      maxE,
      meanE: sumE / elevs.length,
      areaKm2,
      worldPct,
    };
  }, [points, closed, config, tectonicField, edits]);

  if (points.length === 0) return null;

  const W = 286;
  const H = 78;

  let pathD = '';
  let seaY = H * 0.6;
  if (analysis) {
    const padMin = Math.min(analysis.minE, -0.2);
    const padMax = Math.max(analysis.maxE, 0.2);
    const span = Math.max(0.1, padMax - padMin);
    seaY = H - ((0 - padMin) / span) * (H - 12) - 6;

    pathD = analysis.elevs
      .map((e, i) => {
        const x = (i / (analysis.elevs.length - 1)) * W;
        const y = H - ((e - padMin) / span) * (H - 12) - 6;
        return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');
  }

  return (
    <div className="pointer-events-auto absolute right-4 top-4 z-20 w-[318px] rounded-lg border border-[#233248] bg-[#0D131E]/95 p-3 shadow-xl">
      <div className="mb-2 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="text-xs font-semibold text-white">
            {closed && points.length >= 3 ? 'Enclosed Region & Perimeter' : 'Geodesic Path & Profile'}
          </span>
          <span className="font-mono text-[10px] text-[#7B90AC] tabular-nums">
            {points.length} {points.length === 1 ? 'pt' : 'pts'}
          </span>
        </div>
        <div className="flex items-center gap-1">
          {points.length > 0 && (
            <button
              type="button"
              onClick={onUndoPoint}
              className="rounded p-1 text-[#7B90AC] hover:bg-[#192436] hover:text-white"
              title="Remove last point (Backspace)"
            >
              <Undo2 className="h-3.5 w-3.5" />
            </button>
          )}
          <button
            type="button"
            onClick={onClear}
            className="rounded p-1 text-[#7B90AC] hover:bg-[#192436] hover:text-white"
            title="Clear measurement (Esc)"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {points.length === 1 ? (
        <p className="text-xs text-[#90A4BE] leading-relaxed">
          Origin set at{' '}
          <span className="font-mono tabular-nums text-[#E6EDF7]">
            {points[0].latDeg.toFixed(3)}°, {points[0].lonDeg.toFixed(3)}°
          </span>
          . Click to add waypoints, or click Point 1 after 3+ points to close a shape and measure area.
        </p>
      ) : (
        analysis && (
          <div className="flex flex-col gap-2.5">
            {/* Enclosed Area Highlight when Shape is Closed */}
            {closed && points.length >= 3 && (
              <div className="rounded-md border border-[#F4B44B]/35 bg-[#201A10] px-2.5 py-2">
                <div className="flex items-baseline justify-between gap-2">
                  <span className="text-[10px] font-semibold uppercase tracking-wider text-[#C7A15A]">
                    Spherical Area
                  </span>
                  <span className="font-mono text-[11px] tabular-nums text-[#A6B8CE]">
                    {analysis.worldPct < 0.01
                      ? `${analysis.worldPct.toFixed(4)}% of world`
                      : `${analysis.worldPct.toFixed(2)}% of world`}
                  </span>
                </div>
                <div className="mt-0.5 font-mono text-xl font-semibold tabular-nums text-[#F7C668]">
                  {formatScaleArea(analysis.areaKm2)}
                </div>
              </div>
            )}

            {/* Primary Distance / Perimeter & Elevation Stats */}
            <div className="grid grid-cols-2 gap-2">
              <div className="rounded border border-[#1A2638] bg-[#080C14] px-2 py-1.5">
                <div className="text-[10px] uppercase tracking-wider text-[#6E839E]">
                  {closed && points.length >= 3 ? 'Perimeter' : 'Total Path'}
                </div>
                <div className="font-mono text-sm font-semibold tabular-nums text-[#F4B44B]">
                  {formatScaleDistance(analysis.totalDistKm)}
                </div>
              </div>
              <div className="rounded border border-[#1A2638] bg-[#080C14] px-2 py-1.5">
                <div className="text-[10px] uppercase tracking-wider text-[#6E839E]">
                  {closed && points.length >= 3 ? 'Mean Elev' : 'Last Segment'}
                </div>
                <div className="font-mono text-sm font-semibold tabular-nums text-[#DCE7F5]">
                  {closed && points.length >= 3
                    ? `${analysis.meanE >= 0 ? '+' : ''}${analysis.meanE.toFixed(2)} km`
                    : formatScaleDistance(analysis.lastSegKm)}
                </div>
              </div>
            </div>

            {/* Elevation Profile Graph */}
            <div className="rounded border border-[#1A2638] bg-[#080C14] p-1">
              <div className="mb-1 flex items-center justify-between px-1 font-mono text-[10px] tabular-nums text-[#7C92AE]">
                <span>Min {analysis.minE.toFixed(2)} km</span>
                <span>Max {analysis.maxE.toFixed(2)} km</span>
              </div>
              <svg width={W} height={H} className="block w-full">
                {/* Sea level reference line */}
                <line
                  x1={0}
                  y1={seaY}
                  x2={W}
                  y2={seaY}
                  stroke="#22B8CF"
                  strokeOpacity={0.45}
                  strokeDasharray="3 3"
                  strokeWidth={1}
                />
                {/* Vertex ticks along profile */}
                {analysis.vertexFracs.slice(1, -1).map((frac, idx) => (
                  <line
                    key={idx}
                    x1={frac * W}
                    y1={4}
                    x2={frac * W}
                    y2={H - 4}
                    stroke="#F4B44B"
                    strokeOpacity={0.22}
                    strokeWidth={1}
                  />
                ))}
                <path
                  d={`${pathD} L${W},${H} L0,${H} Z`}
                  fill="#22B8CF"
                  fillOpacity={0.14}
                />
                <path
                  d={pathD}
                  fill="none"
                  stroke="#F4B44B"
                  strokeWidth={1.75}
                />
              </svg>
            </div>

            {/* Close Shape / Open Path action */}
            {points.length >= 3 && (
              <div className="flex items-center justify-between gap-2">
                <button
                  type="button"
                  onClick={onToggleClosed}
                  className={`flex flex-1 items-center justify-center gap-1.5 rounded-md border px-2.5 py-1.5 text-xs font-medium transition-colors ${
                    closed
                      ? 'border-[#2A3C56] bg-[#111B2B] text-[#C5D5E8] hover:border-[#3D567A] hover:text-white'
                      : 'border-[#F4B44B]/70 bg-[#2A2010] text-[#FAD17E] hover:bg-[#382B16]'
                  }`}
                >
                  <Check className="h-3.5 w-3.5" />
                  {closed ? 'Re-open Path' : 'Close Shape & Measure Area'}
                </button>
              </div>
            )}
          </div>
        )
      )}
    </div>
  );
};
