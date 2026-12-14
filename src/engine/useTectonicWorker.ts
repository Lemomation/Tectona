import { useEffect, useMemo, useRef, useState } from 'react';
import { simulateTectonics, type TectonicField } from './tectonics';
import type { PlanetConfig } from '../types/planet';

export interface TectonicWorkerState {
  field: TectonicField | null;
  isComputing: boolean;
  progressPct: number;
  progressLabel: string;
}

interface WorkerMessage {
  type: 'progress' | 'done' | 'error';
  jobId: number;
  pct?: number;
  label?: string;
  field?: TectonicField;
  message?: string;
}

interface PendingJob {
  jobId: number;
  config: PlanetConfig;
  fastPreview: boolean;
  skipRivers: boolean;
}

/**
 * Runs simulateTectonics in a dedicated background Web Worker with strict
 * single-in-flight + latest-pending coalescing.
 *
 * Scrubbing the tectonic epoch slider NEVER floods the worker queue:
 * - At most 1 job runs in the worker at a time.
 * - Intermediate slider positions are coalesced so only the latest target is queued.
 * - Completed frames update the globe live while scrubbing so plate drift is immediately visible!
 */
export function useTectonicWorker(
  config: PlanetConfig | null,
  fastPreview = false,
  skipRivers = false,
): TectonicWorkerState {
  const [field, setField] = useState<TectonicField | null>(null);
  const [isComputing, setIsComputing] = useState<boolean>(Boolean(config));
  const [progressPct, setProgressPct] = useState<number>(0);
  const [progressLabel, setProgressLabel] = useState<string>('Initializing planetary model…');

  const workerRef = useRef<Worker | null>(null);
  const jobIdRef = useRef<number>(0);
  const inFlightRef = useRef<boolean>(false);
  const pendingJobRef = useRef<PendingJob | null>(null);
  const lastPlanetIdRef = useRef<string | null>(null);
  const lastSeedRef = useRef<number | null>(null);
  const mountedRef = useRef<boolean>(true);

  const simKey = useMemo(() => {
    if (!config) return '';
    return [
      config.id,
      config.seed,
      config.radiusKm,
      config.coreMassFraction,
      config.internalHeat,
      config.plateCount,
      config.continentalCrustFrac,
      config.oceanCoverage,
      config.hotspotCount,
      config.tectonicAgeMa,
      config.climate.moisture.toFixed(3),
      config.climate.seaLevelOffsetKm.toFixed(3),
      fastPreview ? 'fast' : 'full',
      skipRivers ? 'noriv' : 'riv',
    ].join('|');
  }, [config, fastPreview, skipRivers]);

  const configRef = useRef<PlanetConfig | null>(config);
  configRef.current = config;

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      pendingJobRef.current = null;
      inFlightRef.current = false;
      if (workerRef.current) {
        workerRef.current.terminate();
        workerRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    const activeConfig = configRef.current;
    if (!activeConfig || !simKey) {
      pendingJobRef.current = null;
      setField(null);
      setIsComputing(false);
      lastPlanetIdRef.current = null;
      lastSeedRef.current = null;
      return;
    }

    const isDifferentWorld =
      lastPlanetIdRef.current !== activeConfig.id ||
      lastSeedRef.current !== activeConfig.seed;

    lastPlanetIdRef.current = activeConfig.id;
    lastSeedRef.current = activeConfig.seed;

    if (isDifferentWorld) {
      setField(null);
      // Terminate any stale long-running job from a previous planet immediately
      if (workerRef.current) {
        workerRef.current.terminate();
        workerRef.current = null;
      }
      inFlightRef.current = false;
      pendingJobRef.current = null;
    }

    const nextJob: PendingJob = {
      jobId: ++jobIdRef.current,
      config: activeConfig,
      fastPreview,
      skipRivers,
    };

    setIsComputing(true);
    setProgressPct(6);
    setProgressLabel('Seeding lithospheric plates & mantle plumes…');

    let fallbackTimer: number | null = null;

    const dispatchJob = (job: PendingJob) => {
      try {
        if (!workerRef.current) {
          workerRef.current = new Worker(
            new URL('./tectonics.worker.ts', import.meta.url),
            { type: 'module' },
          );
        }
        const worker = workerRef.current;

        worker.onmessage = (event: MessageEvent<WorkerMessage>) => {
          if (!mountedRef.current) return;
          const msg = event.data;

          if (msg.type === 'progress') {
            if (msg.jobId === jobIdRef.current) {
              setProgressPct(msg.pct ?? 50);
              if (msg.label) setProgressLabel(msg.label);
            }
            return;
          }

          inFlightRef.current = false;

          if (msg.type === 'done' && msg.field) {
            // Always display completed frame for the active planet so scrubbing updates live!
            setField(msg.field);
            if (msg.jobId === jobIdRef.current && !pendingJobRef.current) {
              setProgressPct(100);
              setProgressLabel('Ready');
              setIsComputing(false);
            }
          } else if (msg.type === 'error') {
            const computed = simulateTectonics(
              job.config,
              job.fastPreview,
              undefined,
              job.skipRivers,
            );
            setField(computed);
            if (!pendingJobRef.current) {
              setProgressPct(100);
              setIsComputing(false);
            }
          }

          // Immediately fire the latest coalesced scrub/update job if one arrived while busy
          const queued = pendingJobRef.current;
          if (queued) {
            pendingJobRef.current = null;
            dispatchJob(queued);
          }
        };

        worker.onerror = () => {
          inFlightRef.current = false;
          if (workerRef.current) {
            workerRef.current.terminate();
            workerRef.current = null;
          }
          if (!mountedRef.current) return;
          const target = pendingJobRef.current ?? job;
          pendingJobRef.current = null;
          const computed = simulateTectonics(
            target.config,
            target.fastPreview,
            undefined,
            target.skipRivers,
          );
          setField(computed);
          setProgressPct(100);
          setIsComputing(false);
        };

        inFlightRef.current = true;
        worker.postMessage(job);
      } catch {
        inFlightRef.current = false;
        fallbackTimer = window.setTimeout(() => {
          if (!mountedRef.current) return;
          const computed = simulateTectonics(
            job.config,
            job.fastPreview,
            undefined,
            job.skipRivers,
          );
          setField(computed);
          setProgressPct(100);
          setIsComputing(false);
        }, 24);
      }
    };

    if (inFlightRef.current) {
      // Worker is busy -> overwrite ONLY the single pending slot (never pile up stale jobs!)
      pendingJobRef.current = nextJob;
    } else {
      pendingJobRef.current = null;
      dispatchJob(nextJob);
    }

    return () => {
      if (fallbackTimer !== null) {
        window.clearTimeout(fallbackTimer);
      }
    };
  }, [simKey, fastPreview, skipRivers]);

  return {
    field,
    isComputing,
    progressPct,
    progressLabel,
  };
}
