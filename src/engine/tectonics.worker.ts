import { simulateTectonics } from './tectonics';
import type { PlanetConfig } from '../types/planet';

interface SimRequest {
  jobId: number;
  config: PlanetConfig;
  fastPreview: boolean;
  skipRivers: boolean;
}

const workerScope = self as unknown as {
  onmessage: ((event: MessageEvent<SimRequest>) => void) | null;
  postMessage: (message: unknown, transfer?: Transferable[]) => void;
};

workerScope.onmessage = (event: MessageEvent<SimRequest>) => {
  const { jobId, config, fastPreview, skipRivers } = event.data;

  try {
    const field = simulateTectonics(
      config,
      fastPreview,
      (pct, label) => {
        workerScope.postMessage({
          type: 'progress',
          jobId,
          pct,
          label,
        });
      },
      skipRivers,
    );

    // Zero-copy transfer of large Float32/Uint8 buffers back to main thread
    const transferables: Transferable[] = [
      field.rgbaData.buffer,
      field.plateIds.buffer,
      field.boundaryData.buffer,
      field.currentsData.buffer,
    ];

    workerScope.postMessage(
      {
        type: 'done',
        jobId,
        field,
      },
      transferables,
    );
  } catch (err) {
    workerScope.postMessage({
      type: 'error',
      jobId,
      message: err instanceof Error ? err.message : String(err),
    });
  }
};
