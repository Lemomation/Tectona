import type { SavedPlanetProject } from '../types/planet';

const DB_NAME = 'tectona_worlds_db';
const DB_VERSION = 1;
const STORE_NAME = 'worlds';
const LS_FALLBACK_KEY = 'tectona_worlds_fallback_v1';

function openDB(): Promise<IDBDatabase | null> {
  return new Promise((resolve) => {
    if (typeof indexedDB === 'undefined') {
      resolve(null);
      return;
    }
    try {
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_NAME)) {
          db.createObjectStore(STORE_NAME, { keyPath: 'config.id' });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

function readLocalStorageFallback(): SavedPlanetProject[] {
  try {
    const raw = localStorage.getItem(LS_FALLBACK_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function writeLocalStorageFallback(projects: SavedPlanetProject[]): void {
  try {
    localStorage.setItem(LS_FALLBACK_KEY, JSON.stringify(projects));
  } catch {
    // ignore storage quota errors
  }
}

export async function loadAllWorlds(): Promise<SavedPlanetProject[]> {
  const db = await openDB();
  if (!db) {
    return readLocalStorageFallback().sort((a, b) => b.updatedAt - a.updatedAt);
  }
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const store = tx.objectStore(STORE_NAME);
      const req = store.getAll();
      req.onsuccess = () => {
        const list = (req.result as SavedPlanetProject[]) || [];
        list.sort((a, b) => b.updatedAt - a.updatedAt);
        resolve(list);
      };
      req.onerror = () => resolve(readLocalStorageFallback());
    } catch {
      resolve(readLocalStorageFallback());
    }
  });
}

export async function saveWorldProject(
  project: SavedPlanetProject,
): Promise<void> {
  const db = await openDB();
  if (!db) {
    const existing = readLocalStorageFallback().filter(
      (p) => p.config.id !== project.config.id,
    );
    existing.unshift(project);
    writeLocalStorageFallback(existing);
    return;
  }
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).put(project);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    } catch {
      resolve();
    }
  });
}

export async function deleteWorldProject(worldId: string): Promise<void> {
  const db = await openDB();
  if (!db) {
    const existing = readLocalStorageFallback().filter(
      (p) => p.config.id !== worldId,
    );
    writeLocalStorageFallback(existing);
    return;
  }
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).delete(worldId);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    } catch {
      resolve();
    }
  });
}

export function estimateProjectBytes(project: SavedPlanetProject): number {
  try {
    return new Blob([JSON.stringify(project)]).size;
  } catch {
    return JSON.stringify(project).length;
  }
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}
