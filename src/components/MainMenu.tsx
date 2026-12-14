import React, { useMemo, useRef, useState } from 'react';
import {
  Copy,
  Globe,
  Orbit,
  Plus,
  Search,
  Trash2,
  Upload,
} from 'lucide-react';
import { computeGeophysics, PLANET_ARCHETYPES } from '../engine/geophysics';
import { estimateProjectBytes, formatBytes } from '../engine/storage';
import type { SavedPlanetProject } from '../types/planet';
import { AppIcon } from './AppIcon';

interface MainMenuProps {
  worlds: SavedPlanetProject[];
  onNewPlanet: () => void;
  onExploreGlobe: (project: SavedPlanetProject) => void;
  onOpenSimulation: (project: SavedPlanetProject) => void;
  onDuplicateWorld: (project: SavedPlanetProject) => void;
  onDeleteWorld: (worldId: string) => void;
  onImportJson: (project: SavedPlanetProject) => void;
}

export const MainMenu: React.FC<MainMenuProps> = ({
  worlds,
  onNewPlanet,
  onExploreGlobe,
  onOpenSimulation,
  onDuplicateWorld,
  onDeleteWorld,
  onImportJson,
}) => {
  const [query, setQuery] = useState('');
  const [importError, setImportError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return worlds;
    return worlds.filter(
      (w) =>
        w.config.name.toLowerCase().includes(q) ||
        w.config.archetype.toLowerCase().includes(q) ||
        w.config.notes.toLowerCase().includes(q),
    );
  }, [worlds, query]);

  const totalBytes = useMemo(
    () => worlds.reduce((sum, w) => sum + estimateProjectBytes(w), 0),
    [worlds],
  );

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setImportError(null);
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const parsed = JSON.parse(String(reader.result));
        if (!parsed?.config?.name || typeof parsed.config.radiusKm !== 'number') {
          setImportError('Invalid Tectona world JSON file.');
          return;
        }
        const imported: SavedPlanetProject = {
          config: {
            ...parsed.config,
            id: `world_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
          },
          edits: Array.isArray(parsed.edits) ? parsed.edits : [],
          createdAt: Date.now(),
          updatedAt: Date.now(),
        };
        onImportJson(imported);
      } catch {
        setImportError('Could not parse JSON file.');
      }
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-[#080B11] text-[#E6EDF7]">
      {/* Left Sidebar */}
      <aside className="flex w-[264px] shrink-0 flex-col justify-between border-r border-[#182233] bg-[#0B1018] p-5">
        <div className="flex flex-col gap-6">
          {/* Brand */}
          <div className="flex items-center gap-3">
            <AppIcon className="h-9 w-9 shrink-0 drop-shadow-[0_0_8px_rgba(73,146,164,0.35)]" />
            <span className="text-lg font-bold tracking-tight text-white">
              Tectona
            </span>
          </div>

          {/* Primary Creation CTA */}
          <div className="flex flex-col gap-2.5">
            <button
              type="button"
              onClick={onNewPlanet}
              className="flex w-full items-center justify-center gap-2 rounded-lg bg-[#22B8CF] px-4 py-2.5 text-sm font-semibold text-[#06131A] transition-colors hover:bg-[#38CBE0] whitespace-nowrap"
            >
              <Plus className="h-4 w-4" />
              New Planet
            </button>

            <input
              ref={fileInputRef}
              type="file"
              accept="application/json"
              onChange={handleFileChange}
              className="hidden"
            />
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="flex w-full items-center justify-center gap-2 rounded-lg border border-[#223146] bg-[#101724] px-4 py-2 text-xs font-medium text-[#C5D4E7] transition-colors hover:border-[#344A69] hover:text-white whitespace-nowrap"
            >
              <Upload className="h-3.5 w-3.5 text-[#22B8CF]" />
              Import World JSON
            </button>
          </div>

          {/* Workflow Overview */}
          <div className="border-t border-[#172132] pt-5 flex flex-col gap-3">
            <div className="text-xs font-medium text-[#7C91AD]">
              Creation Workflow
            </div>
            <ol className="flex flex-col gap-2.5 text-xs text-[#9DB1CB]">
              <li className="flex gap-2.5">
                <span className="font-mono text-[#22B8CF]">01.</span>
                <span>Configure radius, core, plates, and ocean coverage</span>
              </li>
              <li className="flex gap-2.5">
                <span className="font-mono text-[#22B8CF]">02.</span>
                <span>Watch tectonic plates drift & build island chains on the globe</span>
              </li>
              <li className="flex gap-2.5">
                <span className="font-mono text-[#22B8CF]">03.</span>
                <span>Freeze an epoch and sculpt from continental down to 50 m detail</span>
              </li>
            </ol>
          </div>
        </div>

        {/* Local Storage Summary */}
        <div className="border-t border-[#172132] pt-4 text-xs">
          <div className="text-[#788EA9] font-medium">Local Storage</div>
          <div className="mt-1 font-mono tabular-nums text-[#C4D4E8]">
            {worlds.length} {worlds.length === 1 ? 'world' : 'worlds'} ·{' '}
            {formatBytes(totalBytes)}
          </div>
        </div>
      </aside>

      {/* Main Projects Workspace */}
      <main className="flex-1 overflow-y-auto px-8 py-7">
        <div className="mx-auto max-w-[1080px] flex flex-col gap-6">
          <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#182233] pb-5">
            <div>
              <h1 className="text-2xl font-semibold tracking-tight text-white">
                Planet Projects
              </h1>
              <p className="mt-1 text-sm text-[#869BB6]">
                Open a saved world in the globe editor or start a new planetary simulation.
              </p>
            </div>

            <div className="relative w-full sm:w-72">
              <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[#647A96]" />
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Search planet projects..."
                className="w-full rounded-lg border border-[#1E2B3E] bg-[#0D131E] pl-9 pr-3 py-2 text-xs text-white placeholder-[#5B708C] focus:border-[#22B8CF] focus:outline-none"
              />
            </div>
          </div>

          {importError && (
            <div className="rounded-lg border border-[#5B272D] bg-[#241115] px-4 py-2.5 text-xs text-[#F29B9B]">
              {importError}
            </div>
          )}

          {/* Projects Table */}
          <div className="overflow-x-auto rounded-xl border border-[#1C283B] bg-[#0D131E]">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-[#1A2538] text-[#7D92AE]">
                  <th className="px-4 py-3 font-medium">Name</th>
                  <th className="px-4 py-3 font-medium">Archetype</th>
                  <th className="px-4 py-3 font-medium">Radius / Gravity</th>
                  <th className="px-4 py-3 font-medium">Plates / Ocean</th>
                  <th className="px-4 py-3 font-medium">Frozen Epoch</th>
                  <th className="px-4 py-3 font-medium">Edits</th>
                  <th className="px-4 py-3 font-medium text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#162030]">
                {filtered.map((project) => {
                  const geo = computeGeophysics(project.config);
                  const archLabel =
                    PLANET_ARCHETYPES.find(
                      (a) => a.id === project.config.archetype,
                    )?.label ?? project.config.archetype;

                  return (
                    <tr
                      key={project.config.id}
                      className="transition-colors hover:bg-[#131C2B]"
                    >
                      <td className="px-4 py-3.5">
                        <div className="font-semibold text-white">
                          {project.config.name}
                        </div>
                        <div className="mt-0.5 font-mono text-[11px] text-[#6B809C]">
                          Seed {project.config.seed}
                        </div>
                      </td>
                      <td className="px-4 py-3.5 text-[#A9BBD2]">
                        {archLabel}
                      </td>
                      <td className="px-4 py-3.5 font-mono tabular-nums text-[#CBD7E6]">
                        {Math.round(project.config.radiusKm).toLocaleString()} km ·{' '}
                        {geo.surfaceGravityMs2.toFixed(2)} m/s²
                      </td>
                      <td className="px-4 py-3.5 font-mono tabular-nums text-[#CBD7E6]">
                        {project.config.plateCount} plates ·{' '}
                        {Math.round(project.config.oceanCoverage * 100)}% water
                      </td>
                      <td className="px-4 py-3.5 font-mono tabular-nums text-[#22B8CF]">
                        {project.config.tectonicAgeMa} Ma
                      </td>
                      <td className="px-4 py-3.5 font-mono tabular-nums text-[#9DB1CB]">
                        {project.edits.length}
                      </td>
                      <td className="px-4 py-3.5 text-right">
                        <div className="inline-flex items-center gap-1.5">
                          <button
                            type="button"
                            onClick={() => onExploreGlobe(project)}
                            className="flex items-center gap-1.5 rounded-md border border-[#22B8CF]/60 bg-[#123242] px-3 py-1.5 text-xs font-medium text-white hover:bg-[#194358] transition-colors whitespace-nowrap"
                          >
                            <Globe className="h-3.5 w-3.5" />
                            Explore Globe
                          </button>
                          <button
                            type="button"
                            onClick={() => onOpenSimulation(project)}
                            title="Re-open tectonic drift simulation"
                            className="flex items-center gap-1 rounded-md border border-[#233248] bg-[#111927] px-2.5 py-1.5 text-xs text-[#9BB0CB] hover:border-[#364B6B] hover:text-white transition-colors whitespace-nowrap"
                          >
                            <Orbit className="h-3.5 w-3.5" />
                            Tectonics
                          </button>
                          <button
                            type="button"
                            onClick={() => onDuplicateWorld(project)}
                            title="Duplicate planet"
                            className="rounded-md border border-[#233248] bg-[#111927] p-1.5 text-[#9BB0CB] hover:border-[#364B6B] hover:text-white transition-colors"
                          >
                            <Copy className="h-3.5 w-3.5" />
                          </button>
                          <button
                            type="button"
                            onClick={() => onDeleteWorld(project.config.id)}
                            disabled={worlds.length <= 1}
                            title="Delete planet"
                            className="rounded-md border border-[#233248] bg-[#111927] p-1.5 text-[#9BB0CB] hover:border-[#6B2F37] hover:text-[#F07D7D] transition-colors disabled:opacity-30 disabled:pointer-events-none"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}

                {filtered.length === 0 && (
                  <tr>
                    <td
                      colSpan={7}
                      className="px-4 py-10 text-center text-xs text-[#7286A3]"
                    >
                      No saved worlds match your search.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      </main>
    </div>
  );
};
