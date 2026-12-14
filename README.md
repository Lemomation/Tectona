<div align="center">
  <img src="./public/favicon.svg" width="96" height="96" alt="Tectona Icon" />
  <h1>Tectona</h1>
  <p><strong>Mathematical planetary tectonics simulator &amp; infinite-zoom worldbuilding globe editor.</strong></p>

  <p>
    <a href="https://github.com/Lemomation"><img src="https://img.shields.io/badge/Author-Lemomation-154759?style=for-the-badge&logo=github&logoColor=A7EFFF" alt="GitHub - Lemomation" /></a>
    <a href="https://ko-fi.com/lemomation"><img src="https://img.shields.io/badge/Support%20on-Ko--fi-27697D?style=for-the-badge&logo=ko-fi&logoColor=A7EFFF" alt="Support on Ko-fi" /></a>
  </p>

  <p>
    <img src="https://img.shields.io/badge/React-19-20232A?style=flat-square&logo=react&logoColor=61DAFB" alt="React 19" />
    <img src="https://img.shields.io/badge/TypeScript-Strict-3178C6?style=flat-square&logo=typescript&logoColor=white" alt="TypeScript" />
    <img src="https://img.shields.io/badge/Three.js-WebGL2%20%2F%20GLSL-000000?style=flat-square&logo=threedotjs&logoColor=white" alt="Three.js WebGL2" />
    <img src="https://img.shields.io/badge/Vite-8-646CFF?style=flat-square&logo=vite&logoColor=white" alt="Vite" />
    <img src="https://img.shields.io/badge/Tailwind%20CSS-4-06B6D4?style=flat-square&logo=tailwindcss&logoColor=white" alt="Tailwind CSS" />
  </p>
</div>

---

## Overview

**Tectona** is an interactive planetary generator and multi-scale map editor built for worldbuilders, cartographers, and sci-fi/fantasy creators. Start by configuring a planet's physical structure, watch tectonic plates collide and drift in real time (or launch straight into a **Blank Ocean Canvas**), freeze any geological epoch, and sculpt landmasses seamlessly from orbital altitude all the way down to **50 m sub-kilometer detail**—in both **3D Globe** and **2D Equirectangular Map** views.

---

## Key Features

* **Planetary Formation & Archetypes**
  Configure radius, core/mantle structure, gravity, sea level, axial tilt, solar flux, greenhouse warming, and moisture across presets including *Earth-like*, *Supercontinent*, *Archipelago*, *Arid*, *Ice World*, and **Blank Ocean Canvas** for building worlds completely from scratch.
* **Interactive 3D Tectonic Simulation**
  Simulate drifting lithospheric plates with convergent mountain ranges, subduction trenches, rift valleys, and hotspot island chains, then freeze any epoch (in Ma) to enter the editor.
* **Infinite-Zoom Terrain Sculpting**
  Scale-independent analytic brushes (`Raise`, `Lower`, `Ridge`, `Island`, `Canyon`, `Flatten`, `Smooth`, `Crater`) that maintain crisp, camera-invariant coastlines from continental scale (`2,400 km`) down to local landforms (`50 m`).
* **Lasso Selection & Procedural Feature Generation**
  Draw freehand lasso regions on the globe or 2D map to fill landmass, carve seas/lakes, raise mountains, flatten plateaus, or **auto-generate** realistic features with live preview & instant re-roll:
  * *Island*, *Archipelago*, *True-Scale Coral Atoll* (5–42 km Darwinian barrier reefs & lagoons), *Volcano*, *Mountain Range*, *Fjord Coast*, *Lake / Sea*, *Rift Canyon*, and *Impact Crater*.
* **Dynamic Climate, Rivers & Adaptive Ocean Currents**
  Automatically computes wind belts, precipitation, biomes, dendritic river basins, habitability maps, and **ocean gyres/currents that recalculate around your custom-sculpted landmasses**.
* **Civilization, Ports & Trade Routing**
  Found or auto-populate settlements across four historical eras (*Ancient*, *Sail*, *Industrial*, *Modern*) with overland roads and sea-hugging maritime shipping lanes that navigate cleanly around coastlines.
* **Reference Layer Overlay**
  Import custom PNG/JPG/WebP reference maps directly onto the globe or 2D canvas with live drag positioning, scaling, rotation, blend, and opacity controls.
* **Cartographic Data Layers & Measurement**
  Switch between *Realistic*, *Atlas*, *Habitability*, *Currents*, *Temperature*, *Precipitation*, *Plates*, and *Tectonic Stress* modes, toggle hillshade, contours, lat/lon graticules, and trace geodesic distance & elevation cross-sections.
* **Local-First World Gallery & JSON Portability**
  Save multiple worlds locally, duplicate worlds, or export/import portable JSON project files. Includes an automatic **Software 2D fallback renderer** when WebGL2 is unavailable.

---

## How It Works Under the Hood

1. **Float64-Recentered Precision:** Camera coordinates, brush strokes, analytical polygons, rivers, and coral atolls are recentered around the focus point in 64-bit floating-point math on the CPU before uploading to GPU `RGBA32F` DataTextures—eliminating 32-bit jitter even at 50 m zoom.
2. **Two-Pass WebGL2 / GLSL ES 3.00 Pipeline:**
   * **Pass 1 (`Elevation`):** Evaluates bicubic tectonic fields, multi-octave procedural relief, sparse brush edits, flat zero-nesting polygon SDFs with O(1) bounding-sphere skipping, and Darwinian coral atolls into a full-precision floating-point elevation buffer.
   * **Pass 2 (`Surface & Shading`):** Derives per-pixel normals, hillshading, biomes, coastal beaches, micro-scale forests, rivers, ocean currents, and cartographic contours directly from the Pass 1 buffer.
3. **CPU/GPU Surface Parity:** Shared spherical math and analytical evaluators ensure cursor elevation readouts, settlement sea-level checks, trade route pathfinding, and dynamic ocean currents match the rendered terrain.

---

## Controls & Shortcuts

| Key / Input | Action |
| :--- | :--- |
| **Left-drag** (Orbit tool) / **Middle or Right-drag** | Orbit globe / pan 2D map |
| **Mouse Wheel** | Smooth zoom (orbital to sub-km) |
| `V` | Orbit / Pan |
| `C` | City placement & inspector |
| `A` | Lasso selection & procedural Generate |
| `U` | Measure distance & elevation profile |
| `R` / `L` | Raise / Lower terrain brush |
| `M` / `I` | Ridge / Volcanic Island brush |
| `W` / `F` / `S` / `K` | Canyon / Flatten / Smooth / Crater brush |
| `Ctrl + Z` / `Ctrl + Y` | Undo / Redo terrain edit |

---

## Running From Source

### Prerequisites
* **Node.js** 18+ and **npm** (or **bun**)

### Quick Start

```bash
git clone https://github.com/Lemomation/tectona.git
cd tectona
npm install
npm run dev
```

Open **`http://localhost:3000`** in your browser.

### Useful Scripts

```bash
npm run dev      # Start local dev server on port 3000
npm run build    # Production bundle via Vite
npm run preview  # Preview production build locally
npm run lint     # TypeScript type-check (tsc --noEmit)
```

---

## Author & Links

Made by **Layla** ([@Lemomation](https://github.com/Lemomation)).

* **GitHub:** [github.com/Lemomation](https://github.com/Lemomation)
* **Support Development:** [ko-fi.com/lemomation](https://ko-fi.com/lemomation)
* **Other Projects:** [IntenseRP Next v2 (`Lemomation/irn`)](https://github.com/Lemomation/irn)
