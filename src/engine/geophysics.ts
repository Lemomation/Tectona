import type {
  GeophysicsMetrics,
  PlanetArchetype,
  PlanetConfig,
} from '../types/planet';

export interface ArchetypeDefinition {
  id: PlanetArchetype;
  label: string;
  summary: string;
  defaults: Partial<
    Pick<
      PlanetConfig,
      | 'radiusKm'
      | 'coreMassFraction'
      | 'internalHeat'
      | 'plateCount'
      | 'continentalCrustFrac'
      | 'oceanCoverage'
      | 'hotspotCount'
      | 'tectonicAgeMa'
    >
  >;
}

export const PLANET_ARCHETYPES: ArchetypeDefinition[] = [
  {
    id: 'terrestrial',
    label: 'Terrestrial (Earth-like)',
    summary: 'Balanced silicate mantle, active subduction zones, diverse continents and volcanic arcs.',
    defaults: {
      radiusKm: 6371,
      coreMassFraction: 0.325,
      internalHeat: 1.0,
      plateCount: 16,
      continentalCrustFrac: 0.34,
      oceanCoverage: 0.69,
      hotspotCount: 6,
      tectonicAgeMa: 110,
    },
  },
  {
    id: 'super-earth',
    label: 'Super-Earth',
    summary: 'High-gravity dense lithosphere with rapid mantle convection, broad shelves, and massive fold belts.',
    defaults: {
      radiusKm: 9200,
      coreMassFraction: 0.38,
      internalHeat: 1.45,
      plateCount: 22,
      continentalCrustFrac: 0.44,
      oceanCoverage: 0.58,
      hotspotCount: 9,
      tectonicAgeMa: 145,
    },
  },
  {
    id: 'ocean-archipelago',
    label: 'Archipelago Ocean World',
    summary: 'Dominated by deep oceanic crust punctuated by curved subduction island arcs and long plume chains.',
    defaults: {
      radiusKm: 6850,
      coreMassFraction: 0.28,
      internalHeat: 1.25,
      plateCount: 18,
      continentalCrustFrac: 0.16,
      oceanCoverage: 0.86,
      hotspotCount: 10,
      tectonicAgeMa: 95,
    },
  },
  {
    id: 'arid-rift',
    label: 'Arid Rift World',
    summary: 'Low ocean volume exposing deep continental basins, wide rift valleys, and high ancient shields.',
    defaults: {
      radiusKm: 5200,
      coreMassFraction: 0.26,
      internalHeat: 0.85,
      plateCount: 12,
      continentalCrustFrac: 0.62,
      oceanCoverage: 0.28,
      hotspotCount: 4,
      tectonicAgeMa: 175,
    },
  },
  {
    id: 'volcanic-young',
    label: 'Young Tectonic World',
    summary: 'Elevated internal heat driving vigorous plate drift, towering volcanic arcs, and deep trenches.',
    defaults: {
      radiusKm: 6100,
      coreMassFraction: 0.35,
      internalHeat: 1.85,
      plateCount: 20,
      continentalCrustFrac: 0.28,
      oceanCoverage: 0.64,
      hotspotCount: 11,
      tectonicAgeMa: 65,
    },
  },
  {
    id: 'blank-ocean',
    label: 'Blank World (Open Ocean)',
    summary: 'Pristine global ocean canvas with zero pre-generated landmasses—build continents, archipelagos, and coral reefs from scratch.',
    defaults: {
      radiusKm: 6371,
      coreMassFraction: 0.325,
      internalHeat: 1.0,
      plateCount: 8,
      continentalCrustFrac: 0.0,
      oceanCoverage: 1.0,
      hotspotCount: 0,
      tectonicAgeMa: 0,
    },
  },
];

export function createDefaultPlanetConfig(
  overrides?: Partial<PlanetConfig>,
): PlanetConfig {
  const id =
    overrides?.id ??
    `world_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
  return {
    id,
    name: 'Aurelia',
    archetype: 'terrestrial',
    radiusKm: 6371,
    coreMassFraction: 0.325,
    internalHeat: 1.0,
    plateCount: 16,
    continentalCrustFrac: 0.34,
    oceanCoverage: 0.69,
    hotspotCount: 6,
    tectonicAgeMa: 110,
    seed: 4829173,
    notes:
      'Active convergent margins along the eastern oceanic basin forming curved volcanic island arcs and high alpine fold belts.',
    climate: {
      axialTiltDeg: 23.4,
      solarFlux: 1.0,
      greenhouse: 1.0,
      moisture: 1.0,
      seaLevelOffsetKm: 0.0,
    },
    mapStyle: 'realistic',
    ...overrides,
  };
}

/**
 * Computes physically grounded interior differentiation & surface geophysics.
 */
export function computeGeophysics(config: PlanetConfig): GeophysicsMetrics {
  const rEarth = 6371;
  const rRatio = config.radiusKm / rEarth;

  // Approximate uncompressed + self-compressed density from silicate (4.05) + iron-nickel core (10.8)
  const cmf = Math.max(0.1, Math.min(0.7, config.coreMassFraction));
  const baseDensity = 1.0 / ((1 - cmf) / 4.25 + cmf / 11.4);
  const compressionFactor = 1 + 0.14 * Math.pow(rRatio, 1.35) - 0.14;
  const meanDensityGcm3 = baseDensity * compressionFactor;

  const volumeM3 = (4 / 3) * Math.PI * Math.pow(config.radiusKm * 1000, 3);
  const densityKgM3 = meanDensityGcm3 * 1000;
  const massKg = volumeM3 * densityKgM3;
  const earthMassKg = 5.9722e24;
  const massEarths = massKg / earthMassKg;

  const G = 6.6743e-11;
  const rM = config.radiusKm * 1000;
  const surfaceGravityMs2 = (G * massKg) / (rM * rM);
  const surfaceGravityG = surfaceGravityMs2 / 9.80665;
  const escapeVelocityKms = Math.sqrt((2 * G * massKg) / rM) / 1000;

  // Core radius fraction scales roughly with CMF^(1/3) adjusted for density contrast
  const coreRadiusFrac = Math.pow(
    (cmf * meanDensityGcm3) / 10.6,
    1 / 3,
  );
  const totalCoreKm = Math.min(
    config.radiusKm * 0.78,
    config.radiusKm * coreRadiusFrac,
  );

  // Inner solid core shrinks slightly when internal heat is very high
  const solidFrac = Math.max(
    0.18,
    Math.min(0.55, 0.38 - (config.internalHeat - 1.0) * 0.1),
  );
  const innerCoreKm = totalCoreKm * solidFrac;
  const outerCoreKm = Math.max(0, totalCoreKm - innerCoreKm);

  const crustKm = Math.max(
    18,
    Math.min(95, 38 / Math.max(0.45, surfaceGravityG) + (1.2 - config.internalHeat) * 8),
  );
  const mantleKm = Math.max(200, config.radiusKm - totalCoreKm - crustKm);

  // Tectonic regime classification
  let tectonicRegime = 'Active Plate Tectonics';
  if (config.internalHeat < 0.48) {
    tectonicRegime = 'Stagnant Lid (Low Drift)';
  } else if (config.internalHeat > 1.65) {
    tectonicRegime = 'Hyper-Mobile Subduction';
  } else if (surfaceGravityG > 1.5) {
    tectonicRegime = 'High-Stress Super-Tectonics';
  }

  let magnetosphere = 'Active Dynamo';
  if (outerCoreKm < 550 || config.internalHeat < 0.4) {
    magnetosphere = 'Weak / Remnant Field';
  } else if (outerCoreKm > 2400 && config.internalHeat > 1.1) {
    magnetosphere = 'Strong Dipolar Dynamo';
  }

  // Maximum topographic relief inversely scales with gravity (Mars ~24km, Earth ~10km)
  const maxReliefKm = Math.max(
    4.5,
    Math.min(22.0, (10.2 / Math.pow(surfaceGravityG, 0.72)) * (0.85 + 0.15 * config.internalHeat)),
  );

  const surfaceAreaMkm2 = (4 * Math.PI * config.radiusKm * config.radiusKm) / 1e6;

  return {
    massEarths,
    surfaceGravityMs2,
    surfaceGravityG,
    meanDensityGcm3,
    escapeVelocityKms,
    innerCoreKm,
    outerCoreKm,
    mantleKm,
    crustKm,
    tectonicRegime,
    magnetosphere,
    maxReliefKm,
    surfaceAreaMkm2,
  };
}
