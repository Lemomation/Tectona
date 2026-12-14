export type PlanetArchetype =
  | 'terrestrial'
  | 'super-earth'
  | 'ocean-archipelago'
  | 'arid-rift'
  | 'volcanic-young'
  | 'blank-ocean';

export type MapLayerMode =
  | 'terrain'
  | 'atlas'
  | 'temperature'
  | 'precipitation'
  | 'currents'
  | 'plates'
  | 'stress'
  | 'habitability';

export type MapStylePreset =
  | 'realistic'
  | 'flat'
  | 'anime'
  | 'strategy'
  | 'medieval'
  | 'blueprint';

export type ProjectionMode = 'globe' | 'flat2d';

export type CivilizationEra = 'ancient' | 'sail' | 'industrial' | 'modern';

export type SettlementTier = 'hamlet' | 'town' | 'city' | 'metropolis' | 'capital';

export type RoadTier = 'primary' | 'secondary' | 'track';

export type ShippingTier = 'trunk' | 'coastal';

export type EditTool =
  | 'orbit'
  | 'select'
  | 'city'
  | 'raise'
  | 'lower'
  | 'mountain'
  | 'island'
  | 'river'
  | 'flatten'
  | 'smooth'
  | 'crater'
  | 'measure'
  | 'reference';

export type ReferenceBlendMode =
  | 'normal'
  | 'multiply'
  | 'screen'
  | 'overlay'
  | 'difference';

export type ReferenceMappingMode = 'decal' | 'equirect';

export interface ReferenceLayer {
  id: string;
  name: string;
  dataUrl: string;
  aspectRatio: number; // width / height
  centerLat: number; // radians (-PI/2 .. PI/2)
  centerLon: number; // radians (-PI .. PI)
  spanLatRad: number; // angular half-height in radians
  rotationDeg: number; // -180 .. 180
  opacity: number; // 0 .. 1
  visible: boolean;
  locked: boolean;
  blendMode: ReferenceBlendMode;
  mapping: ReferenceMappingMode;
  flipX?: boolean;
  flipY?: boolean;
}

export type EditOpKind =
  | 'raise'
  | 'lower'
  | 'mountain'
  | 'island'
  | 'river'
  | 'flatten'
  | 'smooth'
  | 'crater'
  | 'atoll'
  | 'poly_land'
  | 'poly_sea'
  | 'poly_mountain'
  | 'poly_flatten';

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export interface ClimateConfig {
  axialTiltDeg: number; // 0 to 45
  solarFlux: number; // 0.6 to 1.5
  greenhouse: number; // 0.5 to 1.8
  moisture: number; // 0.3 to 1.8
  seaLevelOffsetKm: number; // -2.5 to +2.5 km
}

export interface PlanetConfig {
  id: string;
  name: string;
  archetype: PlanetArchetype;
  radiusKm: number; // 2400 to 12000
  coreMassFraction: number; // 0.12 to 0.65
  internalHeat: number; // 0.2 to 2.2
  plateCount: number; // 6 to 28
  continentalCrustFrac: number; // 0.12 to 0.72
  oceanCoverage: number; // 0.15 to 0.92
  hotspotCount: number; // 2 to 12
  tectonicAgeMa: number; // 0 to 250 Ma
  seed: number;
  notes: string;
  climate: ClimateConfig;
  mapStyle?: MapStylePreset;
}

export interface GeophysicsMetrics {
  massEarths: number;
  surfaceGravityMs2: number;
  surfaceGravityG: number;
  meanDensityGcm3: number;
  escapeVelocityKms: number;
  innerCoreKm: number;
  outerCoreKm: number;
  mantleKm: number;
  crustKm: number;
  tectonicRegime: string;
  magnetosphere: string;
  maxReliefKm: number;
  surfaceAreaMkm2: number;
}

export interface TectonicPlate {
  id: number;
  name: string;
  seedPoint: Vec3;
  eulerPole: Vec3;
  angularSpeed: number; // rad per 100 Ma
  isContinental: boolean;
  baseElevation: number; // normalized [-1, 1]
  color: [number, number, number];
}

export interface HotspotIsland {
  position: Vec3;
  ageMa: number;
  radiusRad: number;
  heightNorm: number;
  isActive: boolean;
  stage: 'volcano' | 'barrier' | 'atoll' | 'seamount';
}

export interface HotspotChain {
  id: number;
  name: string;
  plumeOrigin: Vec3;
  islands: HotspotIsland[];
}

export interface CoralAtoll {
  id: string;
  position: Vec3;
  outerRadiusRad: number;
  rimWidthRad: number;
  lagoonDepthNorm: number;
  rimHeightNorm: number;
  hasCentralPeak: boolean; // true = Bora Bora barrier reef stage, false = true Darwinian atoll
  peakHeightNorm: number;
  passAngle: number;
  seed: number;
}

export interface RiverSegment {
  p0: Vec3;
  p1: Vec3;
  width0Rad: number;
  width1Rad: number;
  order: number; // Strahler-like discharge rank (1..4)
  minAltitudeKm: number; // LOD visibility threshold
}

export interface Settlement {
  id: string;
  name: string;
  position: Vec3;
  tier: SettlementTier;
  population: number;
  habitability: number; // 0..1
  isPort: boolean;
  harborScore: number; // 0..1
  harborPos?: Vec3; // nearest navigable coastal water point for port piers & sea routing
  urbanRadiusKm: number;
  foundedMode: 'auto' | 'manual';
  siteTraits: string[];
  seed: number;
}

export interface RoadRoute {
  id: string;
  fromId: string;
  toId: string;
  tier: RoadTier;
  waypoints: Vec3[];
  lengthKm: number;
  traffic: number;
}

export interface ShippingRoute {
  id: string;
  fromId: string;
  toId: string;
  tier: ShippingTier;
  waypoints: Vec3[];
  lengthKm: number;
  /** Mean dot product with ocean currents along route (-1 opposing .. +1 favorable tailwind) */
  currentAssist: number;
  bidirectional: boolean;
  traffic: number;
}

export interface CivilizationState {
  era: CivilizationEra;
  density: number; // 0.15..1.0
  autoReroute: boolean;
  settlements: Settlement[];
  roads: RoadRoute[];
  shippingRoutes: ShippingRoute[];
}

export type LassoGeneratePreset =
  | 'island'
  | 'archipelago'
  | 'atoll'
  | 'volcano'
  | 'mountain_range'
  | 'fjord_coast'
  | 'lake_basin'
  | 'canyon_rift'
  | 'crater';

export interface TerrainEditOp {
  id: string;
  kind: EditOpKind;
  /** Start point on unit sphere (Float64 precision) */
  p0: Vec3;
  /** End point on unit sphere (equals p0 for single stamp, or previous point for ribbon stroke) */
  p1: Vec3;
  /** Angular radius in radians (brushKm / planetRadiusKm) */
  radiusRad: number;
  /** Brush radius in km (stored for UI & scale tagging) */
  radiusKm: number;
  /** Signed strength / delta elevation in normalized units (or target elevation for flatten) */
  strength: number;
  /** Surface micro-roughness (0..1) */
  roughness: number;
  /** Deterministic seed for procedural ridge/crater detail inside this edit */
  seed: number;
  /** Optional bookmark label for jumping back to micro edits or generated features */
  label?: string;
  /** Optional shared group ID tying multi-op procedurally generated features into 1 bookmark */
  groupId?: string;
  /** Optional analytical CoralAtoll definition (for true-scale GPU+CPU coral reef atolls) */
  atoll?: CoralAtoll;
  /** Optional closed spherical polygon vertices for lasso selection fill edits */
  polygon?: Vec3[];
  /** Unit centroid of the polygon on the unit sphere */
  polyCenter?: Vec3;
  /** Maximum angular bounding chord radius of polygon from polyCenter */
  polyBoundRad?: number;
  /** Smooth coastal/edge transition width in radians */
  edgeSoftnessRad?: number;
  /** Enclosed physical area in km^2 (for UI display & bookmarks) */
  areaKm2?: number;
  createdAt: number;
}

export interface SavedPlanetProject {
  config: PlanetConfig;
  edits: TerrainEditOp[];
  civilization?: CivilizationState;
  referenceLayers?: ReferenceLayer[];
  updatedAt: number;
  createdAt: number;
}

export interface SurfaceProbe {
  valid: boolean;
  latDeg: number;
  lonDeg: number;
  unitPos: Vec3;
  elevationKm: number;
  temperatureC: number;
  precipitationMm: number;
  biome: string;
  plateName: string;
  crustType: 'Continental' | 'Oceanic';
  stress: number;
  habitability?: number;
  canBePort?: boolean;
}

export interface OverlayToggles {
  atlas: boolean;
  temperature: boolean;
  precipitation: boolean;
  currents: boolean;
  plates: boolean;
  stress: boolean;
  habitability: boolean;
  rivers: boolean;
  settlements: boolean;
  roads: boolean;
  shipping: boolean;
  contours: boolean;
  graticule: boolean;
  plateBoundaries: boolean;
  hotspots: boolean;
  hillshade: boolean;
  autoSpin: boolean;
}

export interface BrushSettings {
  radiusKm: number; // 0.05 km (50 m) to 2500 km
  strength: number; // 0.05 to 1.0
  roughness: number; // 0.0 to 1.0
  autoScaleWithZoom: boolean;
}

export interface MeasurePoint {
  unitPos: Vec3;
  latDeg: number;
  lonDeg: number;
  elevationKm: number;
}

export interface CameraViewState {
  focusLat: number; // radians
  focusLon: number; // radians
  altitudeKm: number; // 0.25 km to 24000 km
}
