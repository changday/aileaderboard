export type ModelLifecycleStatus = "active" | "preview" | "retired" | "deprecated";
export type ModelAccessType =
  | "open-weights"
  | "restricted-weights"
  | "open-pending"
  | "api-only";
export type BenchmarkDirection = "higher" | "lower";
export type BenchmarkStatus = "frontier" | "saturated" | "niche";

export type CoreRankingDomainSlug =
  | "reasoning"
  | "coding"
  | "agentic"
  | "math"
  | "knowledge"
  | "science";

export type ExtendedRankingDomainSlug =
  | "multimodal"
  | "long-context"
  | "writing"
  | "professional"
  | "cybersecurity";

export type RankingDomainSlug = CoreRankingDomainSlug | ExtendedRankingDomainSlug;

export interface DatasetModel {
  slug: string;
  name: string;
  providerSlug: string;
  providerName: string;
  lifecycleStatus: ModelLifecycleStatus;
  accessType: ModelAccessType;
  releaseDate?: string;
}

export interface DatasetBenchmark {
  slug: string;
  shortName: string;
  family: string;
  category: string;
  subcategory: string;
  metricUnit: string;
  metricDirection: BenchmarkDirection;
  benchmarkStatus: BenchmarkStatus;
  domains: Partial<Record<RankingDomainSlug, number>>;
  excluded: boolean;
  paperUrl?: string;
  leaderboardUrl?: string;
}

export interface DatasetScore {
  modelSlug: string;
  benchmarkSlug: string;
  score: number;
  sourceUrl?: string;
}

export interface MethodologyDataset {
  models: DatasetModel[];
  benchmarks: DatasetBenchmark[];
  scores: DatasetScore[];
}

export interface RankingDomainConfig {
  slug: RankingDomainSlug;
  name: string;
  shortName: string;
  isCore: boolean;
  defaultWeight: number;
  accent: string;
}

export interface RankingBenchmarkAudit {
  slug: string;
  shortName: string;
  family: string;
  category: string;
  subcategory: string;
  membership: number;
  modelCount: number;
  metricUnit: string;
  metricDirection: BenchmarkDirection;
  isSaturated: boolean;
  saturationFactor: number;
  spearmanRho: number;
  frontierSpearmanRho: number | null;
  reliabilityWeight: number;
  /** Prior weight share among all benchmarks active in this domain */
  priorShare: number;
}

export interface RankingModelRow {
  modelSlug: string;
  modelName: string;
  providerSlug: string;
  providerName: string;
  accessType: ModelAccessType;
  lifecycleStatus: ModelLifecycleStatus;
  releaseDate: string;
  rank: number;
  score: number;
  z: number;
  zSe: number;
  ci95: number;
  families: number;
  benchmarks: number;
  opponents: number;
  overallRank: number | null;
}

export interface DomainSparseEntry {
  /** Index in DomainSparseData.models */
  m: number;
  /** Index in DomainSparseData.benchmarks */
  b: number;
  /** Normalized [0, 1] score */
  s: number;
  /** Raw reported score */
  raw: number;
}

export interface DomainSparseModel {
  slug: string;
  name: string;
  providerSlug: string;
  providerName: string;
  accessType: ModelAccessType;
  lifecycleStatus: ModelLifecycleStatus;
  families: number;
}

export interface DomainSparseBenchmark {
  slug: string;
  shortName: string;
  family: string;
  unit: string;
  direction: BenchmarkDirection;
  membership: number;
  saturationFactor: number;
  tanhScale: number;
  reliabilityWeight: number;
  modelCount: number;
}

export interface DomainSparseData {
  domain: RankingDomainSlug;
  mu: number;
  sd: number;
  defaultMinFamilies: number;
  models: DomainSparseModel[];
  benchmarks: DomainSparseBenchmark[];
  /** Pass 1 baseline theta per model index (used for local-kernel Fisher normalization) */
  pass1Theta: number[];
  /** Baseline theta per model index */
  baseTheta: number[];
  /** Baseline score per model index */
  baseScores: number[];
  /** Baseline rank per model index */
  baseRanks: number[];
  /** Observed sparse entries (m, b, s, raw) */
  entries: DomainSparseEntry[];
}

export interface DomainRankingDetail {
  config: RankingDomainConfig;
  defaultMinFamilies: number;
  modelCount: number;
  rankedModelCount: number;
  activeRankedCount: number;
  benchmarkCount: number;
  familyCount: number;
  rows: RankingModelRow[];
  audits: RankingBenchmarkAudit[];
  sparse: DomainSparseData;
}

export interface RankingDomainSummary {
  config: RankingDomainConfig;
  defaultMinFamilies: number;
  modelCount: number;
  rankedModelCount: number;
  activeRankedCount: number;
  benchmarkCount: number;
  familyCount: number;
  topActiveRows: RankingModelRow[];
}

export interface OverallDomainSlice {
  rank: number;
  score: number;
  z: number;
  zSe: number;
  ci95: number;
  families: number;
  benchmarks: number;
}

export interface OverallRankingRow {
  modelSlug: string;
  modelName: string;
  providerSlug: string;
  providerName: string;
  accessType: ModelAccessType;
  lifecycleStatus: ModelLifecycleStatus;
  releaseDate: string;
  rank: number;
  score: number;
  z: number;
  zSe: number;
  ci95: number;
  coveredDomains: number;
  minFamiliesInCovered: number;
  totalBenchmarks: number;
  domains: Partial<Record<CoreRankingDomainSlug, OverallDomainSlice>>;
}

export interface RankingsSnapshot {
  algorithmVersion: string;
  generatedAt: string;
  totalModelsEvaluated: number;
  totalBenchmarksUsed: number;
  totalFamiliesUsed: number;
  totalObservations: number;
  overallFullCoverageCount: number;
  overallNearFullCoverageCount: number;
  overallBroadCoverageCount: number;
  overallRows: OverallRankingRow[];
  domainSummaries: RankingDomainSummary[];
  domains: Record<RankingDomainSlug, DomainRankingDetail>;
}

export interface RulerPreference {
  id: string;
  aSlug: string;
  bSlug: string;
  relation: "stronger" | "tie";
  confidence: number;
  gap: number | null;
}

export interface RulerFitOptions {
  lambda?: number;
  maxIterations?: number;
}

export interface RulerPreferenceAudit {
  id: string;
  aSlug: string;
  bSlug: string;
  relation: "stronger" | "tie";
  confidence: number;
  targetGap: number | null;
  beforeGap: number;
  afterGap: number;
  loss: number;
  sharedBenchmarks: number;
}

export interface RulerFamilyWeightAudit {
  family: string;
  benchmarks: string[];
  priorShare: number;
  share: number;
  multiplier: number;
}

export interface RulerFitResult {
  status: "converged" | "iteration_limit" | "line_search_stopped" | "baseline";
  iterations: number;
  loss: number;
  preferenceLoss: number;
  regularization: number;
  klDivergence: number;
  effectiveFamiliesBefore: number;
  effectiveFamiliesAfter: number;
  scoresBySlug: Record<
    string,
    { score: number; rank: number; oldScore: number; oldRank: number; delta: number }
  >;
  familyWeights: RulerFamilyWeightAudit[];
  preferences: RulerPreferenceAudit[];
}

export interface OverallRulerResult {
  status: "converged" | "iteration_limit" | "line_search_stopped" | "baseline";
  iterations: number;
  weights: Record<CoreRankingDomainSlug, number>;
  klDivergence: number;
  preferences: RulerPreferenceAudit[];
}

export interface HeadToHeadRecord {
  benchmarkSlug: string;
  shortName: string;
  family: string;
  unit: string;
  direction: BenchmarkDirection;
  rawA: number;
  rawB: number;
  normA: number;
  normB: number;
  winner: "a" | "b" | "tie";
}

export interface HeadToHeadSummary {
  aWins: number;
  bWins: number;
  ties: number;
  records: HeadToHeadRecord[];
}
