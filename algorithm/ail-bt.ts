import {
  ALL_RANKING_DOMAIN_SLUGS,
  CORE_DOMAIN_SLUGS,
  getBenchmarkDomainMemberships,
  getDefaultDomainMinFamilies,
  inferBenchmarkFamily,
  RANKING_DOMAIN_MAP,
  RANKING_DOMAINS,
} from "./domains.ts";
import type {
  BenchmarkDirection,
  CoreRankingDomainSlug,
  DatasetBenchmark,
  DatasetModel,
  DomainRankingDetail,
  DomainSparseBenchmark,
  DomainSparseData,
  DomainSparseEntry,
  DomainSparseModel,
  HeadToHeadRecord,
  HeadToHeadSummary,
  MethodologyDataset,
  ModelLifecycleStatus,
  OverallDomainSlice,
  OverallRankingRow,
  OverallRulerResult,
  RankingBenchmarkAudit,
  RankingDomainSlug,
  RankingDomainSummary,
  RankingModelRow,
  RankingsSnapshot,
  RulerFitOptions,
  RulerFitResult,
  RulerPreference,
  RulerPreferenceAudit,
} from "./types.ts";

/* ------------------------------------------------------------------ */
/* Hyperparameters of AIL-BT v2.0                                      */
/* ------------------------------------------------------------------ */

export const AIL_BT_ALGORITHM_VERSION = "AIL-BT v2.0";
export const AIL_PAIR_SCALE = 12.0;
export const AIL_BT_PRIOR = 0.06;
export const AIL_TANH_SCALE = 0.1;
export const AIL_TIE_BASE_MASS = 0.2;
export const AIL_SIGMOID_A = 0.85;
export const AIL_SIGMOID_B = 0.85;
export const AIL_SATURATION_LOG_K = 6.0;
export const AIL_TOP_SPREAD_K = 15;
export const AIL_ADAPTIVE_TANH_MULT = 0.45;
export const AIL_ADAPTIVE_TANH_MIN = 0.008;
export const AIL_ADAPTIVE_TANH_MAX = 0.04;
export const AIL_FISHER_DEG_FLOOR = 4.0;
export const AIL_SMALL_TABLE_REF = 16.0;
export const AIL_FISHER_MAX_DIVISOR = 6.0;
export const AIL_LOCAL_KERNEL_BASE = 0.06;
export const AIL_FRONTIER_COHORT_SIZE = 20;

/* ------------------------------------------------------------------ */
/* Math & numerical primitives                                         */
/* ------------------------------------------------------------------ */

function sigmoid(x: number): number {
  return x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x));
}

function softplus(x: number): number {
  return Math.max(x, 0) + Math.log1p(Math.exp(-Math.abs(x)));
}

export function thetaZToDisplayScore(z: number): number {
  return 100 * sigmoid(AIL_SIGMOID_A * z - AIL_SIGMOID_B);
}

function displayScoreSeFromZ(score: number, zSe: number): number {
  return AIL_SIGMOID_A * score * (1 - score / 100) * zSe;
}

function dotArr(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < a.length; i += 1) s += a[i]! * b[i]!;
  return s;
}

function maxAbsArr(a: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < a.length; i += 1) {
    const v = Math.abs(a[i]!);
    if (v > s) s = v;
  }
  return s;
}

function spearmanCorrelation(xs: number[], ys: number[]): number {
  const m = xs.length;
  if (m < 5 || m !== ys.length) return 0.7;

  const computeRanks = (arr: number[]): Float64Array => {
    const indexed = arr.map((v, i) => ({ v, i })).sort((a, b) => a.v - b.v);
    const ranks = new Float64Array(m);
    let i = 0;
    while (i < m) {
      let j = i;
      while (j + 1 < m && indexed[j + 1]!.v === indexed[i]!.v) j += 1;
      const avgRank = (i + j) / 2 + 1;
      for (let k = i; k <= j; k += 1) {
        ranks[indexed[k]!.i] = avgRank;
      }
      i = j + 1;
    }
    return ranks;
  };

  const rx = computeRanks(xs);
  const ry = computeRanks(ys);
  const mean = (m + 1) / 2;
  let num = 0;
  let dx = 0;
  let dy = 0;
  for (let i = 0; i < m; i += 1) {
    const a = rx[i]! - mean;
    const b = ry[i]! - mean;
    num += a * b;
    dx += a * a;
    dy += b * b;
  }
  return dx > 0 && dy > 0 ? num / Math.sqrt(dx * dy) : 0;
}

/* ------------------------------------------------------------------ */
/* Score Normalization & Adaptive Soft-Win Temperature                 */
/* ------------------------------------------------------------------ */

export interface NormalizedBenchmarkScores {
  normMap: Map<number, number>;
  saturationFactor: number;
  isSaturated: boolean;
  topSd: number;
  tanhScale: number;
}

export function normalizeBenchmarkScores(
  rawScoresByModel: Map<number, number>,
  direction: BenchmarkDirection,
  declaredStatus?: string,
): NormalizedBenchmarkScores {
  const normMap = new Map<number, number>();
  if (rawScoresByModel.size === 0) {
    return {
      normMap,
      saturationFactor: 0,
      isSaturated: false,
      topSd: 0,
      tanhScale: AIL_TANH_SCALE,
    };
  }

  const orientedVals = Array.from(rawScoresByModel.values()).map((v) =>
    direction === "lower" ? -v : v,
  );
  const sorted = [...orientedVals].sort((a, b) => a - b);
  const min = sorted[0]!;
  const max = sorted[sorted.length - 1]!;
  const quantile = (p: number) =>
    sorted[Math.min(sorted.length - 1, Math.max(0, Math.floor(p * (sorted.length - 1))))]!;

  const isPctLike = direction === "higher" && min >= 0 && max <= 100.5 && max > 1.5;
  const isUnit01 = direction === "higher" && min >= 0 && max <= 1.05;
  let saturationFactor = 0;

  if (isPctLike || isUnit01) {
    const scale = isPctLike ? 100 : 1;
    const q95 = quantile(0.95) / scale;
    const q98 = quantile(0.98) / scale;
    const q85 = quantile(0.85) / scale;
    const autoSat =
      q95 >= 0.9 && q98 - q85 <= 0.08 ? Math.min(1, (q95 - 0.85) / 0.12) : 0;
    saturationFactor =
      declaredStatus === "saturated" ? Math.max(0.65, autoSat) : autoSat;

    for (const [modelIdx, raw] of rawScoresByModel.entries()) {
      let x = Math.max(0, Math.min(1, raw / scale));
      if (saturationFactor > 0 && x > 0.8) {
        const excess = x - 0.8;
        const c = AIL_SATURATION_LOG_K * saturationFactor;
        x = 0.8 + Math.log1p(c * excess) / c;
      }
      normMap.set(modelIdx, x);
    }
  } else {
    const p5 = quantile(0.05);
    const p95 = quantile(0.95);
    const med = quantile(0.5);
    const iqr = Math.max(1e-6, quantile(0.75) - quantile(0.25));
    const span = Math.max(iqr * 1.8, p95 - p5, 1e-6);

    for (const [modelIdx, raw] of rawScoresByModel.entries()) {
      const v = direction === "lower" ? -raw : raw;
      const z = (v - med) / (span * 0.45);
      normMap.set(modelIdx, 1 / (1 + Math.exp(-z)));
    }
  }

  // Calibrate soft-win temperature to top-15 frontier spread so large tables with 0-score tails
  // do not compress frontier victories into ties.
  const normValsDesc = Array.from(normMap.values()).sort((a, b) => b - a);
  const topSlice = normValsDesc.slice(0, Math.min(AIL_TOP_SPREAD_K, normValsDesc.length));
  const topMean = topSlice.reduce((s, v) => s + v, 0) / topSlice.length;
  const topSd = Math.sqrt(
    topSlice.reduce((s, v) => s + (v - topMean) ** 2, 0) / topSlice.length,
  );
  const tanhScale =
    normValsDesc.length >= 4 && topSd > 1e-6
      ? Math.max(
          AIL_ADAPTIVE_TANH_MIN,
          Math.min(AIL_ADAPTIVE_TANH_MAX, AIL_ADAPTIVE_TANH_MULT * topSd),
        )
      : AIL_TANH_SCALE;

  return {
    normMap,
    saturationFactor,
    isSaturated: saturationFactor >= 0.25,
    topSd,
    tanhScale,
  };
}

/* ------------------------------------------------------------------ */
/* Bradley-Terry Graph Solver (Newton-PCG + Projected Laplace SE)      */
/* ------------------------------------------------------------------ */

interface PairwiseEdge {
  u: number;
  v: number;
  ea: number;
  ep: number;
}

interface BtGraphEvaluation {
  val: number;
  grad: Float64Array;
  diag: Float64Array;
  h: Float64Array;
}

function solvePCG(
  n: number,
  ei: Uint32Array,
  ej: Uint32Array,
  h: Float64Array,
  diag: Float64Array,
  b: Float64Array,
  tol = 1e-9,
  x0: Float64Array | null = null,
): Float64Array {
  const x = new Float64Array(n);
  const r = Float64Array.from(b);
  const z = new Float64Array(n);
  const p = new Float64Array(n);
  const ap = new Float64Array(n);

  const bn = Math.sqrt(dotArr(b, b));
  if (bn === 0) return x;

  if (x0) {
    x.set(x0);
    for (let i = 0; i < n; i += 1) ap[i] = diag[i]! * x[i]!;
    for (let k = 0; k < h.length; k += 1) {
      const u = ei[k]!;
      const v = ej[k]!;
      const w = h[k]!;
      ap[u] -= w * x[v]!;
      ap[v] -= w * x[u]!;
    }
    for (let i = 0; i < n; i += 1) r[i] -= ap[i]!;
    if (Math.sqrt(dotArr(r, r)) <= tol * Math.max(bn, 1e-10)) return x;
  }

  for (let i = 0; i < n; i += 1) {
    const inv = 1 / Math.max(1e-12, diag[i]!);
    z[i] = r[i]! * inv;
    p[i] = z[i]!;
  }
  let rz = dotArr(r, z);

  const maxIters = Math.max(120, n * 2);
  for (let it = 0; it < maxIters; it += 1) {
    for (let i = 0; i < n; i += 1) ap[i] = diag[i]! * p[i]!;
    for (let k = 0; k < h.length; k += 1) {
      const u = ei[k]!;
      const v = ej[k]!;
      const w = h[k]!;
      ap[u] -= w * p[v]!;
      ap[v] -= w * p[u]!;
    }
    const den = dotArr(p, ap);
    if (!(den > 0)) break;
    const alpha = rz / den;
    let rn = 0;
    for (let i = 0; i < n; i += 1) {
      x[i] += alpha * p[i]!;
      r[i] -= alpha * ap[i]!;
      rn += r[i]! * r[i]!;
    }
    if (Math.sqrt(rn) <= tol * Math.max(bn, 1e-10)) return x;
    let nextRz = 0;
    for (let i = 0; i < n; i += 1) {
      z[i] = r[i]! / Math.max(1e-12, diag[i]!);
      nextRz += r[i]! * z[i]!;
    }
    const beta = nextRz / Math.max(1e-30, rz);
    for (let i = 0; i < n; i += 1) p[i] = z[i]! + beta * p[i]!;
    rz = nextRz;
  }

  return x;
}

function evaluateBtGraph(
  n: number,
  ei: Uint32Array,
  ej: Uint32Array,
  ea: Float64Array,
  ep: Float64Array,
  theta: Float64Array,
  prior = AIL_BT_PRIOR,
): BtGraphEvaluation {
  const grad = new Float64Array(n);
  const diag = new Float64Array(n).fill(prior);
  const h = new Float64Array(ei.length);

  let val = 0.5 * prior * dotArr(theta, theta);
  for (let i = 0; i < n; i += 1) grad[i] = prior * theta[i]!;

  for (let k = 0; k < ei.length; k += 1) {
    const i = ei[k]!;
    const j = ej[k]!;
    const d = theta[i]! - theta[j]!;
    const ex = Math.exp(-Math.abs(d));
    const l = Math.log1p(ex);
    const p = d >= 0 ? 1 / (1 + ex) : ex / (1 + ex);
    const g = ea[k]! * p - ep[k]!;
    val +=
      ep[k]! * (Math.max(-d, 0) + l) +
      (ea[k]! - ep[k]!) * (Math.max(d, 0) + l);
    grad[i] += g;
    grad[j] -= g;
    h[k] = ea[k]! * p * (1 - p);
    diag[i] += h[k]!;
    diag[j] += h[k]!;
  }

  return { val, grad, diag, h };
}

function solveBtGraph(
  n: number,
  edges: PairwiseEdge[],
  refMask: Uint8Array | null,
  initialTheta: Float64Array | null = null,
  computeSe = true,
): {
  theta: Float64Array;
  se: Float64Array;
  ei: Uint32Array;
  ej: Uint32Array;
  ea: Float64Array;
  ep: Float64Array;
  evalTerm: BtGraphEvaluation;
} {
  const ei = new Uint32Array(edges.length);
  const ej = new Uint32Array(edges.length);
  const ea = new Float64Array(edges.length);
  const ep = new Float64Array(edges.length);
  for (let k = 0; k < edges.length; k += 1) {
    ei[k] = edges[k]!.u;
    ej[k] = edges[k]!.v;
    ea[k] = edges[k]!.ea;
    ep[k] = edges[k]!.ep;
  }

  let theta = initialTheta ? Float64Array.from(initialTheta) : new Float64Array(n);
  let evalTerm = evaluateBtGraph(n, ei, ej, ea, ep, theta);

  for (let it = 0; it < 55; it += 1) {
    const gmax = maxAbsArr(evalTerm.grad);
    if (gmax < 2e-8) break;
    const pcgTol = Math.max(1e-10, Math.min(1e-3, gmax));
    const step = solvePCG(n, ei, ej, evalTerm.h, evalTerm.diag, evalTerm.grad, pcgTol);
    const dec = dotArr(step, evalTerm.grad);
    let rate = 1;
    let next = theta;
    let nt = evalTerm;
    for (let trial = 0; trial < 32; trial += 1) {
      next = Float64Array.from(theta, (x, idx) => x - rate * step[idx]!);
      nt = evaluateBtGraph(n, ei, ej, ea, ep, next);
      if (nt.val <= evalTerm.val - 1e-4 * rate * dec + 1e-9) break;
      rate *= 0.5;
    }
    theta = next;
    evalTerm = nt;
  }

  const se = new Float64Array(n);
  if (computeSe && refMask && n > 0) {
    let refCount = 0;
    for (let i = 0; i < n; i += 1) if (refMask[i]) refCount += 1;
    if (refCount === 0) refCount = n;
    const eR = new Float64Array(n);
    for (let i = 0; i < n; i += 1) {
      eR[i] = (refMask[i] ? 1 : 0) / refCount;
    }
    const cVec = solvePCG(n, ei, ej, evalTerm.h, evalTerm.diag, eR, 1e-9);
    const eRc = dotArr(eR, cVec);

    if (n <= 450) {
      const H = new Float64Array(n * n);
      for (let i = 0; i < n; i += 1) H[i * n + i] = evalTerm.diag[i]!;
      for (let k = 0; k < edges.length; k += 1) {
        const u = ei[k]!;
        const v = ej[k]!;
        H[u * n + v] -= evalTerm.h[k]!;
        H[v * n + u] -= evalTerm.h[k]!;
      }
      const L = new Float64Array(n * n);
      for (let i = 0; i < n; i += 1) {
        for (let j = 0; j <= i; j += 1) {
          let sum = H[i * n + j]!;
          for (let k = 0; k < j; k += 1) sum -= L[i * n + k]! * L[j * n + k]!;
          L[i * n + j] =
            i === j
              ? Math.sqrt(Math.max(1e-12, sum))
              : sum / L[j * n + j]!;
        }
      }
      const Linv = new Float64Array(n * n);
      for (let i = 0; i < n; i += 1) {
        Linv[i * n + i] = 1 / L[i * n + i]!;
        for (let j = 0; j < i; j += 1) {
          let sum = 0;
          for (let k = j; k < i; k += 1) sum -= L[i * n + k]! * Linv[k * n + j]!;
          Linv[i * n + j] = sum / L[i * n + i]!;
        }
      }
      for (let j = 0; j < n; j += 1) {
        let diagInv = 0;
        for (let i = j; i < n; i += 1) {
          const val = Linv[i * n + j]!;
          diagInv += val * val;
        }
        const relVar = Math.max(1e-9, diagInv - 2 * cVec[j]! + eRc);
        se[j] = Math.sqrt(relVar);
      }
    } else {
      for (let i = 0; i < n; i += 1) {
        se[i] = 1 / Math.sqrt(Math.max(1e-6, evalTerm.diag[i]!));
      }
    }
  }

  return { theta, se, ei, ej, ea, ep, evalTerm };
}

/* ------------------------------------------------------------------ */
/* Domain & Snapshot Builder                                           */
/* ------------------------------------------------------------------ */

interface PreparedBenchmark {
  slug: string;
  shortName: string;
  family: string;
  category: string;
  subcategory: string;
  metricUnit: string;
  metricDirection: BenchmarkDirection;
  memberships: Partial<Record<RankingDomainSlug, number>>;
  normMap: Map<number, number>;
  rawMap: Map<number, number>;
  saturationFactor: number;
  isSaturated: boolean;
  tanhScale: number;
}

export interface BuildRankingsOptions {
  minModelsPerBenchmark?: number;
  referenceDate?: Date;
}

/**
 * Computes Pass-1-guided Fisher effective peer degrees for a benchmark's participants
 * so large tables do not dilute frontier comparisons across hundreds of weak models.
 */
function computeFisherEffDegrees(
  participantLocalIndices: number[],
  pass1Theta: ArrayLike<number> | null,
): { effDeg: Float64Array | null; smallTableFactor: number } {
  const mBench = participantLocalIndices.length;
  if (!pass1Theta || mBench < 2) {
    return { effDeg: null, smallTableFactor: 1 };
  }
  const effDeg = new Float64Array(mBench);
  for (let a = 0; a < mBench; a += 1) {
    const ua = participantLocalIndices[a]!;
    let sum4p1p = 0;
    for (let c = 0; c < mBench; c += 1) {
      if (a === c) continue;
      const uc = participantLocalIndices[c]!;
      const p = sigmoid(pass1Theta[ua]! - pass1Theta[uc]!);
      sum4p1p += 4 * p * (1 - p);
    }
    effDeg[a] = Math.max(AIL_FISHER_DEG_FLOOR, sum4p1p);
  }
  const smallTableFactor = Math.min(
    1,
    Math.sqrt((mBench - 1) / AIL_SMALL_TABLE_REF),
  );
  return { effDeg, smallTableFactor };
}

/**
 * Computes edge size normalization with a local proximity kernel so peer battles
 * receive full normalized Fisher budget without amplifying distant weak-model upsets.
 */
function computeLocalKernelSizeNorm(
  ua: number,
  ub: number,
  effDegA: number | undefined,
  effDegB: number | undefined,
  smallTableFactor: number,
  uniformSizeNorm: number,
  pass1Theta: ArrayLike<number> | null,
): number {
  if (!pass1Theta || effDegA === undefined || effDegB === undefined) {
    return uniformSizeNorm;
  }
  const pPrior = sigmoid(pass1Theta[ua]! - pass1Theta[ub]!);
  const kern =
    AIL_LOCAL_KERNEL_BASE +
    (1 - AIL_LOCAL_KERNEL_BASE) * (4 * pPrior * (1 - pPrior));
  return Math.min(
    AIL_PAIR_SCALE / AIL_FISHER_MAX_DIVISOR,
    (AIL_PAIR_SCALE * smallTableFactor * kern) / Math.sqrt(effDegA * effDegB),
  );
}

/** Computes tie-aware soft win probability and edge mass for a normalized score gap. */
function computePairwiseSoftOutcome(
  diff: number,
  hiScore: number,
  tanhScale: number,
  saturationFactor: number,
): { mass: number; y: number } {
  const t = Math.tanh(diff / tanhScale);
  const ceilSat = saturationFactor > 0 && hiScore > 0.85 ? saturationFactor : 0;
  const epsTie = AIL_TIE_BASE_MASS * (1 - 0.85 * ceilSat);
  const mass = epsTie + (1 - epsTie) * Math.abs(t);
  const y = 0.5 * (1 + t);
  return { mass, y };
}

function buildEdgesFromNormalizedBenchmarks(
  n: number,
  domain: RankingDomainSlug,
  localOf: Map<number, number>,
  benches: PreparedBenchmark[],
  modelFamBenchCounts: Map<string, number>[],
  weightOverrides: Map<string, number> | null,
  pass1Theta: Float64Array | null,
): PairwiseEdge[] {
  const edgeMap = new Map<number, PairwiseEdge>();

  for (const bench of benches) {
    const mem = bench.memberships[domain] ?? 0;
    if (mem <= 0) continue;
    const relW = weightOverrides ? (weightOverrides.get(bench.slug) ?? 1) : 1;
    if (relW <= 0) continue;

    const entries = Array.from(bench.normMap.entries());
    const mBench = entries.length;
    if (mBench < 2) continue;

    const localIds = entries.map(([mi]) => localOf.get(mi)!);
    const { effDeg, smallTableFactor } = computeFisherEffDegrees(
      localIds,
      pass1Theta,
    );
    const uniformSizeNorm = AIL_PAIR_SCALE / (mBench - 1);

    for (let a = 0; a < mBench; a += 1) {
      const [, sa] = entries[a]!;
      const ua = localIds[a]!;
      const ca = modelFamBenchCounts[ua]!.get(bench.family) ?? 1;
      for (let c = a + 1; c < mBench; c += 1) {
        const [, sc] = entries[c]!;
        const ub = localIds[c]!;
        const cb = modelFamBenchCounts[ub]!.get(bench.family) ?? 1;
        const u = ua < ub ? ua : ub;
        const v = ua < ub ? ub : ua;
        const diff = ua < ub ? sa - sc : sc - sa;
        const hiScore = Math.max(sa, sc);

        const sizeNorm = computeLocalKernelSizeNorm(
          ua,
          ub,
          effDeg?.[a],
          effDeg?.[c],
          smallTableFactor,
          uniformSizeNorm,
          pass1Theta,
        );
        const famBudget = mem / Math.sqrt(ca * cb);
        const w = famBudget * relW * sizeNorm;
        const { mass, y } = computePairwiseSoftOutcome(
          diff,
          hiScore,
          bench.tanhScale,
          bench.saturationFactor,
        );

        const ek = u * n + v;
        let edge = edgeMap.get(ek);
        if (!edge) {
          edge = { u, v, ea: 0, ep: 0 };
          edgeMap.set(ek, edge);
        }
        edge.ea += w * mass;
        edge.ep += w * mass * y;
      }
    }
  }

  return Array.from(edgeMap.values());
}

export function isRetiredLifecycleStatus(status: ModelLifecycleStatus): boolean {
  return status === "retired" || status === "deprecated";
}

export function rankDomainRows(
  rows: RankingModelRow[],
  options?: {
    minFamilies?: number;
    hideRetired?: boolean;
    scoresBySlug?: Record<string, { score: number }>;
  },
): RankingModelRow[] {
  const minFamilies = options?.minFamilies ?? 2;
  const hideRetired = options?.hideRetired ?? true;
  const scoresBySlug = options?.scoresBySlug;

  const eligible = rows
    .filter(
      (row) =>
        row.families >= minFamilies &&
        (!hideRetired || !isRetiredLifecycleStatus(row.lifecycleStatus)),
    )
    .map((row) => {
      const override = scoresBySlug?.[row.modelSlug];
      return override ? { ...row, score: override.score } : { ...row };
    });

  eligible.sort(
    (a, b) => b.score - a.score || a.modelName.localeCompare(b.modelName, "en"),
  );
  for (let i = 0; i < eligible.length; i += 1) {
    eligible[i]!.rank = i + 1;
  }
  return eligible;
}

export function recomputeOverallRows(
  baseRows: OverallRankingRow[],
  weights: Partial<Record<CoreRankingDomainSlug, number>>,
  options?: { minCoveredDomains?: number; hideRetired?: boolean },
): OverallRankingRow[] {
  const minCov = options?.minCoveredDomains ?? 6;
  const hideRetired = options?.hideRetired ?? false;
  const rawW = CORE_DOMAIN_SLUGS.map((slug) => Math.max(0, weights[slug] ?? 0));
  const sumRawW = rawW.reduce((s, x) => s + x, 0) || 1;
  const normWeights = Object.fromEntries(
    CORE_DOMAIN_SLUGS.map((slug, idx) => [slug, rawW[idx]! / sumRawW]),
  ) as Record<CoreRankingDomainSlug, number>;

  const computed: OverallRankingRow[] = [];
  for (const row of baseRows) {
    if (hideRetired && isRetiredLifecycleStatus(row.lifecycleStatus)) continue;
    const present = CORE_DOMAIN_SLUGS.filter((slug) => Boolean(row.domains[slug]));
    if (present.length < minCov) continue;

    const presentWeightSum = present.reduce(
      (s, slug) => s + normWeights[slug],
      0,
    );
    if (presentWeightSum <= 0) continue;

    let z = 0;
    let zVar = 0;
    for (const slug of CORE_DOMAIN_SLUGS) {
      const w = normWeights[slug];
      const slice = row.domains[slug];
      if (slice) {
        const effW = w / presentWeightSum;
        z += effW * slice.z;
        zVar += effW * effW * slice.zSe * slice.zSe;
      } else {
        // Empirical prior variance for unobserved domains (1.0 standard unit)
        zVar += w * w * 1.0;
      }
    }

    const zSe = Math.sqrt(Math.max(1e-9, zVar));
    const score = thetaZToDisplayScore(z);
    const ci95 = 1.96 * displayScoreSeFromZ(score, zSe);

    computed.push({
      ...row,
      score,
      z,
      zSe,
      ci95,
      rank: 0,
    });
  }

  computed.sort(
    (a, b) => b.score - a.score || a.modelName.localeCompare(b.modelName, "en"),
  );
  for (let i = 0; i < computed.length; i += 1) {
    computed[i]!.rank = i + 1;
  }
  return computed;
}

export function buildRankingsSnapshot(
  dataset: MethodologyDataset,
  options: BuildRankingsOptions = {},
): RankingsSnapshot {
  const minModelsPerBench = options.minModelsPerBenchmark ?? 4;
  const models: DatasetModel[] = dataset.models;
  const modelIdxBySlug = new Map(models.map((m, idx) => [m.slug, idx]));
  const metaBySlug = new Map<string, DatasetBenchmark>(
    dataset.benchmarks.map((b) => [b.slug, b]),
  );

  // Step 1: Deduplicate per-(model, benchmark) taking the best score per metricDirection
  const scoresByBench = new Map<
    string,
    {
      rawName: string;
      category: string;
      subcategory: string;
      unit: string;
      direction: BenchmarkDirection;
      rawMap: Map<number, number>;
    }
  >();

  let totalObsCount = 0;
  for (const entry of dataset.scores) {
    const mi = modelIdxBySlug.get(entry.modelSlug);
    if (mi === undefined || !Number.isFinite(entry.score)) continue;
    const slug = entry.benchmarkSlug;
    const meta = metaBySlug.get(slug);
    const direction: BenchmarkDirection = meta?.metricDirection ?? "higher";
    let bucket = scoresByBench.get(slug);
    if (!bucket) {
      bucket = {
        rawName: meta?.shortName || slug,
        category: meta?.category || "General Evaluation",
        subcategory: meta?.subcategory || "",
        unit: meta?.metricUnit || "",
        direction,
        rawMap: new Map(),
      };
      scoresByBench.set(slug, bucket);
    }
    const prev = bucket.rawMap.get(mi);
    if (
      prev === undefined ||
      (direction === "lower" ? entry.score < prev : entry.score > prev)
    ) {
      bucket.rawMap.set(mi, entry.score);
    }
  }

  // Step 2: Filter, classify domain memberships via domains.ts, and normalize scores
  const preparedBenchmarks: PreparedBenchmark[] = [];
  const usedFamilies = new Set<string>();

  for (const [slug, bucket] of scoresByBench.entries()) {
    if (bucket.rawMap.size < minModelsPerBench) continue;
    const meta = metaBySlug.get(slug);
    const memberships = getBenchmarkDomainMemberships(slug, {
      category: meta?.category || bucket.category,
      subcategory: meta?.subcategory || bucket.subcategory,
    });
    if (Object.keys(memberships).length === 0) continue;

    const { normMap, saturationFactor, isSaturated, tanhScale } =
      normalizeBenchmarkScores(
        bucket.rawMap,
        bucket.direction,
        meta?.benchmarkStatus,
      );
    const family = inferBenchmarkFamily(slug);
    usedFamilies.add(family);
    totalObsCount += bucket.rawMap.size;

    preparedBenchmarks.push({
      slug,
      shortName: bucket.rawName,
      family,
      category: bucket.category,
      subcategory: bucket.subcategory,
      metricUnit: bucket.unit,
      metricDirection: bucket.direction,
      memberships,
      normMap,
      rawMap: bucket.rawMap,
      saturationFactor,
      isSaturated,
      tanhScale,
    });
  }

  // Step 3: Solve each domain independently with Two-Pass Empirical Reliability + Projected Laplace CI
  const domainsRecord = {} as Record<RankingDomainSlug, DomainRankingDetail>;
  const evaluatedModelsSet = new Set<number>();

  for (const domainCfg of RANKING_DOMAINS) {
    const domSlug = domainCfg.slug;
    const domBenches = preparedBenchmarks
      .filter((b) => (b.memberships[domSlug] ?? 0) > 0)
      .sort((a, b) => b.normMap.size - a.normMap.size || a.slug.localeCompare(b.slug));

    const modelSet = new Set<number>();
    for (const bench of domBenches) {
      for (const mi of bench.normMap.keys()) {
        modelSet.add(mi);
        evaluatedModelsSet.add(mi);
      }
    }
    const modelIndices = Array.from(modelSet);
    const localOf = new Map(modelIndices.map((mi, li) => [mi, li]));
    const n = modelIndices.length;

    const modelFams = Array.from({ length: n }, () => new Set<string>());
    const modelFamBenchCounts = Array.from({ length: n }, () => new Map<string, number>());
    const modelBenchCounts = new Int32Array(n);
    const oppSets = Array.from({ length: n }, () => new Set<number>());

    for (const bench of domBenches) {
      const participants = Array.from(bench.normMap.keys()).map((mi) => localOf.get(mi)!);
      for (const li of participants) {
        modelFams[li]!.add(bench.family);
        modelFamBenchCounts[li]!.set(
          bench.family,
          (modelFamBenchCounts[li]!.get(bench.family) ?? 0) + 1,
        );
        modelBenchCounts[li] += 1;
        for (const other of participants) {
          if (other !== li) oppSets[li]!.add(other);
        }
      }
    }

    const famCounts = Int32Array.from(modelFams, (s) => s.size);
    const refMask = new Uint8Array(n);
    let refCount = 0;
    for (let i = 0; i < n; i += 1) {
      if (famCounts[i]! >= 2) {
        refMask[i] = 1;
        refCount += 1;
      }
    }
    if (refCount < 15) {
      refMask.fill(1);
      refCount = n;
    }

    // Pass 1: uniform benchmark reliability and uniform M-1 scaling
    const edgesPass1 = buildEdgesFromNormalizedBenchmarks(
      n,
      domSlug,
      localOf,
      domBenches,
      modelFamBenchCounts,
      null,
      null,
    );
    const pass1 = solveBtGraph(n, edgesPass1, null, null, false);

    // Compute dual-tier empirical Spearman correlation (all models + Top-20 frontier cohort)
    const activePass1Thetas = modelIndices
      .map((mi, li) => ({
        th: pass1.theta[li]!,
        ok: famCounts[li]! >= 2 && !isRetiredLifecycleStatus(models[mi]!.lifecycleStatus),
      }))
      .filter((x) => x.ok)
      .map((x) => x.th)
      .sort((a, b) => b - a);
    const frontierCut =
      activePass1Thetas.length > 0
        ? activePass1Thetas[Math.min(activePass1Thetas.length - 1, AIL_FRONTIER_COHORT_SIZE - 1)]!
        : -Infinity;

    const relWeights = new Map<string, number>();
    const rhos = new Map<string, number>();
    const frontierRhos = new Map<string, number | null>();
    for (const bench of domBenches) {
      const xs: number[] = [];
      const ys: number[] = [];
      const fxs: number[] = [];
      const fys: number[] = [];
      for (const [mi, normVal] of bench.normMap.entries()) {
        const th = pass1.theta[localOf.get(mi)!]!;
        xs.push(normVal);
        ys.push(th);
        if (th >= frontierCut) {
          fxs.push(normVal);
          fys.push(th);
        }
      }
      const rhoAll = spearmanCorrelation(xs, ys);
      let frontierRho: number | null = null;
      let rhoTop = rhoAll;
      if (fxs.length >= 6) {
        frontierRho = spearmanCorrelation(fxs, fys);
        rhoTop = frontierRho;
      } else if (xs.length >= 12) {
        const topSubset = xs
          .map((x, idx) => ({ x, y: ys[idx]! }))
          .sort((a, b) => b.y - a.y)
          .slice(0, Math.max(6, Math.floor(xs.length * 0.3)));
        rhoTop = spearmanCorrelation(
          topSubset.map((p) => p.x),
          topSubset.map((p) => p.y),
        );
      }
      const rhoEff = 0.4 * rhoAll + 0.6 * rhoTop;
      const w =
        rhoEff < 0.05
          ? 0.05
          : Math.min(1.25, Math.max(0.15, 0.15 + 1.1 * Math.max(0, (rhoEff - 0.1) / 0.85)));
      relWeights.set(bench.slug, w);
      rhos.set(bench.slug, rhoAll);
      frontierRhos.set(bench.slug, frontierRho);
    }

    // Pass 2: dual-tier weighted BT + local-kernel Fisher scaling + exact Projected Laplace SE
    const edgesPass2 = buildEdgesFromNormalizedBenchmarks(
      n,
      domSlug,
      localOf,
      domBenches,
      modelFamBenchCounts,
      relWeights,
      pass1.theta,
    );
    const pass2 = solveBtGraph(n, edgesPass2, refMask, pass1.theta, true);

    let mu = 0;
    if (refCount > 0) {
      for (let i = 0; i < n; i += 1) if (refMask[i]) mu += pass2.theta[i]!;
      mu /= refCount;
    }
    let varSum = 0;
    if (refCount > 0) {
      for (let i = 0; i < n; i += 1) {
        if (refMask[i]) {
          const d = pass2.theta[i]! - mu;
          varSum += d * d;
        }
      }
    }
    const sd = Math.sqrt(varSum / Math.max(1, refCount)) || 1;

    const unsortedRows: RankingModelRow[] = [];
    for (let li = 0; li < n; li += 1) {
      const mi = modelIndices[li]!;
      const model = models[mi]!;
      const z = (pass2.theta[li]! - mu) / sd;
      const zSe = pass2.se[li]! / sd;
      const score = thetaZToDisplayScore(z);
      const ci95 = 1.96 * displayScoreSeFromZ(score, zSe);

      unsortedRows.push({
        modelSlug: model.slug,
        modelName: model.name,
        providerSlug: model.providerSlug,
        providerName: model.providerName || model.providerSlug,
        accessType: model.accessType,
        lifecycleStatus: model.lifecycleStatus,
        releaseDate: model.releaseDate ?? "",
        rank: 0,
        score,
        z,
        zSe,
        ci95,
        families: famCounts[li]!,
        benchmarks: modelBenchCounts[li]!,
        opponents: oppSets[li]!.size,
        overallRank: null,
      });
    }

    const familyCountInDomain = new Map<string, number>();
    for (const bench of domBenches) {
      familyCountInDomain.set(bench.family, (familyCountInDomain.get(bench.family) ?? 0) + 1);
    }
    const domainFamilyCount = familyCountInDomain.size;
    const defaultMinFamilies = getDefaultDomainMinFamilies(domainFamilyCount);

    const sortedRows = [...unsortedRows].sort(
      (a, b) => b.score - a.score || a.modelName.localeCompare(b.modelName, "en"),
    );
    const rankByModelSlug = new Map<string, number>();
    const hasActiveQualified = sortedRows.some(
      (r) => r.families >= defaultMinFamilies && !isRetiredLifecycleStatus(r.lifecycleStatus),
    );
    if (!hasActiveQualified) {
      for (let i = 0; i < sortedRows.length; i += 1) {
        sortedRows[i]!.rank = i + 1;
        rankByModelSlug.set(sortedRows[i]!.modelSlug, i + 1);
      }
    } else {
      let activeRank = 0;
      for (let i = 0; i < sortedRows.length; i += 1) {
        const row = sortedRows[i]!;
        if (row.families >= defaultMinFamilies && !isRetiredLifecycleStatus(row.lifecycleStatus)) {
          activeRank += 1;
          row.rank = activeRank;
        } else {
          row.rank = activeRank + 1;
        }
        rankByModelSlug.set(row.modelSlug, row.rank);
      }
    }

    // Build prior shares for audit table
    const rawAuditWeights = domBenches.map((bench) => {
      const famBudget =
        (bench.memberships[domSlug] ?? 0) / (familyCountInDomain.get(bench.family) ?? 1);
      return famBudget * (relWeights.get(bench.slug) ?? 1);
    });
    const totalAuditWeight = rawAuditWeights.reduce((s, x) => s + x, 0) || 1;

    const audits: RankingBenchmarkAudit[] = domBenches.map((bench, idx) => ({
      slug: bench.slug,
      shortName: bench.shortName,
      family: bench.family,
      category: bench.category,
      subcategory: bench.subcategory,
      membership: bench.memberships[domSlug] ?? 0,
      modelCount: bench.normMap.size,
      metricUnit: bench.metricUnit,
      metricDirection: bench.metricDirection,
      isSaturated: bench.isSaturated,
      saturationFactor: bench.saturationFactor,
      spearmanRho: rhos.get(bench.slug) ?? 0,
      frontierSpearmanRho: frontierRhos.get(bench.slug) ?? null,
      reliabilityWeight: relWeights.get(bench.slug) ?? 1,
      priorShare: rawAuditWeights[idx]! / totalAuditWeight,
    }));

    // Build compact sparse representation for ruler calibration & head-to-head
    const sparseModels: DomainSparseModel[] = modelIndices.map((mi, li) => {
      const model = models[mi]!;
      return {
        slug: model.slug,
        name: model.name,
        providerSlug: model.providerSlug,
        providerName: model.providerName || model.providerSlug,
        accessType: model.accessType,
        lifecycleStatus: model.lifecycleStatus,
        families: famCounts[li]!,
      };
    });
    const sparseBenchmarks: DomainSparseBenchmark[] = domBenches.map((bench) => ({
      slug: bench.slug,
      shortName: bench.shortName,
      family: bench.family,
      unit: bench.metricUnit,
      direction: bench.metricDirection,
      membership: bench.memberships[domSlug] ?? 0,
      saturationFactor: bench.saturationFactor,
      tanhScale: bench.tanhScale,
      reliabilityWeight: relWeights.get(bench.slug) ?? 1,
      modelCount: bench.normMap.size,
    }));
    const sparseEntries: DomainSparseEntry[] = [];
    for (let bi = 0; bi < domBenches.length; bi += 1) {
      const bench = domBenches[bi]!;
      for (const [mi, normVal] of bench.normMap.entries()) {
        sparseEntries.push({
          m: localOf.get(mi)!,
          b: bi,
          s: Number(normVal.toFixed(6)),
          raw: bench.rawMap.get(mi)!,
        });
      }
    }

    const rankedRows = sortedRows.filter((r) => r.families >= defaultMinFamilies);
    const activeRankedRows = rankedRows.filter(
      (r) => r.lifecycleStatus !== "retired" && r.lifecycleStatus !== "deprecated",
    );

    domainsRecord[domSlug] = {
      config: { ...domainCfg },
      defaultMinFamilies,
      modelCount: sortedRows.length,
      rankedModelCount: rankedRows.length,
      activeRankedCount: activeRankedRows.length,
      benchmarkCount: domBenches.length,
      familyCount: domainFamilyCount,
      rows: sortedRows,
      audits,
      sparse: {
        domain: domSlug,
        mu,
        sd,
        defaultMinFamilies,
        models: sparseModels,
        benchmarks: sparseBenchmarks,
        pass1Theta: Array.from(pass1.theta),
        baseTheta: Array.from(pass2.theta),
        baseScores: unsortedRows.map((r) => r.score),
        baseRanks: modelIndices.map((mi) => rankByModelSlug.get(models[mi]!.slug) ?? 0),
        entries: sparseEntries,
      },
    };
  }

  // Step 4: Assemble Overall leaderboard rows across 6 core domains
  const modelDomainSlices = new Map<
    string,
    {
      model: DatasetModel;
      slices: Partial<Record<CoreRankingDomainSlug, OverallDomainSlice>>;
    }
  >();

  for (const coreSlug of CORE_DOMAIN_SLUGS) {
    const domDetail = domainsRecord[coreSlug];
    for (const row of domDetail.rows) {
      let entry = modelDomainSlices.get(row.modelSlug);
      if (!entry) {
        const mi = modelIdxBySlug.get(row.modelSlug);
        if (mi === undefined) continue;
        entry = { model: models[mi]!, slices: {} };
        modelDomainSlices.set(row.modelSlug, entry);
      }
      entry.slices[coreSlug] = {
        rank: row.rank,
        score: row.score,
        z: row.z,
        zSe: row.zSe,
        ci95: row.ci95,
        families: row.families,
        benchmarks: row.benchmarks,
      };
    }
  }

  const baseOverallRows: OverallRankingRow[] = [];
  for (const { model, slices } of modelDomainSlices.values()) {
    const present = CORE_DOMAIN_SLUGS.filter((slug) => Boolean(slices[slug]));
    if (present.length < 4) continue;
    const minFamiliesInCovered = Math.min(
      ...present.map((slug) => slices[slug]!.families),
    );
    const totalBenchmarks = present.reduce(
      (s, slug) => s + slices[slug]!.benchmarks,
      0,
    );

    baseOverallRows.push({
      modelSlug: model.slug,
      modelName: model.name,
      providerSlug: model.providerSlug,
      providerName: model.providerName || model.providerSlug,
      accessType: model.accessType,
      lifecycleStatus: model.lifecycleStatus,
      releaseDate: model.releaseDate ?? "",
      rank: 0,
      score: 0,
      z: 0,
      zSe: 0,
      ci95: 0,
      coveredDomains: present.length,
      minFamiliesInCovered,
      totalBenchmarks,
      domains: slices,
    });
  }

  const defaultWeights = Object.fromEntries(
    CORE_DOMAIN_SLUGS.map((slug) => [slug, RANKING_DOMAIN_MAP[slug].defaultWeight]),
  ) as Record<CoreRankingDomainSlug, number>;

  // Compute strict 6/6 overall ranks first for backfilling overallRank on domain rows
  const strictOverallAll = recomputeOverallRows(baseOverallRows, defaultWeights, {
    minCoveredDomains: 6,
  });
  const strictOverallActive = recomputeOverallRows(baseOverallRows, defaultWeights, {
    minCoveredDomains: 6,
    hideRetired: true,
  });
  const strictRankSource =
    strictOverallActive.length > 0 ? strictOverallActive : strictOverallAll;
  const strictRankBySlug = new Map(strictRankSource.map((r) => [r.modelSlug, r.rank]));

  // Attach overallRank to each domain row
  for (const domSlug of ALL_RANKING_DOMAIN_SLUGS) {
    for (const row of domainsRecord[domSlug].rows) {
      row.overallRank = strictRankBySlug.get(row.modelSlug) ?? null;
    }
  }

  // Overall rows stored with >=4/6 computed scores (strict 6/6 rank is default view via filter)
  const overallRowsAll = recomputeOverallRows(baseOverallRows, defaultWeights, {
    minCoveredDomains: 4,
  });

  const domainSummaries: RankingDomainSummary[] = RANKING_DOMAINS.map((cfg) => {
    const detail = domainsRecord[cfg.slug];
    const topActiveRows = detail.rows
      .filter(
        (r) =>
          r.families >= detail.defaultMinFamilies &&
          !isRetiredLifecycleStatus(r.lifecycleStatus),
      )
      .slice(0, 5);
    return {
      config: { ...cfg },
      defaultMinFamilies: detail.defaultMinFamilies,
      modelCount: detail.modelCount,
      rankedModelCount: detail.rankedModelCount,
      activeRankedCount: detail.activeRankedCount,
      benchmarkCount: detail.benchmarkCount,
      familyCount: detail.familyCount,
      topActiveRows,
    };
  });

  return {
    algorithmVersion: AIL_BT_ALGORITHM_VERSION,
    generatedAt: (options.referenceDate ?? new Date()).toISOString(),
    totalModelsEvaluated: evaluatedModelsSet.size,
    totalBenchmarksUsed: preparedBenchmarks.length,
    totalFamiliesUsed: usedFamilies.size,
    totalObservations: totalObsCount,
    overallFullCoverageCount: strictRankSource.length,
    overallNearFullCoverageCount: overallRowsAll.filter((r) => r.coveredDomains >= 5).length,
    overallBroadCoverageCount: overallRowsAll.length,
    overallRows: overallRowsAll,
    domainSummaries,
    domains: domainsRecord,
  };
}

/* ------------------------------------------------------------------ */
/* Head-to-Head Evidence Helper                                        */
/* ------------------------------------------------------------------ */

export function buildHeadToHeadEvidence(
  slugA: string,
  slugB: string,
  sparseList: DomainSparseData[],
): HeadToHeadSummary {
  const seenBenches = new Set<string>();
  const records: HeadToHeadRecord[] = [];

  for (const sparse of sparseList) {
    const idxA = sparse.models.findIndex((m) => m.slug === slugA);
    const idxB = sparse.models.findIndex((m) => m.slug === slugB);
    if (idxA < 0 || idxB < 0) continue;

    const mapA = new Map<number, DomainSparseEntry>();
    const mapB = new Map<number, DomainSparseEntry>();
    for (const ent of sparse.entries) {
      if (ent.m === idxA) mapA.set(ent.b, ent);
      else if (ent.m === idxB) mapB.set(ent.b, ent);
    }

    for (const [bi, ea] of mapA.entries()) {
      const eb = mapB.get(bi);
      if (!eb) continue;
      const bMeta = sparse.benchmarks[bi]!;
      if (seenBenches.has(bMeta.slug)) continue;
      seenBenches.add(bMeta.slug);

      const diff = ea.s - eb.s;
      const winner: "a" | "b" | "tie" =
        Math.abs(diff) <= 0.004 ? "tie" : diff > 0 ? "a" : "b";

      records.push({
        benchmarkSlug: bMeta.slug,
        shortName: bMeta.shortName,
        family: bMeta.family,
        unit: bMeta.unit,
        direction: bMeta.direction,
        rawA: ea.raw,
        rawB: eb.raw,
        normA: ea.s,
        normB: eb.s,
        winner,
      });
    }
  }

  records.sort((a, b) => Math.abs(b.normA - b.normB) - Math.abs(a.normA - a.normB));

  let aWins = 0;
  let bWins = 0;
  let ties = 0;
  for (const r of records) {
    if (r.winner === "a") aWins += 1;
    else if (r.winner === "b") bWins += 1;
    else ties += 1;
  }

  return { aWins, bWins, ties, records };
}

/* ------------------------------------------------------------------ */
/* Preference Calibration Optimizer (Implicit Diff + KL + L-BFGS)      */
/* ------------------------------------------------------------------ */

function softmaxWithPrior(
  x: Float64Array,
  prior: Float64Array,
  scale: Float64Array,
): { p: Float64Array; logratio: Float64Array; kl: number } {
  const k = x.length;
  const p = new Float64Array(k);
  const logratio = new Float64Array(k);
  let largest = -Infinity;
  for (let i = 0; i < k; i += 1) {
    const lr = x[i]! * scale[i]!;
    logratio[i] = lr;
    largest = Math.max(largest, lr + Math.log(Math.max(1e-12, prior[i]!)));
  }
  let sum = 0;
  for (let i = 0; i < k; i += 1) {
    p[i] = Math.exp(logratio[i]! + Math.log(Math.max(1e-12, prior[i]!)) - largest);
    sum += p[i]!;
  }
  const norm = largest + Math.log(Math.max(1e-30, sum));
  for (let i = 0; i < k; i += 1) {
    p[i] /= sum;
    logratio[i] -= norm;
  }
  // Baseline-to-new KL: -sum prior_k * log(p_k / prior_k)
  const kl = -dotArr(prior, logratio);
  return { p, logratio, kl };
}

function lbfgsDirection(
  grad: Float64Array,
  history: { s: Float64Array; y: Float64Array; rho: number }[],
): Float64Array {
  const q = Float64Array.from(grad);
  const alpha: number[] = [];
  for (let k = history.length - 1; k >= 0; k -= 1) {
    const h = history[k]!;
    const a = h.rho * dotArr(h.s, q);
    alpha[k] = a;
    for (let j = 0; j < q.length; j += 1) q[j] -= a * h.y[j]!;
  }
  const last = history[history.length - 1];
  const gamma = last ? dotArr(last.s, last.y) / Math.max(1e-18, dotArr(last.y, last.y)) : 1;
  const r = Float64Array.from(q, (v) => v * gamma);
  for (let k = 0; k < history.length; k += 1) {
    const h = history[k]!;
    const b = h.rho * dotArr(h.y, r);
    for (let j = 0; j < r.length; j += 1) r[j] += h.s[j]! * (alpha[k]! - b);
  }
  return r.map((v) => -v);
}

/**
 * Fits family-level weights inside a single ranking domain using implicit differentiation
 * through the Bradley-Terry MAP fixed point, regularized by KL(prior || p).
 */
export function fitDomainRuler(
  sparse: DomainSparseData,
  prefs: RulerPreference[],
  options: RulerFitOptions = {},
): RulerFitResult {
  const lambda = options.lambda ?? 0.04;
  const maxIterations = options.maxIterations ?? 60;
  const n = sparse.models.length;
  const slugToIdx = new Map(sparse.models.map((m, idx) => [m.slug, idx]));

  const validPrefs = prefs.filter((p) => {
    const ia = slugToIdx.get(p.aSlug);
    const ib = slugToIdx.get(p.bSlug);
    return ia !== undefined && ib !== undefined && ia !== ib && p.confidence > 0;
  });

  // Group benchmarks by family
  const familyOrder: string[] = [];
  const familyIndexByName = new Map<string, number>();
  const familyBenchIndices: number[][] = [];

  for (let bi = 0; bi < sparse.benchmarks.length; bi += 1) {
    const fam = sparse.benchmarks[bi]!.family;
    let fi = familyIndexByName.get(fam);
    if (fi === undefined) {
      fi = familyOrder.length;
      familyOrder.push(fam);
      familyIndexByName.set(fam, fi);
      familyBenchIndices.push([]);
    }
    familyBenchIndices[fi]!.push(bi);
  }
  const numFam = familyOrder.length;

  // Build baseline family prior
  const rawPrior = new Float64Array(numFam);
  for (let fi = 0; fi < numFam; fi += 1) {
    let sumWeight = 0;
    const bis = familyBenchIndices[fi]!;
    for (const bi of bis) {
      const bm = sparse.benchmarks[bi]!;
      sumWeight += bm.membership * bm.reliabilityWeight;
    }
    rawPrior[fi] = sumWeight / Math.max(1, bis.length);
  }
  const priorSum = rawPrior.reduce((s, x) => s + x, 0) || 1;
  const prior = Float64Array.from(rawPrior, (x) => x / priorSum);
  const scale = Float64Array.from(prior, (p) => 1 / Math.sqrt(Math.max(1e-6, p)));

  if (validPrefs.length === 0 || numFam <= 1 || n === 0) {
    const scoresBySlug: RulerFitResult["scoresBySlug"] = {};
    for (let i = 0; i < n; i += 1) {
      const m = sparse.models[i]!;
      const sc = sparse.baseScores[i]!;
      const rk = sparse.baseRanks[i]!;
      scoresBySlug[m.slug] = { score: sc, rank: rk, oldScore: sc, oldRank: rk, delta: 0 };
    }
    return {
      status: "baseline",
      iterations: 0,
      loss: 0,
      preferenceLoss: 0,
      regularization: 0,
      klDivergence: 0,
      effectiveFamiliesBefore: 1 / Math.max(1e-12, dotArr(prior, prior)),
      effectiveFamiliesAfter: 1 / Math.max(1e-12, dotArr(prior, prior)),
      scoresBySlug,
      familyWeights: familyOrder.map((fam, fi) => ({
        family: fam,
        benchmarks: familyBenchIndices[fi]!.map((bi) => sparse.benchmarks[bi]!.shortName),
        priorShare: prior[fi]!,
        share: prior[fi]!,
        multiplier: 1,
      })),
      preferences: [],
    };
  }

  // Precompute pairwise records per (edge, family)
  const entriesByBench = Array.from(
    { length: sparse.benchmarks.length },
    () => [] as DomainSparseEntry[],
  );
  const modelFamBenchCnt = Array.from({ length: n }, () => new Map<string, number>());
  for (const ent of sparse.entries) {
    entriesByBench[ent.b]!.push(ent);
    const fam = sparse.benchmarks[ent.b]!.family;
    modelFamBenchCnt[ent.m]!.set(fam, (modelFamBenchCnt[ent.m]!.get(fam) ?? 0) + 1);
  }

  const pass1ThetaArr =
    sparse.pass1Theta && sparse.pass1Theta.length === n ? sparse.pass1Theta : null;

  const pairMap = new Map<number, number>();
  const eiList: number[] = [];
  const ejList: number[] = [];
  const baseFamEa: Map<number, number>[] = Array.from({ length: numFam }, () => new Map());
  const baseFamEp: Map<number, number>[] = Array.from({ length: numFam }, () => new Map());

  for (let fi = 0; fi < numFam; fi += 1) {
    const fam = familyOrder[fi]!;
    const bis = familyBenchIndices[fi]!;

    for (const bi of bis) {
      const bm = sparse.benchmarks[bi]!;
      const ents = entriesByBench[bi]!;
      if (ents.length < 2) continue;

      const { effDeg, smallTableFactor } = computeFisherEffDegrees(
        ents.map((e) => e.m),
        pass1ThetaArr,
      );
      const uniformSizeNorm = AIL_PAIR_SCALE / (ents.length - 1);
      const tanhScale = bm.tanhScale || AIL_TANH_SCALE;

      for (let a = 0; a < ents.length; a += 1) {
        const eaEnt = ents[a]!;
        const ca = modelFamBenchCnt[eaEnt.m]!.get(fam) ?? 1;
        for (let c = a + 1; c < ents.length; c += 1) {
          const ebEnt = ents[c]!;
          const cb = modelFamBenchCnt[ebEnt.m]!.get(fam) ?? 1;
          const u = eaEnt.m < ebEnt.m ? eaEnt.m : ebEnt.m;
          const v = eaEnt.m < ebEnt.m ? ebEnt.m : eaEnt.m;
          const diff = eaEnt.m < ebEnt.m ? eaEnt.s - ebEnt.s : ebEnt.s - eaEnt.s;
          const hi = Math.max(eaEnt.s, ebEnt.s);

          const sizeNorm = computeLocalKernelSizeNorm(
            eaEnt.m,
            ebEnt.m,
            effDeg?.[a],
            effDeg?.[c],
            smallTableFactor,
            uniformSizeNorm,
            pass1ThetaArr,
          );
          const famBudget = bm.membership / Math.sqrt(ca * cb);
          const w = famBudget * bm.reliabilityWeight * sizeNorm;
          const { mass, y } = computePairwiseSoftOutcome(
            diff,
            hi,
            tanhScale,
            bm.saturationFactor,
          );

          const pairKey = u * n + v;
          let edgeIdx = pairMap.get(pairKey);
          if (edgeIdx === undefined) {
            edgeIdx = eiList.length;
            pairMap.set(pairKey, edgeIdx);
            eiList.push(u);
            ejList.push(v);
          }
          baseFamEa[fi]!.set(edgeIdx, (baseFamEa[fi]!.get(edgeIdx) ?? 0) + w * mass);
          baseFamEp[fi]!.set(edgeIdx, (baseFamEp[fi]!.get(edgeIdx) ?? 0) + w * mass * y);
        }
      }
    }
  }

  const numEdges = eiList.length;
  const ei = Uint32Array.from(eiList);
  const ej = Uint32Array.from(ejList);

  const famEdgeLists = Array.from({ length: numFam }, (_, fi) => {
    const edges = Array.from(baseFamEa[fi]!.keys());
    return {
      edgeIdx: Uint32Array.from(edges),
      ea: Float64Array.from(edges, (e) => baseFamEa[fi]!.get(e)!),
      ep: Float64Array.from(edges, (e) => baseFamEp[fi]!.get(e)!),
    };
  });

  const baseThetaArr = Float64Array.from(sparse.baseTheta);

  const forward = (x: Float64Array, initTheta: Float64Array | null) => {
    const sm = softmaxWithPrior(x, prior, scale);
    const mult = Float64Array.from(sm.p, (p, fi) => p / Math.max(1e-12, prior[fi]!));

    const ea = new Float64Array(numEdges);
    const ep = new Float64Array(numEdges);
    for (let fi = 0; fi < numFam; fi += 1) {
      const m = mult[fi]!;
      const fl = famEdgeLists[fi]!;
      for (let k = 0; k < fl.edgeIdx.length; k += 1) {
        const edge = fl.edgeIdx[k]!;
        ea[edge] += m * fl.ea[k]!;
        ep[edge] += m * fl.ep[k]!;
      }
    }

    let theta = initTheta ? Float64Array.from(initTheta) : Float64Array.from(baseThetaArr);
    let term = evaluateBtGraph(n, ei, ej, ea, ep, theta);
    for (let it = 0; it < 45; it += 1) {
      const gmax = maxAbsArr(term.grad);
      if (gmax < 2e-8) break;
      const step = solvePCG(
        n,
        ei,
        ej,
        term.h,
        term.diag,
        term.grad,
        Math.max(1e-10, Math.min(1e-3, gmax)),
      );
      const dec = dotArr(step, term.grad);
      let rate = 1;
      let next = theta;
      let nt = term;
      for (let tr = 0; tr < 28; tr += 1) {
        next = Float64Array.from(theta, (v, idx) => v - rate * step[idx]!);
        nt = evaluateBtGraph(n, ei, ej, ea, ep, next);
        if (nt.val <= term.val - 1e-4 * rate * dec + 1e-9) break;
        rate *= 0.5;
      }
      theta = next;
      term = nt;
    }

    const toScore = (th: number) =>
      thetaZToDisplayScore((th - sparse.mu) / sparse.sd);

    let prefLoss = 0;
    const pLosses: number[] = [];
    for (const pref of validPrefs) {
      const ia = slugToIdx.get(pref.aSlug)!;
      const ib = slugToIdx.get(pref.bSlug)!;
      const gap = toScore(theta[ia]!) - toScore(theta[ib]!);
      const target = pref.relation === "tie" ? 0 : pref.gap;
      const l =
        target == null
          ? softplus(-gap / 10)
          : 0.5 * ((gap - target) / 10) ** 2;
      prefLoss += (pref.confidence * l) / validPrefs.length;
      pLosses.push(pref.confidence * l);
    }

    const reg = lambda * sm.kl;
    return {
      loss: prefLoss + reg,
      preferenceLoss: prefLoss,
      regularization: reg,
      kl: sm.kl,
      p: sm.p,
      mult,
      theta,
      term,
      pLosses,
    };
  };

  let adjointCache: Float64Array | null = null;
  const backward = (f: ReturnType<typeof forward>) => {
    const outer = new Float64Array(n);
    const toScore = (th: number) =>
      thetaZToDisplayScore((th - sparse.mu) / sparse.sd);

    for (const pref of validPrefs) {
      const ia = slugToIdx.get(pref.aSlug)!;
      const ib = slugToIdx.get(pref.bSlug)!;
      const sa = toScore(f.theta[ia]!);
      const sb = toScore(f.theta[ib]!);
      const gap = sa - sb;
      const target = pref.relation === "tie" ? 0 : pref.gap;
      const dg =
        ((target == null ? -sigmoid(-gap / 10) / 10 : (gap - target) / 100) *
          pref.confidence) /
        validPrefs.length;
      outer[ia] += (dg * AIL_SIGMOID_A * sa * (1 - sa / 100)) / sparse.sd;
      outer[ib] -= (dg * AIL_SIGMOID_A * sb * (1 - sb / 100)) / sparse.sd;
    }

    const v = solvePCG(
      n,
      ei,
      ej,
      f.term.h,
      f.term.diag,
      outer,
      1e-10,
      adjointCache,
    );
    adjointCache = v;

    const pe = new Float64Array(numEdges);
    const ve = new Float64Array(numEdges);
    for (let e = 0; e < numEdges; e += 1) {
      pe[e] = sigmoid(f.theta[ei[e]!]! - f.theta[ej[e]!]!);
      ve[e] = v[ei[e]!]! - v[ej[e]!]!;
    }

    // dL/dm_fi = sum_{e in fam} -ve[e] * (ea_e * pe[e] - ep_e)
    const gw = new Float64Array(numFam);
    for (let fi = 0; fi < numFam; fi += 1) {
      const fl = famEdgeLists[fi]!;
      let acc = 0;
      for (let k = 0; k < fl.edgeIdx.length; k += 1) {
        const edge = fl.edgeIdx[k]!;
        acc += -ve[edge]! * (fl.ea[k]! * pe[edge]! - fl.ep[k]!);
      }
      gw[fi] = acc;
    }

    const weighted = dotArr(gw, f.mult);
    const grad = new Float64Array(numFam);
    for (let fi = 0; fi < numFam; fi += 1) {
      grad[fi] =
        (gw[fi]! * f.mult[fi]! -
          f.p[fi]! * weighted +
          lambda * (f.p[fi]! - prior[fi]!)) *
        scale[fi]!;
    }
    return grad;
  };

  let x = new Float64Array(numFam);
  let val = forward(x, baseThetaArr);
  let grad = backward(val);
  const history: { s: Float64Array; y: Float64Array; rho: number }[] = [];
  let status: RulerFitResult["status"] = "iteration_limit";
  let iterations = 0;

  for (let it = 0; it < maxIterations; it += 1) {
    if (maxAbsArr(grad) < 2e-5) {
      status = "converged";
      break;
    }
    let dir = lbfgsDirection(grad, history);
    let slope = dotArr(dir, grad);
    if (!(slope < 0)) {
      history.length = 0;
      dir = grad.map((v) => -v);
      slope = -dotArr(grad, grad);
    }
    let rate = 1;
    let accepted = false;
    let nextX = x;
    let nextVal = val;
    for (let tr = 0; tr < 28; tr += 1) {
      nextX = Float64Array.from(x, (v, idx) => v + rate * dir[idx]!);
      nextVal = forward(nextX, val.theta);
      if (nextVal.loss <= val.loss + 1e-4 * rate * slope) {
        accepted = true;
        break;
      }
      rate *= 0.5;
    }
    if (!accepted) {
      status = "line_search_stopped";
      break;
    }
    const nextGrad = backward(nextVal);
    const dx = nextX.map((v, idx) => v - x[idx]!);
    const dy = nextGrad.map((v, idx) => v - grad[idx]!);
    const sy = dotArr(dx, dy);
    if (sy > 1e-12) {
      history.push({ s: dx, y: dy, rho: 1 / sy });
      if (history.length > 8) history.shift();
    }
    x = nextX;
    val = nextVal;
    grad = nextGrad;
    iterations = it + 1;
  }

  const newScores = Array.from(val.theta, (th) =>
    thetaZToDisplayScore((th - sparse.mu) / sparse.sd),
  );
  const defaultMinFam = sparse.defaultMinFamilies ?? 2;
  const rankedOrder = sparse.models
    .map((m, idx) => ({
      idx,
      name: m.name,
      score: newScores[idx]!,
      isActiveQualified:
        m.families >= defaultMinFam && !isRetiredLifecycleStatus(m.lifecycleStatus),
    }))
    .sort((a, b) => b.score - a.score || a.name.localeCompare(b.name, "en"));
  const newRankByIdx = new Int32Array(n);
  const hasActiveQualified = rankedOrder.some((item) => item.isActiveQualified);
  if (!hasActiveQualified) {
    rankedOrder.forEach((item, r) => {
      newRankByIdx[item.idx] = r + 1;
    });
  } else {
    let activeRank = 0;
    for (const item of rankedOrder) {
      if (item.isActiveQualified) {
        activeRank += 1;
        newRankByIdx[item.idx] = activeRank;
      } else {
        newRankByIdx[item.idx] = activeRank + 1;
      }
    }
  }

  const scoresBySlug: RulerFitResult["scoresBySlug"] = {};
  for (let i = 0; i < n; i += 1) {
    const slug = sparse.models[i]!.slug;
    const oldScore = sparse.baseScores[i]!;
    const oldRank = sparse.baseRanks[i]!;
    const score = newScores[i]!;
    const rank = newRankByIdx[i]!;
    scoresBySlug[slug] = {
      score,
      rank,
      oldScore,
      oldRank,
      delta: score - oldScore,
    };
  }

  const prefAudits: RulerPreferenceAudit[] = validPrefs.map((pref, idx) => {
    const ia = slugToIdx.get(pref.aSlug)!;
    const ib = slugToIdx.get(pref.bSlug)!;
    const beforeGap = sparse.baseScores[ia]! - sparse.baseScores[ib]!;
    const afterGap = newScores[ia]! - newScores[ib]!;
    const h2h = buildHeadToHeadEvidence(pref.aSlug, pref.bSlug, [sparse]);
    return {
      id: pref.id,
      aSlug: pref.aSlug,
      bSlug: pref.bSlug,
      relation: pref.relation,
      confidence: pref.confidence,
      targetGap: pref.relation === "tie" ? 0 : pref.gap,
      beforeGap,
      afterGap,
      loss: val.pLosses[idx] ?? 0,
      sharedBenchmarks: h2h.records.length,
    };
  });

  return {
    status,
    iterations,
    loss: val.loss,
    preferenceLoss: val.preferenceLoss,
    regularization: val.regularization,
    klDivergence: val.kl,
    effectiveFamiliesBefore: 1 / Math.max(1e-12, dotArr(prior, prior)),
    effectiveFamiliesAfter: 1 / Math.max(1e-12, dotArr(val.p, val.p)),
    scoresBySlug,
    familyWeights: familyOrder
      .map((fam, fi) => ({
        family: fam,
        benchmarks: familyBenchIndices[fi]!.map((bi) => sparse.benchmarks[bi]!.shortName),
        priorShare: prior[fi]!,
        share: val.p[fi]!,
        multiplier: val.mult[fi]!,
      }))
      .sort((a, b) => Math.abs(Math.log(b.multiplier)) - Math.abs(Math.log(a.multiplier))),
    preferences: prefAudits,
  };
}

/**
 * Fits overall 6-domain weights directly from pairwise overall preferences using
 * KL-regularized L-BFGS.
 */
export function fitOverallDomainRuler(
  rows: OverallRankingRow[],
  prefs: RulerPreference[],
  options: RulerFitOptions = {},
): OverallRulerResult {
  const lambda = options.lambda ?? 0.05;
  const maxIterations = options.maxIterations ?? 80;
  const rowBySlug = new Map(rows.map((r) => [r.modelSlug, r]));
  const validPrefs = prefs.filter((p) => {
    const a = rowBySlug.get(p.aSlug);
    const b = rowBySlug.get(p.bSlug);
    return a && b && a !== b && p.confidence > 0;
  });

  const prior = Float64Array.from(
    CORE_DOMAIN_SLUGS,
    (slug) => RANKING_DOMAIN_MAP[slug].defaultWeight,
  );
  const scale = Float64Array.from(prior, (p) => 1 / Math.sqrt(p));
  const k = CORE_DOMAIN_SLUGS.length;

  const defaultWeights = Object.fromEntries(
    CORE_DOMAIN_SLUGS.map((slug, idx) => [slug, prior[idx]!]),
  ) as Record<CoreRankingDomainSlug, number>;

  if (validPrefs.length === 0) {
    return {
      status: "baseline",
      iterations: 0,
      weights: defaultWeights,
      klDivergence: 0,
      preferences: [],
    };
  }

  const evalOverall = (x: Float64Array) => {
    const sm = softmaxWithPrior(x, prior, scale);
    const weightsObj = Object.fromEntries(
      CORE_DOMAIN_SLUGS.map((slug, idx) => [slug, sm.p[idx]!]),
    ) as Record<CoreRankingDomainSlug, number>;

    const scoreWithWeights = (row: OverallRankingRow): { score: number; dzDw: Float64Array } => {
      const present = CORE_DOMAIN_SLUGS.filter((slug) => Boolean(row.domains[slug]));
      const wPresentSum = present.reduce((s, slug) => s + weightsObj[slug], 0) || 1;
      let z = 0;
      for (const slug of present) {
        z += (weightsObj[slug] / wPresentSum) * row.domains[slug]!.z;
      }
      const sc = thetaZToDisplayScore(z);
      const dzDw = new Float64Array(k);
      for (let d = 0; d < k; d += 1) {
        const slug = CORE_DOMAIN_SLUGS[d]!;
        if (row.domains[slug]) {
          dzDw[d] = (row.domains[slug]!.z - z) / wPresentSum;
        }
      }
      return { score: sc, dzDw };
    };

    let prefLoss = 0;
    const pLosses: number[] = [];
    const gw = new Float64Array(k);

    for (const pref of validPrefs) {
      const ra = rowBySlug.get(pref.aSlug)!;
      const rb = rowBySlug.get(pref.bSlug)!;
      const sa = scoreWithWeights(ra);
      const sb = scoreWithWeights(rb);
      const gap = sa.score - sb.score;
      const target = pref.relation === "tie" ? 0 : pref.gap;
      const l =
        target == null
          ? softplus(-gap / 10)
          : 0.5 * ((gap - target) / 10) ** 2;
      prefLoss += (pref.confidence * l) / validPrefs.length;
      pLosses.push(pref.confidence * l);

      const dg =
        ((target == null ? -sigmoid(-gap / 10) / 10 : (gap - target) / 100) *
          pref.confidence) /
        validPrefs.length;
      const dsaDz = AIL_SIGMOID_A * sa.score * (1 - sa.score / 100);
      const dsbDz = AIL_SIGMOID_A * sb.score * (1 - sb.score / 100);
      for (let d = 0; d < k; d += 1) {
        gw[d] += dg * (dsaDz * sa.dzDw[d]! - dsbDz * sb.dzDw[d]!);
      }
    }

    const weighted = dotArr(gw, sm.p);
    const grad = new Float64Array(k);
    for (let d = 0; d < k; d += 1) {
      grad[d] =
        (gw[d]! * sm.p[d]! - sm.p[d]! * weighted + lambda * (sm.p[d]! - prior[d]!)) *
        scale[d]!;
    }

    return {
      loss: prefLoss + lambda * sm.kl,
      kl: sm.kl,
      p: sm.p,
      grad,
      pLosses,
      weightsObj,
    };
  };

  let x = new Float64Array(k);
  let val = evalOverall(x);
  const history: { s: Float64Array; y: Float64Array; rho: number }[] = [];
  let status: OverallRulerResult["status"] = "iteration_limit";
  let iterations = 0;

  for (let it = 0; it < maxIterations; it += 1) {
    if (maxAbsArr(val.grad) < 1e-6) {
      status = "converged";
      break;
    }
    let dir = lbfgsDirection(val.grad, history);
    let slope = dotArr(dir, val.grad);
    if (!(slope < 0)) {
      history.length = 0;
      dir = val.grad.map((v) => -v);
      slope = -dotArr(val.grad, val.grad);
    }
    let rate = 1;
    let accepted = false;
    let nextX = x;
    let nextVal = val;
    for (let tr = 0; tr < 28; tr += 1) {
      nextX = Float64Array.from(x, (v, idx) => v + rate * dir[idx]!);
      nextVal = evalOverall(nextX);
      if (nextVal.loss <= val.loss + 1e-4 * rate * slope) {
        accepted = true;
        break;
      }
      rate *= 0.5;
    }
    if (!accepted) {
      status = "line_search_stopped";
      break;
    }
    const dx = nextX.map((v, idx) => v - x[idx]!);
    const dy = nextVal.grad.map((v, idx) => v - val.grad[idx]!);
    const sy = dotArr(dx, dy);
    if (sy > 1e-12) {
      history.push({ s: dx, y: dy, rho: 1 / sy });
      if (history.length > 8) history.shift();
    }
    x = nextX;
    val = nextVal;
    iterations = it + 1;
  }

  const afterRows = recomputeOverallRows(rows, val.weightsObj, {
    minCoveredDomains: 4,
  });
  const afterBySlug = new Map(afterRows.map((r) => [r.modelSlug, r]));

  return {
    status,
    iterations,
    weights: val.weightsObj,
    klDivergence: val.kl,
    preferences: validPrefs.map((pref, idx) => {
      const ba = rowBySlug.get(pref.aSlug)!;
      const bb = rowBySlug.get(pref.bSlug)!;
      const aa = afterBySlug.get(pref.aSlug) ?? ba;
      const ab = afterBySlug.get(pref.bSlug) ?? bb;
      return {
        id: pref.id,
        aSlug: pref.aSlug,
        bSlug: pref.bSlug,
        relation: pref.relation,
        confidence: pref.confidence,
        targetGap: pref.relation === "tie" ? 0 : pref.gap,
        beforeGap: ba.score - bb.score,
        afterGap: aa.score - ab.score,
        loss: val.pLosses[idx] ?? 0,
        sharedBenchmarks: 0,
      };
    }),
  };
}
