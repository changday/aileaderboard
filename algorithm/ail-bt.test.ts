import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, it } from "node:test";
import {
  AIL_ADAPTIVE_TANH_MAX,
  AIL_ADAPTIVE_TANH_MIN,
  buildRankingsSnapshot,
  CORE_DOMAIN_SLUGS,
  fitDomainRuler,
  fitOverallDomainRuler,
  getBenchmarkDomainMemberships,
  getDefaultDomainMinFamilies,
  inferBenchmarkFamily,
  normalizeBenchmarkScores,
  RANKING_DOMAIN_MAP,
  recomputeOverallRows,
  ALL_RANKING_DOMAIN_SLUGS,
} from "./index.ts";
import type {
  CoreRankingDomainSlug,
  DatasetBenchmark,
  DatasetModel,
  DatasetScore,
  MethodologyDataset,
} from "./types.ts";

function makeSyntheticModel(
  slug: string,
  name: string,
  providerSlug: string,
): DatasetModel {
  return {
    slug,
    name,
    providerSlug,
    providerName: providerSlug,
    lifecycleStatus: "active",
    accessType: "api-only",
  };
}

function makeSyntheticBenchmark(
  slug: string,
  category: string,
  subcategory = "",
  metricDirection: "higher" | "lower" = "higher",
  benchmarkStatus: "frontier" | "saturated" | "niche" = "frontier",
): DatasetBenchmark {
  return {
    slug,
    shortName: slug,
    family: inferBenchmarkFamily(slug),
    category,
    subcategory,
    metricUnit: "%",
    metricDirection,
    benchmarkStatus,
    domains: getBenchmarkDomainMemberships(slug, { category, subcategory }),
    excluded: Object.keys(getBenchmarkDomainMemberships(slug, { category, subcategory })).length === 0,
  };
}

describe("AIL-BT v2.0 unit tests", () => {
  it("applies strictly monotone log-concave saturation compression with no top-end inversion", () => {
    const raw = new Map<number, number>([
      [0, 60],
      [1, 80],
      [2, 85],
      [3, 90],
      [4, 93],
      [5, 95],
      [6, 97],
      [7, 99],
      [8, 100],
    ]);
    const res = normalizeBenchmarkScores(raw, "higher", "saturated");
    assert.equal(res.isSaturated, true);
    assert.ok(res.saturationFactor >= 0.65);

    const vals = [...raw.keys()].map((i) => res.normMap.get(i)!);
    for (let i = 1; i < vals.length; i += 1) {
      assert.ok(vals[i]! > vals[i - 1]!, `expected strictly increasing at index ${i}`);
    }
    // Check concavity above 0.8 (smaller marginal step near ceiling)
    const stepLow = res.normMap.get(3)! - res.normMap.get(2)!; // 85 -> 90
    const stepHigh = res.normMap.get(7)! - res.normMap.get(5)!; // 95 -> 99
    assert.ok(stepLow > stepHigh, "saturation should compress margins near 100%");
  });

  it("bounds adaptive Top-15 tanhScale and flips lower-is-better metrics", () => {
    const wide = new Map<number, number>(
      Array.from({ length: 25 }, (_, i) => [i, i * 4]),
    );
    const wideNorm = normalizeBenchmarkScores(wide, "higher");
    assert.ok(wideNorm.tanhScale >= AIL_ADAPTIVE_TANH_MIN);
    assert.ok(wideNorm.tanhScale <= AIL_ADAPTIVE_TANH_MAX);

    const lower = new Map<number, number>([
      [0, 2.0],
      [1, 5.0],
      [2, 12.0],
      [3, 30.0],
    ]);
    const lowerNorm = normalizeBenchmarkScores(lower, "lower");
    assert.ok(
      lowerNorm.normMap.get(0)! > lowerNorm.normMap.get(3)!,
      "lower raw score should normalize to higher capability value",
    );
  });

  it("excludes composite indices and non-capability efficiency metrics", () => {
    const excluded = [
      ["aa-intelligence-index-v5-1", "General Evaluation", "Capability Indices"],
      ["vals-index-v2-3", "General Evaluation", "Capability Indices"],
      ["aa-coding-index", "Coding", "Coding Indices"],
      ["aa-wer", "Language & Creation", "Language Understanding"],
      ["agent-arena-index", "Computer Use", ""],
    ] as const;

    for (const [slug, category, subcategory] of excluded) {
      const mem = getBenchmarkDomainMemberships(slug, { category, subcategory });
      assert.deepEqual(mem, {}, `${slug} must be excluded`);
    }

    assert.equal(getDefaultDomainMinFamilies(18), 3);
    assert.equal(getDefaultDomainMinFamilies(17), 2);
  });

  it("does not zero-impute missing scores and widens CI for sparse models", () => {
    const models = [
      makeSyntheticModel("m1", "Model A", "lab-a"),
      makeSyntheticModel("m2", "Model B", "lab-b"),
      makeSyntheticModel("m3", "Model C", "lab-c"),
      makeSyntheticModel("m4", "Model D", "lab-d"),
      makeSyntheticModel("m5", "Model E", "lab-e"),
      makeSyntheticModel("sparse", "Sparse High", "lab-s"),
    ];
    const benchmarks = [
      makeSyntheticBenchmark("arc-agi-2", "Reasoning"),
      makeSyntheticBenchmark("livebench", "General Evaluation"),
      makeSyntheticBenchmark("hle", "Reasoning"),
      makeSyntheticBenchmark("simple-bench", "Reasoning"),
    ];
    const scores: DatasetScore[] = [
      // Dense core models across all 4 benchmarks
      { modelSlug: "m1", benchmarkSlug: "arc-agi-2", score: 85 },
      { modelSlug: "m2", benchmarkSlug: "arc-agi-2", score: 75 },
      { modelSlug: "m3", benchmarkSlug: "arc-agi-2", score: 65 },
      { modelSlug: "m4", benchmarkSlug: "arc-agi-2", score: 55 },
      { modelSlug: "m5", benchmarkSlug: "arc-agi-2", score: 45 },
      { modelSlug: "sparse", benchmarkSlug: "arc-agi-2", score: 85 },

      { modelSlug: "m1", benchmarkSlug: "livebench", score: 82 },
      { modelSlug: "m2", benchmarkSlug: "livebench", score: 72 },
      { modelSlug: "m3", benchmarkSlug: "livebench", score: 62 },
      { modelSlug: "m4", benchmarkSlug: "livebench", score: 52 },
      { modelSlug: "m5", benchmarkSlug: "livebench", score: 42 },

      { modelSlug: "m1", benchmarkSlug: "hle", score: 60 },
      { modelSlug: "m2", benchmarkSlug: "hle", score: 50 },
      { modelSlug: "m3", benchmarkSlug: "hle", score: 40 },
      { modelSlug: "m4", benchmarkSlug: "hle", score: 30 },
      { modelSlug: "m5", benchmarkSlug: "hle", score: 20 },

      { modelSlug: "m1", benchmarkSlug: "simple-bench", score: 70 },
      { modelSlug: "m2", benchmarkSlug: "simple-bench", score: 60 },
      { modelSlug: "m3", benchmarkSlug: "simple-bench", score: 50 },
      { modelSlug: "m4", benchmarkSlug: "simple-bench", score: 40 },
      { modelSlug: "m5", benchmarkSlug: "simple-bench", score: 30 },
    ];

    const snap = buildRankingsSnapshot({ models, benchmarks, scores });
    const rows = snap.domains.reasoning.rows;
    const m1 = rows.find((r) => r.modelSlug === "m1")!;
    const sparse = rows.find((r) => r.modelSlug === "sparse")!;
    assert.ok(sparse.score > 50, "missing benchmarks must not pull sparse model down as 0");
    assert.ok(sparse.ci95 > m1.ci95, "sparse model should have wider 95% CI");
  });

  it("allocates voting budget per benchmark family via geometric mean", () => {
    assert.equal(inferBenchmarkFamily("swe-bench-verified"), "swe-bench");
    assert.equal(inferBenchmarkFamily("swe-bench-pro"), "swe-bench");
    assert.equal(inferBenchmarkFamily("swe-bench-lite"), "swe-bench");

    const models = [
      makeSyntheticModel("m1", "Model 1", "a"),
      makeSyntheticModel("m2", "Model 2", "b"),
      makeSyntheticModel("m3", "Model 3", "c"),
      makeSyntheticModel("m4", "Model 4", "d"),
    ];
    // m1 wins 3 variants of swe-bench; m2 wins 1 independent benchmark (livecodebench)
    const benchmarks = [
      makeSyntheticBenchmark("swe-bench-verified", "Coding"),
      makeSyntheticBenchmark("swe-bench-pro", "Coding"),
      makeSyntheticBenchmark("swe-bench-lite", "Coding"),
      makeSyntheticBenchmark("livecodebench", "Coding"),
    ];
    const scores: DatasetScore[] = [];
    for (const b of ["swe-bench-verified", "swe-bench-pro", "swe-bench-lite"]) {
      scores.push(
        { modelSlug: "m1", benchmarkSlug: b, score: 80 },
        { modelSlug: "m2", benchmarkSlug: b, score: 60 },
        { modelSlug: "m3", benchmarkSlug: b, score: 50 },
        { modelSlug: "m4", benchmarkSlug: b, score: 40 },
      );
    }
    scores.push(
      { modelSlug: "m2", benchmarkSlug: "livecodebench", score: 80 },
      { modelSlug: "m1", benchmarkSlug: "livecodebench", score: 60 },
      { modelSlug: "m3", benchmarkSlug: "livecodebench", score: 50 },
      { modelSlug: "m4", benchmarkSlug: "livecodebench", score: 40 },
    );

    const snap = buildRankingsSnapshot({ models, benchmarks, scores });
    const codingRows = snap.domains.coding.rows;
    const m1 = codingRows.find((r) => r.modelSlug === "m1")!;
    const m2 = codingRows.find((r) => r.modelSlug === "m2")!;
    assert.ok(
      Math.abs(m1.score - m2.score) < 1e-6,
      `3 swe-bench variants should balance 1 livecodebench (got ${m1.score} vs ${m2.score})`,
    );
  });

  it("supports pairwise preference calibration for domains and overall weights", () => {
    const models = [
      makeSyntheticModel("coder", "Coder", "lab-a"),
      makeSyntheticModel("reasoner", "Reasoner", "lab-b"),
      makeSyntheticModel("mid1", "Mid 1", "lab-c"),
      makeSyntheticModel("mid2", "Mid 2", "lab-d"),
    ];
    const benchmarks = [
      makeSyntheticBenchmark("swe-bench-verified", "Coding"),
      makeSyntheticBenchmark("livecodebench", "Coding"),
      makeSyntheticBenchmark("arc-agi-2", "Reasoning"),
      makeSyntheticBenchmark("hle", "Reasoning"),
      makeSyntheticBenchmark("osworld-verified", "Computer Use"),
      makeSyntheticBenchmark("aime-2025", "Academic", "Mathematics"),
      makeSyntheticBenchmark("mmlu-pro", "Academic", "Knowledge Exams"),
      makeSyntheticBenchmark("gpqa-diamond", "Academic", "Scientific Reasoning"),
    ];
    const scores: DatasetScore[] = [
      // Coder excels at coding & agents, weaker on reasoning/math
      { modelSlug: "coder", benchmarkSlug: "swe-bench-verified", score: 90 },
      { modelSlug: "coder", benchmarkSlug: "livecodebench", score: 88 },
      { modelSlug: "coder", benchmarkSlug: "arc-agi-2", score: 45 },
      { modelSlug: "coder", benchmarkSlug: "hle", score: 35 },
      { modelSlug: "coder", benchmarkSlug: "osworld-verified", score: 85 },
      { modelSlug: "coder", benchmarkSlug: "aime-2025", score: 50 },
      { modelSlug: "coder", benchmarkSlug: "mmlu-pro", score: 70 },
      { modelSlug: "coder", benchmarkSlug: "gpqa-diamond", score: 65 },
      // Reasoner excels at reasoning/math/science, weaker on coding
      { modelSlug: "reasoner", benchmarkSlug: "swe-bench-verified", score: 50 },
      { modelSlug: "reasoner", benchmarkSlug: "livecodebench", score: 52 },
      { modelSlug: "reasoner", benchmarkSlug: "arc-agi-2", score: 92 },
      { modelSlug: "reasoner", benchmarkSlug: "hle", score: 85 },
      { modelSlug: "reasoner", benchmarkSlug: "osworld-verified", score: 45 },
      { modelSlug: "reasoner", benchmarkSlug: "aime-2025", score: 95 },
      { modelSlug: "reasoner", benchmarkSlug: "mmlu-pro", score: 82 },
      { modelSlug: "reasoner", benchmarkSlug: "gpqa-diamond", score: 88 },
      // Mid models
      ...["mid1", "mid2"].flatMap((slug, idx) =>
        benchmarks.map((b) => ({
          modelSlug: slug,
          benchmarkSlug: b.slug,
          score: 55 + idx * 5,
        })),
      ),
    ];

    const snap = buildRankingsSnapshot({ models, benchmarks, scores });
    const domainFit = fitDomainRuler(snap.domains.coding.sparse, [
      {
        id: "p1",
        aSlug: "mid2",
        bSlug: "mid1",
        relation: "stronger",
        confidence: 1,
        gap: 10,
      },
    ]);
    assert.ok(domainFit.scoresBySlug.mid2!.score >= domainFit.scoresBySlug.mid1!.score);

    const overallFit = fitOverallDomainRuler(snap.overallRows, [
      {
        id: "op1",
        aSlug: "coder",
        bSlug: "reasoner",
        relation: "stronger",
        confidence: 1,
        gap: 8,
      },
    ]);
    assert.ok(
      overallFit.preferences[0]!.afterGap > overallFit.preferences[0]!.beforeGap,
      "overall preference calibration should widen coder's gap over reasoner",
    );
  });
});

describe("Exported dataset integrity & reproduction", () => {
  const dataDir = path.resolve(import.meta.dirname, "..", "data");
  const models = JSON.parse(
    readFileSync(path.join(dataDir, "models.json"), "utf8"),
  ) as DatasetModel[];
  const benchmarks = JSON.parse(
    readFileSync(path.join(dataDir, "benchmarks.json"), "utf8"),
  ) as DatasetBenchmark[];
  const scores = JSON.parse(
    readFileSync(path.join(dataDir, "scores.json"), "utf8"),
  ) as DatasetScore[];
  const dataset: MethodologyDataset = { models, benchmarks, scores };

  it("contains only score/structural fields with valid references and no prose", () => {
    const allowedModelKeys = new Set([
      "slug",
      "name",
      "providerSlug",
      "providerName",
      "lifecycleStatus",
      "accessType",
      "releaseDate",
    ]);
    const allowedBenchKeys = new Set([
      "slug",
      "shortName",
      "family",
      "category",
      "subcategory",
      "metricUnit",
      "metricDirection",
      "benchmarkStatus",
      "domains",
      "excluded",
      "paperUrl",
      "leaderboardUrl",
    ]);
    const allowedScoreKeys = new Set(["modelSlug", "benchmarkSlug", "score", "sourceUrl"]);

    const modelSlugs = new Set<string>();
    for (const m of models) {
      for (const k of Object.keys(m)) {
        assert.ok(allowedModelKeys.has(k), `unexpected model key: ${k}`);
      }
      assert.ok(!modelSlugs.has(m.slug), `duplicate model slug: ${m.slug}`);
      modelSlugs.add(m.slug);
    }

    const benchSlugs = new Set<string>();
    for (const b of benchmarks) {
      for (const k of Object.keys(b)) {
        assert.ok(allowedBenchKeys.has(k), `unexpected benchmark key: ${k}`);
      }
      assert.ok(!benchSlugs.has(b.slug), `duplicate benchmark slug: ${b.slug}`);
      benchSlugs.add(b.slug);
    }

    const pairKeys = new Set<string>();
    for (const s of scores) {
      for (const k of Object.keys(s)) {
        assert.ok(allowedScoreKeys.has(k), `unexpected score key: ${k}`);
      }
      assert.ok(modelSlugs.has(s.modelSlug), `dangling modelSlug: ${s.modelSlug}`);
      assert.ok(benchSlugs.has(s.benchmarkSlug), `dangling benchmarkSlug: ${s.benchmarkSlug}`);
      assert.ok(Number.isFinite(s.score), `non-finite score for ${s.modelSlug}/${s.benchmarkSlug}`);
      const pk = `${s.modelSlug}\0${s.benchmarkSlug}`;
      assert.ok(!pairKeys.has(pk), `duplicate score pair: ${pk}`);
      pairKeys.add(pk);
    }
  });

  it("reproduces all 11 domain leaderboards and strict 6/6 overall index", () => {
    const snap = buildRankingsSnapshot(dataset);
    assert.ok(snap.totalModelsEvaluated > 500);
    assert.ok(snap.totalBenchmarksUsed > 250);
    assert.ok(snap.totalFamiliesUsed > 150);
    assert.ok(snap.totalObservations > 10000);

    for (const domSlug of ALL_RANKING_DOMAIN_SLUGS) {
      const dom = snap.domains[domSlug];
      assert.ok(dom.modelCount > 0, `domain ${domSlug} should have models`);
      assert.ok(dom.benchmarkCount > 0, `domain ${domSlug} should have benchmarks`);
      for (const row of dom.rows) {
        assert.ok(Number.isFinite(row.score) && row.score >= 0 && row.score <= 100);
        assert.ok(Number.isFinite(row.ci95) && row.ci95 >= 0);
      }
    }

    const defaultWeights = Object.fromEntries(
      CORE_DOMAIN_SLUGS.map((slug) => [slug, RANKING_DOMAIN_MAP[slug].defaultWeight]),
    ) as Record<CoreRankingDomainSlug, number>;
    const strict = recomputeOverallRows(snap.overallRows, defaultWeights, {
      minCoveredDomains: 6,
      hideRetired: true,
    });
    assert.ok(strict.length > 100);
    for (let i = 0; i < strict.length; i += 1) {
      assert.equal(strict[i]!.rank, i + 1);
      if (i > 0) {
        assert.ok(strict[i - 1]!.score >= strict[i]!.score);
      }
    }
  });
});
