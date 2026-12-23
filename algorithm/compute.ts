import { readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import {
  buildRankingsSnapshot,
  rankDomainRows,
  recomputeOverallRows,
} from "./ail-bt.ts";
import {
  ALL_RANKING_DOMAIN_SLUGS,
  CORE_DOMAIN_SLUGS,
  RANKING_DOMAIN_ALIASES,
  RANKING_DOMAIN_MAP,
} from "./domains.ts";
import type {
  CoreRankingDomainSlug,
  DatasetBenchmark,
  DatasetModel,
  DatasetScore,
  RankingDomainSlug,
} from "./types.ts";

interface CliOptions {
  domain: RankingDomainSlug | null;
  top: number;
  minDomains: 4 | 5 | 6;
  includeRetired: boolean;
  outPath: string | null;
}

function parseArgs(argv: string[]): CliOptions {
  const opts: CliOptions = {
    domain: null,
    top: 20,
    minDomains: 6,
    includeRetired: false,
    outPath: null,
  };

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i]!;
    if (arg === "--domain" && argv[i + 1]) {
      const raw = argv[i + 1]!.trim().toLowerCase();
      const resolved = RANKING_DOMAIN_ALIASES[raw] ?? raw;
      if (!ALL_RANKING_DOMAIN_SLUGS.includes(resolved as RankingDomainSlug)) {
        throw new Error(
          `Unknown domain "${raw}". Valid domains: ${ALL_RANKING_DOMAIN_SLUGS.join(", ")}`,
        );
      }
      opts.domain = resolved as RankingDomainSlug;
      i += 1;
    } else if (arg === "--top" && argv[i + 1]) {
      const n = Number(argv[i + 1]);
      if (!Number.isInteger(n) || n < 1) {
        throw new Error(`Invalid --top value "${argv[i + 1]}". Must be a positive integer.`);
      }
      opts.top = n;
      i += 1;
    } else if (arg === "--min-domains" && argv[i + 1]) {
      const n = Number(argv[i + 1]);
      if (n !== 4 && n !== 5 && n !== 6) {
        throw new Error(`Invalid --min-domains value "${argv[i + 1]}". Must be 4, 5, or 6.`);
      }
      opts.minDomains = n;
      i += 1;
    } else if (arg === "--include-retired") {
      opts.includeRetired = true;
    } else if (arg === "--out" && argv[i + 1]) {
      opts.outPath = argv[i + 1]!;
      i += 1;
    } else if (arg === "--help" || arg === "-h") {
      console.log(
        [
          "Usage: node algorithm/compute.ts [options]",
          "",
          "Options:",
          `  --domain <slug>         Print a specific domain leaderboard (${ALL_RANKING_DOMAIN_SLUGS.join(", ")})`,
          "  --top <n>               Number of rows to print (default: 20)",
          "  --min-domains <4|5|6>   Minimum covered core domains for overall ranking (default: 6)",
          "  --include-retired       Include retired/deprecated models",
          "  --out <path.json>       Write full JSON rankings snapshot to file",
        ].join("\n"),
      );
      process.exit(0);
    } else {
      throw new Error(`Unknown argument: ${arg}`);
    }
  }

  return opts;
}

function padRight(value: string, width: number): string {
  return value.length >= width ? value.slice(0, width) : value + " ".repeat(width - value.length);
}

function padLeft(value: string, width: number): string {
  return value.length >= width ? value : " ".repeat(width - value.length) + value;
}

function main(): void {
  const opts = parseArgs(process.argv.slice(2));
  const dataDir = path.resolve(import.meta.dirname, "..", "data");

  const models = JSON.parse(readFileSync(path.join(dataDir, "models.json"), "utf8")) as DatasetModel[];
  const benchmarks = JSON.parse(
    readFileSync(path.join(dataDir, "benchmarks.json"), "utf8"),
  ) as DatasetBenchmark[];
  const scores = JSON.parse(readFileSync(path.join(dataDir, "scores.json"), "utf8")) as DatasetScore[];

  const snapshot = buildRankingsSnapshot({ models, benchmarks, scores });

  console.log(
    `${snapshot.algorithmVersion} | ${snapshot.totalModelsEvaluated} models | ${snapshot.totalBenchmarksUsed} atomic benchmarks | ${snapshot.totalFamiliesUsed} families | ${snapshot.totalObservations} observations`,
  );
  console.log("");

  if (opts.domain) {
    const detail = snapshot.domains[opts.domain];
    const rows = rankDomainRows(detail.rows, {
      minFamilies: detail.defaultMinFamilies,
      hideRetired: !opts.includeRetired,
    }).slice(0, opts.top);

    console.log(
      `${detail.config.name} (${opts.domain}) — min ${detail.defaultMinFamilies} families, ${detail.benchmarkCount} benchmarks, ${detail.familyCount} families`,
    );
    console.log(
      `${padLeft("Rank", 4)}  ${padRight("Model", 36)}  ${padRight("Lab", 18)}  ${padLeft("Score", 6)}  ${padLeft("95% CI", 7)}  ${padLeft("Fam", 3)}  ${padLeft("Bench", 5)}`,
    );
    console.log("-".repeat(91));
    for (const row of rows) {
      console.log(
        `${padLeft(String(row.rank), 4)}  ${padRight(row.modelName, 36)}  ${padRight(row.providerName, 18)}  ${padLeft(row.score.toFixed(2), 6)}  ${padLeft(`±${row.ci95.toFixed(2)}`, 7)}  ${padLeft(String(row.families), 3)}  ${padLeft(String(row.benchmarks), 5)}`,
      );
    }
  } else {
    const defaultWeights = Object.fromEntries(
      CORE_DOMAIN_SLUGS.map((slug) => [slug, RANKING_DOMAIN_MAP[slug].defaultWeight]),
    ) as Record<CoreRankingDomainSlug, number>;
    const overallRows = recomputeOverallRows(snapshot.overallRows, defaultWeights, {
      minCoveredDomains: opts.minDomains,
      hideRetired: !opts.includeRetired,
    });
    const shown = overallRows.slice(0, opts.top);

    console.log(
      `AIL Overall Index — min ${opts.minDomains}/6 core domains, ${opts.includeRetired ? "incl. retired" : "active only"} (${overallRows.length} eligible models)`,
    );
    console.log(
      `${padLeft("Rank", 4)}  ${padRight("Model", 36)}  ${padRight("Lab", 18)}  ${padLeft("Score", 6)}  ${padLeft("95% CI", 7)}  ${padLeft("Dom", 3)}  ${padLeft("Bench", 5)}`,
    );
    console.log("-".repeat(91));
    for (const row of shown) {
      console.log(
        `${padLeft(String(row.rank), 4)}  ${padRight(row.modelName, 36)}  ${padRight(row.providerName, 18)}  ${padLeft(row.score.toFixed(2), 6)}  ${padLeft(`±${row.ci95.toFixed(2)}`, 7)}  ${padLeft(`${row.coveredDomains}/6`, 3)}  ${padLeft(String(row.totalBenchmarks), 5)}`,
      );
    }
  }

  if (opts.outPath) {
    const resolvedOut = path.resolve(opts.outPath);
    writeFileSync(resolvedOut, JSON.stringify(snapshot, null, 2) + "\n", "utf8");
    console.log(`\nWrote full snapshot to ${resolvedOut}`);
  }
}

main();
