import type {
  CoreRankingDomainSlug,
  ExtendedRankingDomainSlug,
  RankingDomainConfig,
  RankingDomainSlug,
} from "./types.ts";

export const CORE_DOMAIN_SLUGS: readonly CoreRankingDomainSlug[] = [
  "reasoning",
  "coding",
  "agentic",
  "math",
  "knowledge",
  "science",
];

export const EXTENDED_DOMAIN_SLUGS: readonly ExtendedRankingDomainSlug[] = [
  "multimodal",
  "long-context",
  "writing",
  "professional",
  "cybersecurity",
];

export const ALL_RANKING_DOMAIN_SLUGS: readonly RankingDomainSlug[] = [
  ...CORE_DOMAIN_SLUGS,
  ...EXTENDED_DOMAIN_SLUGS,
];

export const RANKING_DOMAIN_ALIASES: Record<string, RankingDomainSlug> = {
  agent: "agentic",
  vertical: "professional",
  specialist: "professional",
};

export const RANKING_DOMAINS: RankingDomainConfig[] = [
  {
    slug: "reasoning",
    name: "Reasoning",
    shortName: "Reasoning",
    isCore: true,
    defaultWeight: 0.2,
    accent: "#6366f1",
  },
  {
    slug: "coding",
    name: "Coding & SWE",
    shortName: "Coding",
    isCore: true,
    defaultWeight: 0.25,
    accent: "#10b981",
  },
  {
    slug: "agentic",
    name: "Agentic Work",
    shortName: "Agents",
    isCore: true,
    defaultWeight: 0.25,
    accent: "#0ea5e9",
  },
  {
    slug: "math",
    name: "Mathematics",
    shortName: "Math",
    isCore: true,
    defaultWeight: 0.1,
    accent: "#f59e0b",
  },
  {
    slug: "knowledge",
    name: "Knowledge",
    shortName: "Knowledge",
    isCore: true,
    defaultWeight: 0.1,
    accent: "#8b5cf6",
  },
  {
    slug: "science",
    name: "Science",
    shortName: "Science",
    isCore: true,
    defaultWeight: 0.1,
    accent: "#14b8a6",
  },
  {
    slug: "multimodal",
    name: "Multimodal",
    shortName: "Multimodal",
    isCore: false,
    defaultWeight: 0,
    accent: "#ec4899",
  },
  {
    slug: "long-context",
    name: "Long Context",
    shortName: "Long Context",
    isCore: false,
    defaultWeight: 0,
    accent: "#3b82f6",
  },
  {
    slug: "writing",
    name: "Writing & IF",
    shortName: "Writing",
    isCore: false,
    defaultWeight: 0,
    accent: "#f97316",
  },
  {
    slug: "professional",
    name: "Professional",
    shortName: "Professional",
    isCore: false,
    defaultWeight: 0,
    accent: "#64748b",
  },
  {
    slug: "cybersecurity",
    name: "Cybersecurity",
    shortName: "Cyber",
    isCore: false,
    defaultWeight: 0,
    accent: "#ef4444",
  },
];

export const RANKING_DOMAIN_MAP: Record<RankingDomainSlug, RankingDomainConfig> =
  Object.fromEntries(RANKING_DOMAINS.map((d) => [d.slug, d])) as Record<
    RankingDomainSlug,
    RankingDomainConfig
  >;

export const AIL_LARGE_DOMAIN_FAMILY_THRESHOLD = 18;

/** Returns the default minimum family coverage required for a domain's main ranking table. */
export function getDefaultDomainMinFamilies(familyCount: number): number {
  return familyCount >= AIL_LARGE_DOMAIN_FAMILY_THRESHOLD ? 3 : 2;
}

export const EXCLUDED_SUBCATEGORIES: ReadonlySet<string> = new Set([
  "Capability Indices",
  "Coding Indices",
  "Embedding Suites",
  "Multimodal Retrieval",
]);

export const EXCLUDED_BENCHMARK_SLUGS: ReadonlySet<string> = new Set([
  "aa-coding-v1-4-codex-time-per-task",
  "aa-coding-v1-4-codex-cost-per-task",
  "aa-coding-index",
  "aa-agentic-index",
  "artificial-analysis-intelligence-index",
  "hermes-index",
  "agent-arena-index",
  "aa-wer",
  "fleurs-asr-wer",
  "open-asr-leaderboard",
  "aa-image-to-video-arena",
  "aa-text-to-video-arena",
  "aa-image-to-video-arena-audio",
  "aa-text-to-video-arena-audio",
]);

export function inferBenchmarkFamily(slug: string): string {
  const s = (slug || "").trim().toLowerCase();
  if (!s) return "unknown";
  if (/^swe-bench/.test(s)) return "swe-bench";
  if (/^frontierswe/.test(s)) return "frontierswe";
  if (/^terminal-?bench-science/.test(s)) return "terminal-bench-science";
  if (/^terminal-?bench/.test(s)) return "terminal-bench";
  if (/^cursorbench/.test(s)) return "cursorbench";
  if (/^frontiercode/.test(s)) return "frontiercode";
  if (/^vibe-code-bench/.test(s)) return "vibe-code-bench";
  if (/^weirdml/.test(s)) return "weirdml";
  if (/^ioi-/.test(s) || s === "vals-ioi") return "ioi";
  if (/^otis-mock-aime|^aime-/.test(s)) return "aime";
  if (/^frontier-?math/.test(s)) return "frontiermath";
  if (/^math(-500)?$/.test(s)) return "math";
  if (/^imo-/.test(s) || /proofbench/.test(s)) return "imo-proof";
  if (/^gpqa/.test(s)) return "gpqa";
  if (/^hle/.test(s)) return "hle";
  if (/^mmlu|^global-mmlu/.test(s)) return "mmlu";
  if (/^arc-agi/.test(s)) return "arc-agi";
  if (/^osworld/.test(s)) return "osworld";
  if (/^pinchbench/.test(s)) return "pinchbench";
  if (/^agents-last-exam/.test(s)) return "agents-last-exam";
  if (/^tau/.test(s)) return "tau-bench";
  if (/^simpleqa/.test(s)) return "simpleqa";
  if (/^livebench/.test(s)) return "livebench";
  if (/^mmmu/.test(s)) return "mmmu";
  if (/^harvey-lab/.test(s) || s === "hlab") return "harvey-legal";
  if (/^gdpval/.test(s)) return "gdpval";
  if (/^automation-?bench/.test(s)) return "automation-bench";
  if (/^healthbench/.test(s)) return "healthbench";
  if (/^benchcad/.test(s)) return "benchcad";
  if (/^cwe-bench/.test(s)) return "cwe-bench";
  if (/^mteb/.test(s)) return "mteb";
  if (/mrcr-v2/.test(s)) return "mrcr-v2";
  if (/^office-?qa/.test(s)) return "office-qa";
  if (/^if-?bench|^ifeval/.test(s)) return "instruction-following";
  if (/^swe-marathon/.test(s)) return "swe-marathon";
  if (/^critpt/.test(s)) return "critpt";
  if (/^aa-omniscience/.test(s)) return "aa-omniscience";
  if (/^aa-briefcase/.test(s)) return "aa-briefcase";
  if (/^parsebench/.test(s)) return "parsebench";
  if (/^extractbench/.test(s)) return "extractbench";
  if (/^posttrain/.test(s)) return "posttrain-bench";
  if (/^facts-/.test(s)) return "facts";
  if (/^ruler-/.test(s)) return "ruler";
  if (/^hmmt-/.test(s)) return "hmmt";
  if (/^vulcanbench/.test(s)) return "vulcanbench";
  if (/^aa-m?lcr$/.test(s)) return "aa-lcr";
  if (/^toolathlon/.test(s)) return "toolathlon";
  if (/^cybergym|^aa-cybergym/.test(s)) return "cybergym";
  if (/^exploitbench|^exploitgym/.test(s)) return "exploitbench";
  if (/^dayjob/.test(s)) return "dayjob";
  if (/^charxiv/.test(s)) return "charxiv";
  if (/^supergpqa/.test(s)) return "supergpqa";
  if (/^hermes-/.test(s)) return "hermes";
  if (/^sec-?bench/.test(s)) return "sec-bench";
  return s;
}

export function getBenchmarkDomainMemberships(
  slug: string,
  meta?: { category?: string; subcategory?: string },
): Partial<Record<RankingDomainSlug, number>> {
  const s = (slug || "").trim().toLowerCase();
  if (!s || EXCLUDED_BENCHMARK_SLUGS.has(s)) return {};

  const cat = (meta?.category || "General Evaluation").trim();
  const sub = (meta?.subcategory || "").trim();
  if (EXCLUDED_SUBCATEGORIES.has(sub)) return {};

  // Specific cross-domain soft-membership overrides
  if (/^terminal-?bench-science/.test(s)) return { science: 0.85, agentic: 0.35 };
  if (/^terminal-?bench/.test(s)) return { coding: 0.8, agentic: 0.8 };
  if (/^swe-bench-multimodal/.test(s)) return { coding: 0.75, multimodal: 0.5 };
  if (/^swe-bench|^frontierswe|^deepswe|^apex-swe|^swe-marathon|^swe-sweep/.test(s)) {
    return { coding: 1.0, agentic: 0.35 };
  }
  if (s === "scicode") return { science: 0.7, coding: 0.3 };
  if (s === "livebench2-coding") return { coding: 1.0 };
  if (s === "livebench2-reasoning") return { reasoning: 1.0 };
  if (s === "livebench2-research") return { agentic: 0.6, knowledge: 0.4 };
  if (
    s === "livebench2-browser" ||
    s === "livebench2-long-agentic" ||
    s === "livebench2-data-analysis"
  ) {
    return { agentic: 1.0 };
  }
  if (s === "hle-with-tools" || s === "hle-w-tools") {
    return { reasoning: 0.75, knowledge: 0.5, agentic: 0.4 };
  }
  if (/^hle/.test(s)) return { reasoning: 0.9, knowledge: 0.75 };
  if (/^livebench/.test(s)) return { reasoning: 0.5, coding: 0.25, math: 0.25 };
  if (s === "swe-rebench") return { coding: 1.0, agentic: 0.35 };
  if (s === "simple-bench") return { reasoning: 0.8, knowledge: 0.6, professional: 0.2 };
  if (s === "vending-bench-2") return { agentic: 1.0 };
  if (s === "balrog") return { reasoning: 0.5, agentic: 0.5 };
  if (s === "browsecomp" || s === "gaia" || s === "deepsearchqa" || s === "wandr") {
    return { agentic: 0.6, knowledge: 0.4 };
  }
  if (s === "text-arena-coding" || s === "code-arena-webdev") return { coding: 1.0 };
  if (s === "agent-arena") return { agentic: 1.0 };
  if (s === "metr-time-horizons-v1-1" || s === "agenttimebench-v1-1") {
    return { agentic: 0.6, coding: 0.4 };
  }
  if (s === "aa-briefcase-rubric") return { professional: 0.6, agentic: 0.4 };
  if (
    s === "enterpriseops-gym" ||
    s === "jobbench" ||
    s === "aa-itbench" ||
    s === "aa-calendarbench"
  ) {
    return { agentic: 0.65, professional: 0.35 };
  }
  if (s === "design-arena-website") return { multimodal: 0.5, coding: 0.5 };
  if (
    s === "aa-cyber-index" ||
    s === "cyberbench" ||
    s === "cybench" ||
    s === "exploitgym" ||
    s === "exploitbench" ||
    s === "sec-bench-pro" ||
    s === "binaryaudit" ||
    s === "aa-cybergym-e2e" ||
    s === "aa-deepsecbench" ||
    s === "cwe-bench-v2"
  ) {
    return { cybersecurity: 1.0 };
  }
  if (/^tau/.test(s)) return { agentic: 0.5, professional: 0.5 };
  if (/^automation-?bench/.test(s)) return { agentic: 0.6, professional: 0.4 };
  if (s === "aa-analyst-agent") return { agentic: 0.4, professional: 0.6 };

  // Category & subcategory rules
  if (cat === "Coding") return { coding: 1.0 };
  if (cat === "Computer Use") return { agentic: 1.0 };
  if (cat === "Reasoning") return { reasoning: 1.0 };
  if (cat === "Academic") {
    if (sub === "Mathematics") return { math: 1.0 };
    if (sub === "Scientific Reasoning" || sub === "Scientific Computing") return { science: 1.0 };
    if (sub === "Knowledge Exams") return { knowledge: 1.0 };
    return { knowledge: 0.5, reasoning: 0.5 };
  }
  if (cat === "Science & Health") {
    if (sub === "Biology & Genomics") return { science: 1.0 };
    return { science: 0.35, professional: 0.65 };
  }
  if (cat === "Safety & Alignment") {
    if (sub === "Honesty & Factuality") return { knowledge: 1.0 };
    return {};
  }
  if (cat === "Research & Search") return { agentic: 0.6, knowledge: 0.4 };
  if (cat === "Multimodal") return { multimodal: 1.0 };
  if (cat === "Long Context") return { "long-context": 1.0 };
  if (cat === "Language & Creation") return { writing: 1.0 };
  if (cat === "Professional") return { professional: 1.0 };
  if (cat === "Cybersecurity") return { cybersecurity: 1.0 };

  return {};
}
