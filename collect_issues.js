/**
 * collect_issues.js — GitHub REST API v3 Closed-Issue Collector & Regex Sanitizer
 *
 * Usage:
 *   npm install octokit cli-progress
 *   GITHUB_TOKEN=ghp_xxx node collect_issues.js
 *
 * Transparency Note (see Paper Section 3.1 & Section 5.3):
 *   `cleanIssueBodyArchived` reproduces the exact 8-stage regex pipeline executed
 *   during the 2026-10-31 ingestion (including the unargumented `.replace('')` call
 *   that prepended "undefined" to stored `body` strings; `analyze_v2.py` subtracts
 *   this 9-character prefix when computing `body_length`).
 *   `cleanIssueBodyRecommended` provides the corrected line-anchored sanitizer
 *   recommended for future re-collections (adding `state_reason`).
 */

import { Octokit } from "octokit";
import * as fs from "fs";
import cliProgress from "cli-progress";

const token = process.env.GITHUB_TOKEN;
if (!token) {
  console.error("Error: Set GITHUB_TOKEN environment variable before running.");
  process.exit(1);
}

const octokit = new Octokit({ auth: token });

const projects = [
  { owner: "microsoft", repo: "vscode" },
  { owner: "grafana", repo: "grafana" },
  { owner: "angular", repo: "angular" },
  { owner: "ClickHouse", repo: "ClickHouse" },
  { owner: "twbs", repo: "bootstrap" },
  { owner: "nodejs", repo: "node" },
  { owner: "hashicorp", repo: "terraform" },
  { owner: "npm", repo: "npm" },
  { owner: "facebook", repo: "react" },
  { owner: "sveltejs", repo: "svelte" },
  { owner: "traefik", repo: "traefik" },
  { owner: "prometheus", repo: "prometheus" },
  { owner: "supabase", repo: "supabase" },
  { owner: "tailwindlabs", repo: "tailwindcss" },
  { owner: "yarnpkg", repo: "yarn" },
  { owner: "outline", repo: "outline" },
  { owner: "material-components", repo: "material-components-android" },
  { owner: "mysqljs", repo: "mysql" },
  { owner: "nginx", repo: "nginx" },
];

// Exact sanitizer executed during the 2026-10-31 collection
export function cleanIssueBodyArchived(body) {
  if (!body) return "";
  let cleaned = body
    .replace(/```[\s\S]*?```/g, "")          // 1. Multiline fenced code blocks
    .replace(/`[^`]*`/g, "")                 // 2. Inline code spans
    .replace(/<[^>]*>?/gm, "")               // 3. HTML tags
    .replace(/#+.*/g, "")                    // 4. Markdown headers
    .replace(/(?:-|\*) \[[xX ]\].*/g, "")    // 5. Template checkbox lines
    .replace(/_No response_/g, "")           // 6. Template placeholders
    .replace(/https?:\/\/[^\s]+/g, "")       // 7. HTTP/HTTPS URLs
    .replace(/(\*\*|__)(.*?)\1/g, "$2")      // 8a. Bold markers
    .replace(/(\*|_)(.*?)\1/g, "$2")         // 8b. Italic markers
    .replace("");                            // Note: prepends "undefined" in JS
  return cleaned.replace(/\s+/g, " ").trim();
}

// Recommended sanitizer for future replications (fixes edge cases i-iv)
export function cleanIssueBodyRecommended(body) {
  if (!body) return "";
  return body
    .replace(/```[\s\S]*?```/g, "")
    .replace(/`[^`]*`/g, "")
    .replace(/<\/?[a-zA-Z][^>\n]*>/g, "")
    .replace(/^#+\s+.*/gm, "")
    .replace(/^(?:-|\*) \[[xX ]\].*/gm, "")
    .replace(/_No response_/g, "")
    .replace(/https?:\/\/[^\s]+/g, "")
    .replace(/(\*\*|__)(.*?)\1/g, "$2")
    .replace(/(^|\s)\*([^\s*][^*]*?)\*(?=\s|$)/g, "$1$2")
    .replace(/\s+/g, " ")
    .trim();
}

(async () => {
  for (const project of projects) {
    console.log(`\nFetching closed issues for ${project.owner}/${project.repo}...`);
    const progressBar = new cliProgress.SingleBar(
      { format: "Fetching |{bar}| {value} items", hideCursor: true },
      cliProgress.Presets.shades_classic
    );
    progressBar.start(100, 0);

    const allRawIssues = [];
    let fetchedCount = 0;

    const iterator = octokit.paginate.iterator("GET /repos/{owner}/{repo}/issues", {
      owner: project.owner,
      repo: project.repo,
      state: "closed",
      per_page: 100,
      sort: "created",
      direction: "asc",
      headers: { "X-GitHub-Api-Version": "2022-11-28" },
    });

    for await (const response of iterator) {
      allRawIssues.push(...response.data);
      fetchedCount += response.data.length;
      progressBar.update(fetchedCount, { total: fetchedCount + 100 });
    }
    progressBar.stop();

    const cleanDataset = allRawIssues
      .filter((item) => !item.pull_request)
      .map((item) => {
        const processedBody = cleanIssueBodyRecommended(item.body);
        return {
          url: item.url,
          number: item.number,
          state: item.state,
          state_reason: item.state_reason || null,
          title: item.title,
          body: processedBody,
          body_length: processedBody.length,
          comments: item.comments,
          labels: (item.labels || []).map((l) => (typeof l === "string" ? l : l.name)),
          created_at: item.created_at,
          closed_at: item.closed_at,
        };
      })
      .filter((item) => item.body.length > 15);

    const filename = `${project.owner}_${project.repo}_issues_V2.jsonl`;
    fs.writeFileSync(
      filename,
      cleanDataset.map((item) => JSON.stringify(item)).join("\n"),
      "utf8"
    );
    console.log(`Saved ${cleanDataset.length} valid issues to ${filename}`);
  }
})();
