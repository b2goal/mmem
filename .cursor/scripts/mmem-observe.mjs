#!/usr/bin/env node

import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { spawnSync } from "node:child_process";

const root = process.cwd();
const raw = readFileSync(0, "utf8");

function pythonCandidates() {
  const candidates = [];
  if (process.env.MMEM_PYTHON) candidates.push(process.env.MMEM_PYTHON);
  if (process.env.VIRTUAL_ENV) {
    candidates.push(join(process.env.VIRTUAL_ENV, "Scripts", "python.exe"));
    candidates.push(join(process.env.VIRTUAL_ENV, "bin", "python"));
  }
  candidates.push(join(root, ".venv", "Scripts", "python.exe"));
  candidates.push(join(root, ".venv", "bin", "python"));
  candidates.push("python");
  return candidates.filter((candidate, index) =>
    candidate === "python" || (existsSync(candidate) && candidates.indexOf(candidate) === index)
  );
}

const env = {
  ...process.env,
  MMEM_DATA_DIR: process.env.MMEM_DATA_DIR || join(root, ".mmem-data"),
};

let result = null;
for (const python of pythonCandidates()) {
  result = spawnSync(python, ["-m", "mmem.codex_hook"], {
    cwd: root,
    env,
    input: raw,
    encoding: "utf8",
    timeout: 8000,
    windowsHide: true,
  });
  if (!result.error || result.error.code !== "ENOENT") break;
}

if (process.env.MMEM_HOOK_DEBUG && result?.error) {
  process.stderr.write(`[mmem-hook] ${result.error.message}\n`);
}

// Hooks are observation-only and fail-open. Never block or deny the host
// action because mmem, Python, or the daemon is unavailable.
process.stdout.write("{}\n");
process.exit(0);
