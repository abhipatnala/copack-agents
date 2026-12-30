#!/usr/bin/env node
/**
 * Zero-dependency build script for `openclaw-copack`.
 *
 * Uses Node's built-in `module.stripTypeScriptTypes()` to emit pure ESM
 * JavaScript (`dist/core.js`, `dist/index.js`) from `src/*.ts` so the plugin
 * runs on Node 20+ without a TypeScript loader and satisfies ClawHub's
 * compiled-runtime check.
 *
 * Usage:
 *   node scripts/build.mjs          # write dist/*.js
 *   node scripts/build.mjs --check  # exit non-zero if dist/*.js is stale
 */

import fs from "node:fs";
import { stripTypeScriptTypes } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PKG_ROOT = path.resolve(__dirname, "..");
const SRC_DIR = path.join(PKG_ROOT, "src");
const DIST_DIR = path.join(PKG_ROOT, "dist");
const CHECK_ONLY = process.argv.includes("--check");

const FILES = ["core.ts", "index.ts"];

function compileTsToJs(tsSource) {
  const stripped = stripTypeScriptTypes(tsSource, { mode: "strip" });
  // Rewrite local `.ts` relative specifiers to `.js` in emitted runtime files.
  const rewritten = stripped.replace(/(from\s+["']\.\/[^"']+)\.ts(["'])/g, "$1.js$2");
  return `// Auto-generated from src/ by scripts/build.mjs — do not edit directly.\n${rewritten}`;
}

if (!CHECK_ONLY) {
  fs.mkdirSync(DIST_DIR, { recursive: true });
}

let stale = false;
for (const file of FILES) {
  const srcPath = path.join(SRC_DIR, file);
  const outName = file.replace(/\.ts$/, ".js");
  const outPath = path.join(DIST_DIR, outName);
  const expected = compileTsToJs(fs.readFileSync(srcPath, "utf8"));

  if (CHECK_ONLY) {
    const actual = fs.existsSync(outPath) ? fs.readFileSync(outPath, "utf8") : null;
    if (actual !== expected) {
      console.error(`Stale or missing compiled artifact: dist/${outName} (run \`npm run build\`)`);
      stale = true;
    }
  } else {
    fs.writeFileSync(outPath, expected, "utf8");
    console.log(`Built dist/${outName} (${Buffer.byteLength(expected, "utf8")} bytes)`);
  }
}

if (stale) {
  process.exit(1);
}
