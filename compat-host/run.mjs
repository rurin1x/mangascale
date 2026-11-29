#!/usr/bin/env node
// Optional worker-plugin host. The GPUI package never imports this file; the
// editor only spawns it when the user applies a worker plugin and Node 22+ is
// available. The plugin runs in a resource-limited worker and sees only the
// config it is handed, matching the reference worker tier.
import { createHash } from "node:crypto";
import { readFile, realpath, rename, stat, writeFile } from "node:fs/promises";
import { dirname, isAbsolute, relative, resolve, sep } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { Worker } from "node:worker_threads";

const MANIFEST_LIMIT = 64 * 1024;
const ENTRY_LIMIT = 1024 * 1024;
const CONFIG_LIMIT = 4 * 1024 * 1024;
const ACTIVATE_TIMEOUT = 5000;
const HOOK_TIMEOUT = 10000;

const BOOTSTRAP = `
const { parentPort } = require("node:worker_threads");
let hook;
const api = {
  id: undefined,
  version: undefined,
  log: (...parts) => parentPort.postMessage({ type: "log", text: parts.map(String).join(" ") }),
  pipeline: { beforeRun: (fn) => { hook = fn; } },
};
parentPort.on("message", async (msg) => {
  if (msg.type === "activate") {
    api.id = msg.id;
    api.version = msg.version;
    try {
      const url = "data:text/javascript;base64," + Buffer.from(msg.code).toString("base64");
      const mod = await import(url);
      await mod.default.activate(api);
      parentPort.postMessage({ type: "ready" });
    } catch (error) {
      parentPort.postMessage({ type: "failed", message: String(error && error.message || error) });
    }
  } else if (msg.type === "beforeRun") {
    try {
      const out = await (hook ? hook(msg.config) : msg.config);
      parentPort.postMessage({ type: "result", config: out === undefined ? msg.config : out });
    } catch (error) {
      parentPort.postMessage({ type: "failed", message: String(error && error.message || error) });
    }
  }
});
`;

function fail(message) {
  process.stderr.write(`plugin host: ${message}\n`);
  process.exit(1);
}

async function readBounded(path, limit, label) {
  const info = await stat(path).catch(() => null);
  if (!info || !info.isFile()) fail(`${label} is not a regular file`);
  if (info.size > limit) fail(`${label} exceeds ${limit} bytes`);
  return readFile(path);
}

async function main() {
  const [manifestPath, configPath, outputPath] = process.argv.slice(2);
  if (!manifestPath || !configPath || !outputPath) {
    fail("usage: run.mjs <manifest.json> <config-in.json> <config-out.json>");
  }
  const manifestBytes = await readBounded(manifestPath, MANIFEST_LIMIT, "manifest");
  let manifest;
  try { manifest = JSON.parse(manifestBytes.toString("utf8")); }
  catch (error) { fail(`manifest is not JSON: ${error.message}`); }
  if (manifest.api !== 2) fail(`unsupported plugin api ${manifest.api}`);
  if (manifest.sandbox !== "worker") fail(`sandbox ${manifest.sandbox} needs a browser host`);
  const caps = Array.isArray(manifest.caps) ? manifest.caps : [];
  if (!caps.includes("pipeline")) fail("worker plugin must request the pipeline capability");
  if (caps.some((cap) => cap !== "pipeline")) fail("worker plugins may only use pipeline");

  const pluginDir = dirname(resolve(manifestPath));
  const entry = resolve(pluginDir, String(manifest.entry || ""));
  const entryReal = await realpath(entry).catch(() => null);
  if (!entryReal) fail(`entry not found: ${manifest.entry}`);
  const inside = relative(pluginDir, entryReal);
  if (inside.startsWith(`..${sep}`) || inside === ".." || isAbsolute(inside)) {
    fail("entry escapes the plugin directory");
  }
  const entryBytes = await readBounded(entryReal, ENTRY_LIMIT, "entry");
  if (typeof manifest.integrity === "string") {
    const match = /^sha384-([A-Za-z0-9+/]{64})$/.exec(manifest.integrity);
    if (!match) fail("integrity must be sha384-<64 base64 characters>");
    const digest = createHash("sha384").update(entryBytes).digest("base64");
    if (digest !== match[1]) fail("entry does not match the manifest integrity");
  }
  const configBytes = await readBounded(configPath, CONFIG_LIMIT, "config");
  const parsed = JSON.parse(configBytes.toString("utf8"));
  const config = Array.isArray(parsed) ? { nodes: parsed } : parsed;

  const worker = new Worker(BOOTSTRAP, {
    eval: true,
    name: manifest.id,
    resourceLimits: { maxOldGenerationSizeMb: 64, stackSizeMb: 4 },
  });
  const logs = [];
  let logBytes = 0;
  let settled = false;
  const stop = (error) => {
    if (settled) return;
    settled = true;
    worker.terminate();
    fail(error);
  };
  const timer = setTimeout(() => stop("activation did not finish within 5 s"), ACTIVATE_TIMEOUT);
  const hookTimer = new Map();
  worker.on("error", (error) => stop(error.message));
  worker.on("message", async (msg) => {
    if (msg.type === "log") {
      const text = String(msg.text);
      if (logBytes + text.length <= 32 * 1024 && logs.length < 256) {
        logs.push(text);
        process.stderr.write(`plugin ${manifest.id}: ${text}\n`);
      }
      logBytes += text.length;
    } else if (msg.type === "ready" && !settled) {
      clearTimeout(timer);
      const callTimer = setTimeout(
        () => stop("beforeRun did not finish within 10 s"),
        HOOK_TIMEOUT,
      );
      hookTimer.set("current", callTimer);
      worker.postMessage({ type: "beforeRun", config });
    } else if (msg.type === "result" && !settled) {
      settled = true;
      clearTimeout(timer);
      clearTimeout(hookTimer.get("current"));
      await worker.terminate();
      const text = JSON.stringify(msg.config, null, 2);
      if (Buffer.byteLength(text) > CONFIG_LIMIT) {
        fail("plugin config exceeds 4 MiB");
      }
      const temp = `${outputPath}.${process.pid}.tmp`;
      await writeFile(temp, text, "utf8");
      await rename(temp, outputPath);
      process.stdout.write(JSON.stringify({ ok: true, logs }) + "\n");
      process.exit(0);
    } else if (msg.type === "failed") {
      stop(msg.message || "plugin failed");
    }
  });
  worker.postMessage({
    type: "activate",
    id: manifest.id,
    version: manifest.version,
    code: entryBytes.toString("utf8"),
  });
}

main().catch((error) => fail(error?.stack || String(error)));
