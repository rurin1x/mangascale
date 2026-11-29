# Reference compatibility

MangaScale reads two things written by the reference project: pipeline presets
and plugin manifests. This page records what is actually exercised and what
still needs an external host. A worker plugin is installed and executed; a page
plugin is classified and refused until a browser host exists.

## Presets

`pipeline::preset` parses the runner config in both shapes: the flat array of
nodes and `{ "nodes": [...], "preprocess": [...] }`. `src/pipeline/preset.rs`
maps the subset this build runs and rejects the rest with the node index, type
and field.

| Reference node            | Status                                                   |
| ------------------------- | -------------------------------------------------------- |
| `file_reader`             | Supported; `rgb`/`gray`/`dynamic`, one image              |
| `folder_reader`           | Supported; ordered queue with optional recursion and `${path}.zip` extraction |
| `upscale`                 | Supported with FP32; `exact` and `no_tiling`; `max` is accepted as the same whole-image mode; target scale may downscale within the model's native scale |
| `resize`                  | Supported; width, height, absolute and percent modes; every reference filter and DPID mode |
| `file_writer`             | Supported; PNG/JPEG, written via a temp file             |
| `folder_writer`           | Supported; collision-safe names, PNG/JPEG; PSD options round-trip but PSD composition is refused |
| `level`, `cvt_color`, `sharp`, `screentone`, `noise`, `hyst_norm` | Supported; screentone grey/rgb/hsv/cmyk modes use the PEPELINE matrices |
| `dtype` other than `F32`  | Rejected with an actionable error                        |
| Unknown node or option    | Refused per node, keeping its original position in the editor |

Two fixtures drive the tests: `tests/fixtures/preset-file-pipeline.json` (the
runner's own node shape) and `tests/fixtures/preset-malformed.json` (a missing
`upscale.model`). Stock reader/writer presets round-trip through the same
parser; tests also cover folder presets, unavailable fields and unsupported
nodes with their node index in the error.

An end-to-end check used the same FP32 checkpoint, input image and 256 px
exact tiling in the reference runner and in MangaScale. Outputs matched within
rounding error, including sampled tile boundaries. The record and exact numbers
stay in the untracked benchmark log; they are not part of the public tree.
Verified scale factors and architectures are listed in the honest-limits
section below.

No model weights are bundled in this repository or in a release. The user
supplies a licensed `.onnx` model; third-party notices for the inference
runtime and the native dependencies are shipped next to the executable.

## Plugin manifests

`compat::parse_manifest` accepts the reference schema: id, name, semantic
version, API generation 2, entry, optional SHA-384 integrity, capability list,
optional `requires`, and the `page`/`worker` sandbox. The rules mirror
`src/lib/plugins/manifest.ts`, including "a worker plugin may only ask for
`pipeline`".

The Plugins pane accepts a local `plugin.json` (up to 64 KiB), reads its
metadata, shows every requested capability and installs only the capabilities
the user leaves granted. Installation copies the checked bundle into the app
configuration folder, so later runs use the installed bytes rather than the
folder the user picked. An installed worker plugin whose pipeline grant remains
enabled is applied automatically before every run; the transformed config is
validated before the pipeline starts. Both unmodified example manifests in
`tests/fixtures/plugins/` pass the reader:

| Example                   | Sandbox | Capabilities                     | Execution requirement |
| ------------------------- | ------- | -------------------------------- | --------------------- |
| `reline.writer-suffix`    | worker  | `pipeline`                       | optional Node host, executed |
| `reline.sequence`         | page    | `ui`, `storage`, `run`, `config`, `store`, `i18n` | browser page with the Reze editor runtime (DOM) |

`compat::executed_plugins()` counts plugins bundled into the base executable and
remains `0`. Worker plugins run through the optional external host described
below; page plugins still need a browser host.

### Hooks a full plugin host must provide

From `docs/PLUGINS.en.md` and `src/lib/plugins/runtime.ts`:

- `nodes.define/patch/hide/get/list/create` — node type definitions, forms,
  defaults, schema, `toPure`/`fromPure`, validation.
- `ui.slot/override/panelTab/styles/kit` — Reze components and editor controls.
- `pipeline.use(import.parse, import.sanitize, validate, toPure.node,
  toPure.config, beforeRun, export.serialize, ws.send, ws.receive,
  store.action)`.
- `store.nodes/dispatch/action/observe`; `ws.method/call/on/open` with
  valibot schemas; `i18n.add/text/t`; `storage` under a plugin prefix;
  `run.start/stop/phase/progress/onFinish`; `config.analyze/toPure/fromPure/
  parse/replaceStack`.
- Worker tier: `api.id`, `api.version`, `api.log`, `api.onDispose` and
  `pipeline.beforeRun(config) -> config`; no DOM, no storage, no editor objects.
  The shipped host exposes everything except `onDispose`; the tested plugin does
  not call it.

### Worker plugin host (implemented, optional)

`compat-host/run.mjs` is a dependency-free Node 22+ host. The base GPUI package
does not include Node or this host. It is found through
`MANGASCALE_PLUGIN_HOST`, `plugin-host/run.mjs`, or `compat-host/run.mjs` next to
the executable or working directory. The app spawns it as a separate process
with Node's permission model (`--experimental-permission --allow-worker`, read
access only to the plugin directory, host directory and a private temp
directory).

The host checks the 64 KiB manifest, API 2, `sandbox: worker`, the `pipeline`
capability, entry containment and the 1 MiB entry limit, and verifies
`sha384-<base64>` when present. Plugin, host and temporary paths containing
`,` or `*` are rejected because Node encodes a permission list as one
comma-separated string; plugin logs and returned configs are bounded. It evaluates the entry in a resource-limited
worker with only:

```js
{ id, version, log(...), pipeline: { beforeRun(fn) } }
```

`api.onDispose` is not exposed by this first host; the tested example does not
use it. Activation has a 5 s limit and `beforeRun` 10 s. The only data crossing the
boundary is the run config; the returned config is validated and used for the
run that triggered the hook, matching the reference's automatic `beforeRun`
point. The editor never executes a worker plugin outside a run.

Live check: an installed copy of the unmodified `writer-suffix.js` example from
`examples/writer-suffix` logged `ready (v1.0.0)` and rewrote the `folder_writer`
output path with `-sandboxed`. The following CUDA run wrote
`plugin-run-out-sandboxed/synthetic-manga.png` at 2800×1960 and left the plain
output folder absent. The same check also runs headlessly with
`node compat-host/run.mjs <manifest> <config-in> <config-out>`. This exercises
`api.log`, `api.version`, `pipeline.beforeRun`, manifest/entry limits and the
filesystem permission allow-list; no DOM, Worker Web API, storage, network or
node registration was used.

The host is a compatibility boundary, not a hard security sandbox. Node's
permission model limits the filesystem paths the child process may read or
write, but Node does not restrict network access or the globals available to
worker code. Run only trusted plugin code; page plugins remain limited to the
optional browser host.

The live check used the source example unchanged:
`examples/writer-suffix/manifest.json` has no integrity pin and its
`writer-suffix.js` is byte-identical to the reference. The generated public copy
`.omp/references/reline-web-v2/public/plugins/examples/writer-suffix/plugin.json`
instead carries a stale pin (`sha384-KUpShL2J…`, while the entry hashes to
`sha384-SiCVbZBr…`); running that copy exits 1 with
`plugin host: entry does not match the manifest integrity`. The public copy is
the fail-closed negative fixture; `tests/fixtures/plugins/writer-suffix.json`
keeps the same pinned manifest for manifest parsing. Reproduce the host alone
with:

```
node compat-host/run.mjs <plugin.json> <config-in.json> <config-out.json>
```

- **Page plugins** load the editor's own `reze-js` runtime from
  `globalThis.__RELINE__`, render components and touch the page. They need an
  embedded browser (WebView2 on Windows) served by an optional compatibility
  host; a native GPUI renderer cannot substitute for it. The `sequence` plugin
  remains blocked on that browser host and is not claimed as executed.

## Wire protocol

The reference runner protocol is one MessagePack map per frame:
`{ "m": method, "id": request_id, "d": payload }`. Client methods include
`start`, `stop`, `status`, `attach`, `echo`, `ls`, and the config/model calls;
server events include `accepted`, `progress`, `done`, `error` and the matching
replies. MangaScale preserves the preset/config keys exactly (verified by running the
same config through the reference runner) but does not implement a WebSocket
server or client yet. `compat::protocol` pins the envelope and the
start/progress/done/error/stop payloads against recorded MessagePack fixtures in
`tests/fixtures/protocol/`; four tests decode them. A transport belongs in
`src/compat/` if a runner bridge is added; nothing in the editor depends on it
today.

## Honest limits

- ZIP extraction runs on a background task before a batch and accepts
  `${path}.zip`; it stages into a private folder and merges only after the
  archive validates. tar/7z/rar archives are not decoded. PSD postprocessing
  options round-trip but composition is not implemented.
- Folder batches are sequential; one image is decoded at a time and queue
  entries are processed in sorted path order. PNG and JPEG only. Output names
  are reserved at scan time; a batch item fails rather than replacing a file
  that appears after planning.
- `enabled` flags survive preset import and export; disabled nodes are saved
  with their options. Unknown nodes are re-inserted at their original index.
- Three-channel models only; FP32 only; the model defines the scale. Reader
  modes `rgb`, `gray` and `dynamic` are preserved. `gray` converts with BT.709
  luma to neutral RGB before a three-channel model; a one-channel checkpoint is
  not supported. The nine local catalogue ONNX files load and run on CUDA at
  64×64; the four stock presets were compared with PyTorch, and other graphs
  still need their own operator-export and output check. The DAT export is FP32
  despite its BF16 filename and rejects inputs larger than 64×64.
- Exact and whole-image tiling; fixed 32 px overlap. Source images are checked
  from their header and both sources and results larger than 40 MP are refused
  before an image buffer is allocated.
- Manifest files are read up to 64 KiB, plugin entries up to 1 MiB and presets up
  to 4 MiB; larger files are refused instead of parsed.
- The runtime folder, Node plugin host and GPU libraries are looked up on each
  run, so an installation after launch is used without restarting.
- Windows is the only measured platform. The runtime folder is portable in
  layout. A Linux build in WSL failed in the upstream GPUI dependency chain:
  `xattr 0.2.3` does not compile with the locked `libc` because `ENOATTR` is
  absent. macOS was attempted as a cross-target check only; it fails in
  `ring 0.17.14`'s build script because this host has no C compiler or Apple
  SDK, so no macOS binary exists. UI file dialogs are Windows-only.
- The optional Node host is not bundled in the application archive. Node 22.17
  was used for the live plugin check; other Node versions were not measured.
