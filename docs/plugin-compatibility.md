# Reference compatibility

MangaScale reads two things written by the reference project: pipeline presets
and plugin manifests. This page records what is actually exercised and what a
plugin host would still need. It is not a compatibility claim: a manifest that
parses is classified, not executed.

## Presets

`pipeline::preset` parses the runner config in both shapes: the flat array of
nodes and `{ "nodes": [...], "preprocess": [...] }`. `src/pipeline/preset.rs`
maps the subset this build runs and rejects the rest with the node index, type
and field.

| Reference node            | Status                                                   |
| ------------------------- | -------------------------------------------------------- |
| `file_reader` (`rgb`)     | Supported; the app opens one image                       |
| `upscale` (`F32`, exact)  | Supported; model name resolves to an installed `.onnx`    |
| `resize` (`percent`)      | Supported                                                |
| `file_writer`             | Supported; PNG/JPEG, written via a temp file             |
| `folder_reader` / `folder_writer` | Not supported: the prototype opens one image     |
| `level`, `cvt_color`, `sharp`, `halftone`, `noise`, `hyst_norm` | Not supported |
| `download` / `unarchive` preprocess | Counted and reported, not executed            |
| `dtype` other than `F32`, `target_scale` | Rejected with an actionable error   |

Two fixtures drive the tests: `tests/fixtures/preset-file-pipeline.json` (the
runner's own node shape) and `tests/fixtures/preset-malformed.json` (a missing
`upscale.model`). A stock editor preset with `folder_reader` is rejected on
purpose and the error says why.

The end-to-end check used the same 4x FP32 checkpoint, input image and 256 px
exact tiling in the reference runner and in MangaScale. On 320x224 and
1600x1200 inputs the 4x outputs differ by at most 2/255 per channel (PSNR 51.1
to 51.6 dB); sampled tile seams differ by at most 1-2/255, i.e. rounding level.

A second check used the official Real-ESRGAN x4plus checkpoint (RRDBNet, 23
blocks, FP32; project and released weights BSD-3-Clause, Copyright (c) 2021
Xintao Wang), exported to ONNX with opset 17 and dynamic height/width. On the
320x224 fixture with one 512 px exact tile, the FP32 CUDA output differs from
the official PyTorch implementation by at most 3/255 per channel (mean 0.017,
PSNR 65.6 dB). Weights are not bundled in the repository or release; the user
supplies a licensed `.onnx` model.

## Plugin manifests

`compat::parse_manifest` accepts the reference schema: id, name, semantic
version, API generation 2, entry, optional SHA-384 integrity, capability list,
optional `requires`, and the `page`/`worker` sandbox. The rules mirror
`src/lib/plugins/manifest.ts`, including "a worker plugin may only ask for
`pipeline`".

The Settings pane's "Check plugin…" button reads a manifest (up to 64 KiB) and
shows the verdict and the required host, without running the code. Both unmodified
example manifests in `tests/fixtures/plugins/` pass the reader:

| Example                   | Sandbox | Capabilities                     | Execution requirement |
| ------------------------- | ------- | -------------------------------- | --------------------- |
| `reline.writer-suffix`    | worker  | `pipeline`                       | isolated JavaScript runtime, no DOM |
| `reline.sequence`         | page    | `ui`, `storage`, `run`, `config`, `store`, `i18n` | browser page with the Reze editor runtime (DOM) |

`compat::executed_plugins()` returns `0`: this build has no JavaScript engine or
browser host, so neither plugin runs. Opening a native screen that cannot
execute the plugin is not evidence of compatibility.

### Hooks a future host must provide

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

### Optional host design

- **Worker plugins** are plain ES modules with no imports. A small JavaScript
  runtime (for example QuickJS through Rust bindings) could run `beforeRun`
  with the typed preset JSON as the only input, a wall-clock limit and a size
  limit on the returned config. That host is not part of the default release and
  is not implemented yet.
- **Page plugins** load the editor's own `reze-js` runtime from
  `globalThis.__RELINE__`, render components and touch the page. They need an
  embedded browser (WebView2 on Windows) served by an optional compatibility
  host; a native GPUI renderer cannot substitute for it. Keep that host outside
  the base executable and do not treat it as a renderer for GPUI.

## Wire protocol

The reference runner protocol is one MessagePack map per frame:
`{ "m": method, "id": request_id, "d": payload }`. Client methods include
`start`, `stop`, `status`, `attach`, `echo`, `ls`, and the config/model calls;
server events include `accepted`, `progress`, `done`, `error` and the matching
replies. MangaScale preserves the preset/config keys exactly (verified by
running the same config through the reference runner) but does not implement a
WebSocket server or client yet. A typed codec and transport belong in
`src/compat/` if a runner bridge is added; nothing in the editor depends on the
protocol today.

## Honest limits

- One image at a time; PNG and JPEG only.
- Three-channel models only; FP32 only; the model defines the scale. Only the
  two architectures above were verified end to end; other graphs need their own
  operator-export and output check.
- Exact and whole-image tiling; fixed 32 px overlap. Source images are checked
  from their header and both sources and results larger than 40 MP are refused
  before an image buffer is allocated.
- Manifest files are read up to 64 KiB and presets up to 4 MiB; larger files are
  refused instead of parsed.
- The runtime folder is looked up again on each run start, so a runtime installed
  after launch is used without restarting the application.
- Windows is the only measured platform. The runtime folder is portable in
  layout, but macOS/Linux builds have no file dialogs and are untested.
