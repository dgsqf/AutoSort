# `raw_culler_rs` — Native Rust + Slint Local AI RAW Photo Culling Studio

A 100% local, offline, non-destructive RAW photo culling application implemented as a modular 6-crate Rust Cargo workspace.

## Workspace Architecture

```text
raw_culler_rs/
├── Cargo.toml                  # Workspace root
├── models_manifest.json        # Pinned ONNX URLs, byte sizes, and SHA-256 digests
├── crates/
│   ├── culler-core/            # Domain types, config, LicenseTier (Free/Pro), errors
│   ├── culler-db/              # SQLite (`rusqlite`) + f32 BLOB embeddings + winner re-election
│   ├── culler-raw/             # Dynamically linked LibRaw (`unpack_thumb`) + `kamadak-exif`
│   ├── culler-models/          # Async SHA-256 downloader (`reqwest`) + `ort` 2.0.0-rc.15 manager
│   ├── culler-pipeline/        # 5-phase culling engine (ingest, classify, cluster, score, export)
│   └── culler-ui/              # Native Slint 1.x dark photography UI + `rfd` native OS dialogs
└── packaging/
    ├── macos/bundle_dmg.sh     # macOS .app + .dmg bundler with Contents/Frameworks/*.dylib
    └── windows/installer.iss   # Windows x86_64 Inno Setup installer bundling *.dll
```

## Commercial & Open-Source Licensing Compliance

- **Slint v1.x (Royalty-Free 2.0 Desktop License):** Includes the mandatory `AboutSlint` attribution component inside the application's **About** dialog.
- **LibRaw (LGPLv2.1):** Dynamically loaded at runtime (`libraw_r.dylib` / `libraw_r.dll` / `libraw_r.so`) via `libloading` so users can replace the shared library freely; zero static LGPL linkage in default builds.
- **ONNX Runtime (`ort = "=2.0.0-rc.15"`, MIT):** Configured with `load-dynamic`, `SessionBuilder::with_auto_device(AutoDevicePolicy::MaxPerformance)`, **CoreML** (macOS), **DirectML** (Windows), and **CPU** fallback with telemetry disabled.

## Strict Single-Model RAM Discipline

`culler-models::ModelsManager` enforces a mutex-backed single-model RAM lease across all 4 ONNX model families:
1. **CLIP ViT-B/32** (`portrait`, `landscape`, `wildlife`, `other` zero-shot classification + 512-D L2 embeddings) -> `drop(session)`
2. **InsightFace (`buffalo_s`)** (SCRFD detector + 5-pt Umeyama alignment + 512-D ArcFace embeddings on `portrait` photos only) -> `drop(session)`
3. **DINOv2-small (`vit-s/14`)** (384-D geometric embeddings + 64-bit DCT `pHash` on subjects with `>= 2` photos only) -> `drop(session)`
4. **MediaPipe Face Mesh** (468-pt landmarks, eye bounding boxes & EAR blink detection on `portrait` photos only) -> `drop(session)`

## Build & Test Commands

```bash
# Run full workspace unit & E2E tests (works offline without ONNX weights via mock-models)
cargo test --workspace --features culler-ui/mock-models

# Launch the native Slint desktop UI (verifies/downloads ./models/ in background)
cargo run --release -p culler-ui

# Launch desktop UI or headless batch run in deterministic mock-models mode
cargo run -p culler-ui -- --mock-models
cargo run -p culler-ui -- --mock-models --headless-folder ../photo --out-dir ./out_preview
```
