# AutoSort (`raw_culler_rs`) — Local AI RAW Photo Culling Studio

**100% local, offline, non-destructive** RAW photo culling application built in **Rust** with a native **Slint** desktop UI, **ONNX Runtime**, and **SQLite**.

## Project Layout

```text
AutoSort/
├── raw_culler_rs/          # Rust Cargo workspace (core, db, raw, models, pipeline, ui)
├── models/                 # Downloaded ONNX models, tokenizer & CLIP text cache (.json)
├── photo/                  # Sample RAW (.ARW) photos
├── .github/workflows/      # CI/CD release workflow (macOS .dmg & Windows installer)
├── .cargo/                 # Local Cargo config & registry cache
├── .rustup/                # Local Rust toolchain
└── README.md
```

See [raw_culler_rs/README.md](raw_culler_rs/README.md) for architecture details, licensing notes, and workspace layout.

## Quick Start

```bash
cd raw_culler_rs

# Run workspace unit & E2E tests (offline via mock-models)
cargo test --workspace --features culler-ui/mock-models

# Launch the native Slint desktop UI
cargo run --release -p culler-ui

# Headless batch run in mock-models mode
cargo run -p culler-ui -- --mock-models --headless-folder ../photo --out-dir ./out_preview
```
