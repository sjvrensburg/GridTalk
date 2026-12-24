# Upstream tracking

- Gridcraft: https://github.com/storytold/gridcraft
- Pinned commit: 75bd528a468fd42a1ad2855fd82a1d691c35bcec (vendor/gridcraft submodule; synced 2026-12-24; upstream's nightly `v0.20.0-nightly.20261224`, after release v0.20.0)
- Gridcraft's file readers depend on https://github.com/storytold/craft-libs crates at one git revision, set in `vendor/gridcraft/Cargo.toml` and recorded in `Cargo.lock`
- ExcelGRAG (port source): https://github.com/sjvrensburg/ExcelGRAG
- Sync cadence: monthly, half-day budget. Update with:
  `git submodule update --remote vendor/gridcraft` then record the new pin here.
