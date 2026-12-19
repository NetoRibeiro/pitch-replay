# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

Setup (uv, Python 3.12 is the tested version; 3.11+ supported):

```sh
uv venv --python 3.12
uv pip install -e ".[dev,extract]"      # drop ",extract" for the viewer-only env
```

Always run through `uv run --no-editable` (on some setups the editable `.pth` is ignored). Add `--extra extract` whenever extraction deps are needed, otherwise `uv run` re-syncs and removes them (or pass `--no-sync`).

```sh
SDL_VIDEODRIVER=dummy uv run --no-editable --extra extract pytest -q          # full default suite
uv run --no-editable --extra extract pytest tests/test_stats.py::test_name -q # single test
uv run --no-editable --extra extract pytest -m models -q                      # opt-in: downloaded model weights (CPU)
uv run --no-editable pytest -m network -q                                     # opt-in: live open-data download
uv run --no-editable pitch-replay demo --offline --no-view -o build/demo      # quick end-to-end smoke
```

- `pyproject.toml` deselects `network` and `models` markers by default. The renderer performance budget test runs by default (3× allowance when `CI` is set).
- `tests/extract/conftest.py` skips collecting all extraction tests when OpenCV (`cv2`) is absent.
- On Windows, two `test_export.py` tests fail (they fake FFmpeg with a `#!/bin/sh` script), and the timing tests (`test_frame_time_budget`, `test_summary_sixty_seconds_under_two_seconds`) can fail on slower machines; these predate the tactics/stream work.
- Code is formatted with ruff (`uvx ruff format`); there is no separate ruff config.
- If a stale wheel persists: `uv pip install --refresh-package pitch-replay --reinstall-package pitch-replay ".[dev,extract]"`.

## Architecture

Two halves joined by one on-disk contract:

1. **Producers → `Clip`** (`tracking.py`). A clip is a folder with `match.json` + `frames.parquet` (columns `frame, t, track_id, role, x, y, observed, confidence`). `docs/tracking-format.md` is the authoritative spec: centre-origin metres, +x right, +y towards the bottom of the rendered pitch, segments with `usable`/`reason`. `validate_frames` enforces it and raises `TrackingFormatError`. `Clip` builds its frame index once at construction — create a new `Clip` after changing rows.
   - Producers: `importers.py` (Metrica/SkillCorner via kloppy, cached under `~/.cache/pitch-replay` or `$PITCH_REPLAY_CACHE`), `synthetic.py` (offline demo), and `extract/` (video → tracking).
2. **Consumers of `Clip`**: `stats.py` (possession, passes, space control, defensive lines, shape, smoothed speed/sprints), `renderer.py` (`Renderer` draws one RGB numpy frame with skia; `RenderOptions` holds layer toggles), `viewer.py` + `playback.py` (pygame window displaying renderer output), `export.py` (pipes renderer frames to the imageio-ffmpeg executable; failed exports leave no partial file). `cli.py` wires subcommands `demo, import, view, stats, render, stream, calibrate, extract`.
   - `tactics.py`: team lines (defence/midfield/attack by optimal 1D depth split) and plays (possession spells ending in goal / lost / loose / interrupted / end, with `attrs["pass_frames"]`; goals need a crossing between the posts plus a centre-spot kick-off restart, because tracking has no ball height). The renderer computes plays lazily on first use of `ball_path`.
   - `stream.py`: live output. Rendering is slower than real time (~80–220 ms per 1080p frame), so it renders once to an MP4 with live-ingest encoding (`export.stream_codec_args`, silent AAC), then publishes with `ffmpeg -re -c copy -f flv`. The YouTube key comes from `$YOUTUBE_STREAM_KEY`; never print it — use `stream.redact`/`describe`.

HUD stats are running totals through the current frame, precomputed as cumulative arrays so seeking works both ways; `stats.summary()` is whole-clip.

**Visibility semantics are the core invariant.** Unobserved rows carry the last known position; they must never count toward speed, distance, possession, heatmaps, hulls or trails, and frames in unusable segments are excluded from statistics. Renderer and stats changes must preserve this.

### Extraction (`extract/`, optional extra)

`pipeline.run_extract(video, out_dir, ExtractConfig)` runs staged: shot segmentation (`shots.py`) → detection (`detect.py`, RF-DETR default; `Detector` protocol returns `DET_COLUMNS` dataframe) → ByteTrack (`track.py`) → per-frame image→pitch homographies from a mapper (`calibration.KeyframeFlowMapper` from `calibrate_ui` keyframes, or `auto_pitch.KeypointModelMapper`) → team colours/roles (`teams.py`) → stitching/cleanup → ball selection → saved `Clip`. Stage results are cached in `out_dir/.cache` keyed by a hash that includes the source file stat, settings and the stage's own source code, so editing e.g. `detect.py` invalidates its cache. Outputs are published atomically via staging (`_publish_artifacts` / `_recover_artifacts`). Mappers return exactly one `FrameMapping` per frame and must never return a guessed homography as usable. `docs/extending.md` has detector/mapper/stat/layer extension examples that are executed by `tests/extract/test_extending.py`.

## Constraints

- **The base package and viewer commands must not import extraction deps.** `cli.py` imports `extract` modules lazily inside `_extract_command`; keep it that way.
- **Licence rule:** no imported Python dependency under GPL/AGPL, including optional extras (LGPL is fine). Never add `ultralytics` to dependencies or `uv.lock`; it is only imported through `extract.import_ultralytics()` when a user explicitly requests it. FFmpeg runs as a separate program.
- `tests/test_documentation.py` asserts specific phrases in `README.md`, `ROADMAP.md`, `docs/*.md` and `pyproject.toml` dependency pins — check it when editing docs or dependencies.
- Don't commit footage, frames, model weights or third-party data; use generated synthetic fixtures (`tests/extract/synthetic_broadcast.py`) and keep experiments in ignored `build/`.
- CONTRIBUTING asks for a failing behaviour test first, and for tests covering empty tables, missing balls, unusable spans and segment boundaries.
