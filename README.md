# pitch-replay

An interactive football replay from tracking data: moving dots on an
anti-aliased pitch, possession and pass counts, trails, heatmaps, team shape,
and speed and distance per track. The same renderer feeds the window and
1080p MP4 export. No GPU, trained model or footage is needed to see a replay.
For any questions email me at: henrysujar@gmail.com

![Replay of the offline demo with space control, defensive lines and speed labels](docs/images/demo.png)

## Five-minute quick start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```sh
git clone https://github.com/Sujar-Henry/pitch-replay.git
cd pitch-replay
uv venv --python 3.12
uv pip install -e ".[dev]"
uv run --no-editable pitch-replay demo
```

The demo fetches ten seconds of open Metrica tracking data; if unavailable,
it uses a deterministic synthetic clip. Use `demo --offline` to skip the
network entirely. The clip is saved to `build/demo`. Python 3.11+ is supported;
3.12 is the tested development environment. Downloads and converted clips are
cached in `~/.cache/pitch-replay` by default. Set `PITCH_REPLAY_CACHE` to an
absolute directory to override it. The cache works from any working directory;
no third-party data or footage is bundled. The offline demo scripts transfers
between three players on each team so possession and pass counts change.

SkillCorner's open feed includes extrapolated positions. kloppy 3.19 drops
its detection flags, so `import_open_data` restores those flags from the
file kloppy already cached before converting the clip, without a second
download. When kloppy supplies the flags, restoration is skipped. Direct `clip_from_kloppy` calls
with SkillCorner datasets must preserve player `other_data["is_detected"]`
and frame `other_data["ball_is_detected"]`; datasets without that visibility
provenance are rejected rather than treated as measured.

## Commands

```sh
uv run --no-editable pitch-replay demo --offline --no-view -o build/demo
uv run --no-editable pitch-replay import metrica --match-id 1 --start 0 --end 60 -o build/open
uv run --no-editable pitch-replay import skillcorner --match-id 1925299 --start 0 --end 60 -o build/open
uv run --no-editable pitch-replay view build/demo --control --lines --labels speed
uv run --no-editable pitch-replay stats build/demo
uv run --no-editable pitch-replay render build/demo -o build/demo.mp4 --trails --shape --control --lines --labels speed
uv run --no-editable pitch-replay render build/demo -o build/pitch.mp4 --size 1280x720 --start 1 --end 5 --heatmap home --no-hud --no-labels
uv run --no-editable pitch-replay view build/demo --team-lines --ball-path
uv run --no-editable pitch-replay stream build/demo --team-lines --ball-path --lines --url build/test-live.flv
```

Video export uses the stock `imageio-ffmpeg` wheel and its bundled executable;
no encoder build is needed. `imageio_ffmpeg.get_ffmpeg_exe()` resolves it and
honours `IMAGEIO_FFMPEG_EXE` if you supply a different FFmpeg with `libx264`.
The exporter does not change the environment or gate executables by licence.
Encoding uses H.264 (`libx264`), CRF 16, preset medium, `yuv420p`, and the clip's
frame rate. Dimensions must be positive and even. Import and export windows
are start-inclusive and end-exclusive, with nonnegative finite seconds and
an end no earlier than the start; bounds beyond the clip clamp to its end.
Failed exports leave no partial video and preserve any existing destination.

The licence rule is **no imported Python dependency under GPL/AGPL**. The
BSD-licensed imageio-ffmpeg Python wrapper runs the wheel's GPL FFmpeg build
as a separate program. Redistributors must follow that executable's licence
or supply their own appropriately licensed build. See the
[dependency notes](docs/dependencies.md) and [FFmpeg licensing](https://ffmpeg.org/legal.html).

## Window controls

| Key | Action |
| --- | --- |
| Space | Pause / resume |
| Left / Right | Seek −5 / +5 seconds |
| Up / Down | Faster / slower: 0.25×, 0.5×, 1×, 2×, 4×, 8× |
| 1 / 2 / 3 / 4 | Set 0.5× / 1× / 2× / 4× |
| R | Restart |
| L | Cycle labels: track ID / smoothed speed / off |
| C | Toggle nearest-player space control |
| D | Toggle defensive lines |
| F | Toggle team lines (defence, midfield, attack) |
| B | Toggle the ball path of the current play |
| T | Toggle trails |
| H | Cycle heatmap off / home / away |
| S | Toggle team shape |
| I | Toggle HUD |
| Left click | Select a track; empty pitch clears selection |
| Esc | Quit |

Resize the window to change the render size. Playback clamps at the ends
and pauses at the last frame. Hollow faded rings show unobserved positions.

## How it fits together

Importers and the synthetic demo produce a `Clip`: metadata plus a typed
frames table. See [the tracking contract](docs/tracking-format.md) for the
versioned JSON/Parquet schema, centre-origin metre coordinates, visibility
semantics and shot segments. Stats consume the clip. `Renderer` draws one RGB
image; pygame displays it, and the exporter pipes it to FFmpeg. Replace an
importer or add a renderer panel without bringing video models into the viewer.

The HUD's possession share and pass counts are running totals through and
including the displayed frame, precomputed so seeking works in either
direction. Possession percentages count only frames with a known owner;
no ownership data yet is shown as a dash. Same-team ownership changes count
as passes, ignoring no-owner frames between them. `stats` / `stats.summary()`
keep reporting whole-clip totals. Heatmaps also cover the whole clip;
selected-track speed and distance reflect the displayed frame. Team hulls
and trails use observed samples in usable frames, with trails broken at gaps.
A zero-frame clip draws a normal empty pitch.

## Position statistics

`view` and `render` accept `--control`, `--lines` and `--labels id|speed|off`;
`--no-labels` is an alias for `--labels off`. The full HUD shows `SPACE (visible now)`
and `SHAPE (now)` for the current frame. The compact side-by-side HUD adds
space shares when control is on. `stats` prints whole-clip team means,
separate shape (`frames_measured`), line (`line_frames`) and space (`space_frames`)
frame counts, smoothed top speed and sprint counts per track as JSON;
a single line on stderr says whether attacking directions come from metadata,
were inferred, or are unknown. Undefined JSON measurements are null.

Space control assigns each visible one-metre cell to its nearest observed
player. It is nearest-player, not a physical model: acceleration, facing,
velocity and reaction time are ignored. It needs at least three observed
players per team. Exact ties stay unassigned; shares use all visible cells,
so they can sum to less than 100%. Control tints fall back to warm home / cool away when translucent kit colours
are too similar; HUD swatches identify the pair. Extracted camera footprints limit shading;
missing camera coverage hides control. Open tracking without a view table
uses the full pitch only when `source_video` is null. Older extracted folders
with `source_video` but no `view.parquet` have unknown coverage: control and
lines stay hidden. Re-extract them to obtain camera footprints.

Team shape is of the players in shot (`n` is shown): width is the y extent,
length is the x extent, and area is the convex hull area. At least four players
must remain. When directions are known, the deepest player is excluded only
inside his own penalty area and at least three metres behind the next player.
Direction is explicit in `home_attacks`, or inferred from the median team mean-x
difference (at least three metres, with four observed players per team).
Each 10-second window with at least 25 valid frames must agree in sign and
have at least a three-metre median separation. A change of ends or ambiguous
window leaves direction unknown. Inferred lines carry `*`, and both HUDs say
"direction inferred". Interleaved teams may leave direction unknown.

Defensive-line height is the deepest remaining player's distance from his own
goal line. Lines are hidden when the back line may be out of shot: extracted
views must contain points five metres behind the candidate line at both
touchlines (0.5 m inside each touchline). On a typical broadcast camera
defensive lines are often hidden because this full-width rear margin is
out of shot. This conservative visibility margin is a heuristic, not proof
every defender is visible.
Unknown direction also hides lines. Set `extract --home-attacks left|right`
when known; right means home attacks toward +x. A single direction applies to
the whole clip; split clips at changes of ends.

Speed labels show whole numbers with a smaller `km/h` unit, pale cyan below
the sprint threshold and amber at or above it. The HUD identifies the label
mode as `labels: speed (km/h)`. Speeds come from centred displacement over a 0.6-second
window, requiring every intervening frame to be present, observed and usable.
Window edges, gaps and speeds above 12 m/s are blank. Sprints merge above-threshold samples separated only by unknown (NaN)
speeds; any measured speed below 7 m/s splits a run. At least one second of
measured above-threshold frames is required; unknown time does not count. Short bursts and sharp
turns can be reduced by smoothing. Selected-track sprint counts cover the
whole clip and are labelled accordingly. All new statistics use home/away
observations only; unknowns, referees, balls and carried positions contribute
nothing.

## Team lines, plays and live streaming

`--team-lines` (key F) splits each team's observed outfield players into
defence, midfield and attack lines by depth, after excluding the goalkeeper.
Each line is drawn across the width its players cover and labelled with its
player count; the HUD shows each line's distance from the team's own goal.
Lines need a known attack direction, at least seven observed outfield players
and a camera view covering the team's whole depth across both touchlines;
otherwise they are not drawn rather than guessed.

`--ball-path` (key B) follows plays: a play is one team's spell on the ball,
from winning it until the opponent wins it, a goal, a ball nobody owns for
more than four seconds, an unusable span or the clip end. Its observed ball
path is drawn in the team colour from where the play started, with a dot at
each pass reception. When a play ends in a goal or the ball is won, its full
path stays on screen for three seconds with a `GOAL` or `BALL WON` banner. A
spell shorter than 0.6 s counts as a contact, not a change of possession.
Tracking has no ball height, so a ball between the posts may have gone over
the bar: a goal needs the observed ball to cross the goal line between the
posts and the next restart to be a kick-off at the centre spot (the ball
reappearing there, or sitting still there, within three minutes). A goal kick
or corner restart, or a ball hidden as it crossed, is not counted. The goal
is credited to the team attacking that goal; the banner says so when another
team touched the ball last. `stats` adds per-team play, goal,
ball-lost, ball-won and pass totals under `plays`.

`stream` sends the same picture live to YouTube. Create a stream in YouTube
Studio, copy its stream key and keep it out of the command line:

```powershell
$env:YOUTUBE_STREAM_KEY = "your-stream-key"
uv run --no-editable pitch-replay stream build/demo --team-lines --ball-path --lines --prepared build/live.mp4
```

Rendering a frame can take longer than a frame interval, so `stream` first
renders the replay once (constant bitrate, keyframes every two seconds and a
silent AAC track, as YouTube ingest expects), then publishes it at real-time
pace without re-encoding. `--prepared PATH` keeps that video and reuses it on
later runs, so prepare ahead of time and go live instantly; delete the file
after changing options. `--loop` repeats until Ctrl+C, `--bitrate` sets video
kbit/s (default 6000) and `--url` sends to another RTMP server, or to a local
`.flv` file for a dry run. The stream key is never printed; messages show it
as `****`. All `render` layer and size options apply.

## Limits

Measurements cover tracks **while on screen**, not an entire match or a
named player's total. Carried positions draw faded and add no statistics.
Missing frames, unusable camera segments and implausible jumps add no speed
or distance. Empty frames and clips without a ball remain valid; possession
is unknown when no observed player is near an observed ball. The nearest
player heuristic and rough ownership-change pass counts are not reliable
event annotations. A team needs three noncollinear observed players for a hull.

The optional extractor now supports assisted pitch calibration, shot cuts,
RF-DETR detection, ByteTrack, team colours, ball paths and source annotation.
Use a continuous main-camera wide shot and check the mapping; no named identity,
offside or event recognition is implemented.

## Extract your own clip

```sh
uv pip install -e ".[dev,extract]"
uv run --no-editable --extra extract pitch-replay calibrate YOUR_CLIP.mp4 -o build/calibration.json
uv run --no-editable --extra extract pitch-replay extract YOUR_CLIP.mp4 -o build/tracking --calibration build/calibration.json
uv run --no-editable pitch-replay view build/tracking
uv run --no-editable --extra extract pitch-replay render build/tracking -o build/side.mp4 --side-by-side
```

Bring your own footage; its rights are your responsibility. The far touchline
is negative y, at the top of the rendered pitch; near is positive y. Calibration
anchors default to every four seconds. [The walkthrough](docs/extract.md)
explains controls, CPU/GPU selection, caches, optional model adapters and limits.
Side-by-side export defaults to 3840×1080 and uses numpy composition with the
same stock FFmpeg/libx264 pipe as pitch-only export. Each pane is 1920×1080;
source annotations are drawn after resizing and the pitch has a compact HUD.
Display colours preserve readable contrast; original kit colours stay in metadata.
Pre-placed calibration points require clicks, nudges or Enter confirmation.
Geometric validation rejects degenerate/reflected fits and high leave-one-out
error; four-point fits and one-sided propagation report unknown error.
Unusable segments distinguish camera-away shots from missing pitch mapping. [Extension examples](docs/extending.md)
cover detectors, pitch mappers, stats and renderer layers.

## Licence and troubleshooting

The project is MIT. Neither the default nor extract install imports a GPL/AGPL
Python dependency. LGPL pygame-ce is allowed; the GPL FFmpeg executable runs as
a separate program and has its own redistribution obligations. No model weights
or footage are bundled. [Dependency licences](docs/dependencies.md) include the
optional environment. User-installed AGPL adapters are a separate explicit opt-in.

On some macOS setups files in `.venv` are hidden, so Python ignores an editable
install's `.pth` file and reports `No module named pitch_replay`. Run
`uv run --no-editable --extra extract ...` (omit `--extra extract` for the viewer).
Pytest also sets `pythonpath = ["src"]`. `uv run` synchronizes selected extras;
use `--extra extract` or `--no-sync` after installing extraction dependencies.
For headless windows set `SDL_VIDEODRIVER=dummy`; interactive calibration still
needs a normal display.

## Development

Run the tests from the repository root:

```sh
SDL_VIDEODRIVER=dummy uv run --no-editable --extra extract pytest -q
uv run --no-editable --extra extract pytest -m models -q
uv run --no-editable pytest -m network -q
```

The live download test uses a fresh temporary cache and is deselected by default; the renderer budget test
runs by default (threefold allowance under `CI`). No display is needed for
tests. Development used kloppy 3.19.1, skia-python 144.1, pygame-ce 2.5.8 and
imageio-ffmpeg 0.8.1; resolved versions are in `uv.lock`.

Non-editable development runs watch `src/**/*.py` in uv's build cache key, so
source changes rebuild the local wheel. If an older cached install persists,
run `uv pip install --refresh-package pitch-replay --reinstall-package pitch-replay ".[dev,extract]"`.
