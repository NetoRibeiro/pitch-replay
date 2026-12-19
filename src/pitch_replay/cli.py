"""Command-line entry point for the viewer half of pitch-replay."""

import argparse
import json
from pathlib import Path
import re
import sys

from kloppy.exceptions import KloppyError

from .export import render_video
from .importers import import_open_data
from .renderer import RenderOptions
from .stats import summary
from .stream import DEFAULT_KEY_ENV, describe, resolve_url, stream_clip
from .synthetic import synthetic_clip
from .tactics import play_summary
from .tracking import load_clip, save_clip
from .viewer import run_viewer


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def _size(value):
    if not re.fullmatch(r"[1-9]\d*x[1-9]\d*", value):
        raise ValueError("size must be WIDTHxHEIGHT with positive even dimensions")
    width, height = map(int, value.split("x"))
    if width % 2 or height % 2:
        raise ValueError("size must have even dimensions")
    return width, height


def _parser():
    parser = _Parser(prog="pitch-replay", description="Replay football tracking data")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="download open data, or use the offline demo")
    demo.add_argument("--offline", action="store_true")
    demo.add_argument("--no-view", action="store_true")
    demo.add_argument("-o", type=Path, default=Path("build/demo"))
    importer = sub.add_parser("import", help="import open tracking data")
    importer.add_argument("provider", choices=("metrica", "skillcorner"))
    importer.add_argument("--match-id", required=True)
    importer.add_argument("--start", type=float, default=0.0)
    importer.add_argument("--end", type=float, default=60.0)
    importer.add_argument("-o", type=Path, required=True)
    for command in ("view", "stats", "render", "stream"):
        p = sub.add_parser(
            command,
            help="stream the replay live to YouTube" if command == "stream" else None,
        )
        p.add_argument("folder", type=Path)
        if command != "stats":
            p.add_argument("--control", action="store_true")
            p.add_argument("--lines", action="store_true")
            p.add_argument(
                "--team-lines",
                action="store_true",
                help="defence, midfield and attack lines per team",
            )
            p.add_argument(
                "--ball-path",
                action="store_true",
                help="ball path of the current play, with goal and ball-won highlights",
            )
            p.add_argument("--labels", choices=("id", "speed", "off"), default="id")
            p.add_argument(
                "--no-labels", dest="labels", action="store_const", const="off"
            )
        if command == "render":
            p.add_argument("-o", type=Path, required=True)
        if command == "stream":
            p.add_argument(
                "--url",
                help="RTMP URL or local .flv file; default: YouTube with the key "
                f"from ${DEFAULT_KEY_ENV}",
            )
            p.add_argument("--key-env", default=DEFAULT_KEY_ENV)
            p.add_argument("--loop", action="store_true")
            p.add_argument(
                "--prepared",
                type=Path,
                help="keep the rendered live video here and reuse it if it exists",
            )
            p.add_argument("--bitrate", type=int, default=6000, help="video kbit/s")
        if command in ("render", "stream"):
            p.add_argument("--size")
            p.add_argument("--side-by-side", action="store_true")
            p.add_argument("--video", type=Path)
            p.add_argument("--start", type=float, default=0.0)
            p.add_argument("--end", type=float)
            p.add_argument("--trails", action="store_true")
            p.add_argument("--shape", action="store_true")
            p.add_argument("--heatmap", choices=("home", "away"))
            p.add_argument("--no-hud", action="store_true")

    for command in ("calibrate", "extract"):
        p = sub.add_parser(command)
        p.add_argument("video", type=Path)
        p.add_argument("-o", type=Path, required=True)
        p.add_argument("--start", type=float, default=0.0)
        p.add_argument("--end", type=float)
        if command == "calibrate":
            p.add_argument("--every", type=float, default=4.0)
        else:
            group = p.add_mutually_exclusive_group(required=True)
            group.add_argument("--calibration", type=Path)
            group.add_argument("--pitch-weights", type=Path)
            p.add_argument(
                "--detector", choices=["rfdetr", "ultralytics"], default="rfdetr"
            )
            p.add_argument("--detector-weights", type=Path)
            p.add_argument("--model-size", default="nano")
            p.add_argument("--resolution", type=int, default=768)
            p.add_argument(
                "--device", choices=["auto", "mps", "cuda", "cpu"], default="auto"
            )
            p.add_argument("--no-cache", action="store_true")
            p.add_argument("--home-attacks", choices=["left", "right"])
    return parser


def _extract_command(args):
    if not args.video.is_file():
        raise ValueError(f"Unreadable video: {args.video}")
    from .extract import require_extract

    require_extract()
    from .extract.video import VideoReader

    # Read the video first so an invalid source has one clear diagnostic.
    with VideoReader(args.video, args.start, args.end) as reader:
        if args.command == "calibrate":
            from .extract.calibrate_ui import _run_calibrate

            _run_calibrate(reader, args.o, args.every)
            return
    fps = reader.info.fps
    from .extract.calibration import load_calibration, KeyframeFlowMapper
    from .extract.auto_pitch import KeypointModelMapper
    from .extract.detect import RFDetrDetector, UltralyticsDetector
    from .extract.pipeline import run_extract, ExtractConfig

    mapper = (
        KeyframeFlowMapper(load_calibration(args.calibration))
        if args.calibration
        else KeypointModelMapper(args.pitch_weights, args.device)
    )
    if isinstance(mapper, KeyframeFlowMapper) and not __import__("math").isclose(
        mapper.calibration.fps, fps, rel_tol=0.001
    ):
        raise ValueError(
            f"calibration fps {mapper.calibration.fps:g} does not match video fps {fps:g}"
        )
    if args.detector == "ultralytics":
        if args.detector_weights is None:
            raise ValueError("--detector-weights required for ultralytics")
        detector = UltralyticsDetector(args.detector_weights, args.device)
    else:
        detector = RFDetrDetector(
            args.model_size, args.resolution, args.device, weights=args.detector_weights
        )
    cfg = ExtractConfig(
        args.start,
        args.end,
        args.device,
        detector,
        mapper,
        home_attacks=args.home_attacks,
    )

    def progress(stage, i, n):
        print(f"{stage}: {i}/{n}", flush=True)

    if args.no_cache:
        import tempfile

        with tempfile.TemporaryDirectory(prefix="pitch-replay-") as temp:
            cfg.cache_dir = Path(temp)
            run_extract(args.video, args.o, cfg, progress)
    else:
        run_extract(args.video, args.o, cfg, progress)


def main(argv: list[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
        if args.command == "demo":
            if args.offline:
                clip = synthetic_clip()
            else:
                try:
                    clip = import_open_data("metrica", 1, end_s=10.0)
                except Exception as exc:
                    print(
                        f"Open data unavailable ({' '.join(str(exc).split())}); using synthetic demo",
                        file=sys.stderr,
                    )
                    clip = synthetic_clip()
            save_clip(clip, args.o)
            if not args.no_view:
                run_viewer(clip)
        elif args.command == "import":
            save_clip(
                import_open_data(args.provider, args.match_id, args.start, args.end),
                args.o,
            )
        elif args.command in ("calibrate", "extract"):
            _extract_command(args)
        else:
            dimensions = (
                _size(args.size or ("3840x1080" if args.side_by_side else "1920x1080"))
                if args.command in ("render", "stream")
                else None
            )
            clip = load_clip(args.folder)
            if args.command == "view":
                run_viewer(
                    clip,
                    RenderOptions(
                        control=args.control,
                        lines=args.lines,
                        labels=args.labels,
                        team_lines=args.team_lines,
                        ball_path=args.ball_path,
                    ),
                )
            elif args.command == "stats":
                result = summary(clip)
                result["plays"] = play_summary(clip)
                print(json.dumps(result, indent=2, allow_nan=False))
                source = result["attack_directions"]["source"]
                print(
                    "Attack directions: "
                    + (
                        "metadata"
                        if source == "metadata"
                        else "inferred"
                        if source
                        else "unknown"
                    ),
                    file=sys.stderr,
                )
            else:
                opts = RenderOptions(
                    width=dimensions[0],
                    height=dimensions[1],
                    trails=args.trails,
                    shape=args.shape,
                    heatmap=args.heatmap,
                    hud=not args.no_hud,
                    labels=args.labels,
                    control=args.control,
                    lines=args.lines,
                    team_lines=args.team_lines,
                    ball_path=args.ball_path,
                )
                if args.command == "stream":
                    url = resolve_url(args.url, args.key_env)
                    if args.prepared is not None and args.prepared.is_file():
                        print(
                            f"Using prepared video {args.prepared} (delete it to re-render)",
                            file=sys.stderr,
                        )
                    else:
                        print("Preparing the live video...", file=sys.stderr)

                    def progress(i, n):
                        if i == n or i % max(1, round(clip.meta.fps * 10)) == 0:
                            print(
                                f"rendered {i}/{n} frames", file=sys.stderr, flush=True
                            )

                    def on_live():
                        print(
                            f"Live: streaming to {describe(url)}"
                            + (" (looping; Ctrl+C to stop)" if args.loop else ""),
                            file=sys.stderr,
                            flush=True,
                        )

                    finished = stream_clip(
                        clip,
                        url,
                        opts,
                        args.start,
                        args.end,
                        loop=args.loop,
                        prepared=args.prepared,
                        progress=progress,
                        side_by_side=args.side_by_side,
                        video=args.video,
                        bitrate_kbps=args.bitrate,
                        on_live=on_live,
                    )
                    print(
                        "Stream finished" if finished else "Stream stopped",
                        file=sys.stderr,
                    )
                    return 0
                render_video(
                    clip,
                    args.o,
                    opts,
                    args.start,
                    args.end,
                    side_by_side=args.side_by_side,
                    video=args.video,
                )
        return 0
    except (ValueError, OSError, RuntimeError, KloppyError) as exc:
        print(f"pitch-replay: {' '.join(str(exc).split())}", file=sys.stderr)
        return 2
    except SystemExit as exc:
        return int(exc.code or 0)


if __name__ == "__main__":
    sys.exit(main())
