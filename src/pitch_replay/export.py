"""Raw RGB pipe to an FFmpeg executable from imageio-ffmpeg; publish output atomically."""

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import replace

import numpy as np
import pandas as pd
import os
from pathlib import Path
import subprocess
import tempfile

import imageio_ffmpeg

from .renderer import Renderer, RenderOptions
from .tracking import Clip, frame_range


def _ffmpeg_executable() -> str:
    # imageio-ffmpeg honours IMAGEIO_FFMPEG_EXE without modifying the environment.
    return imageio_ffmpeg.get_ffmpeg_exe()


FILE_CODEC_ARGS = ["-c:v", "libx264", "-crf", "16", "-preset", "medium"]


def stream_codec_args(fps: float, bitrate_kbps: int = 6000) -> list[str]:
    """Constant-rate H.264 with a keyframe every two seconds, as live ingest expects."""
    if bitrate_kbps <= 0:
        raise ValueError("bitrate must be positive")
    gop = str(max(1, round(2 * fps)))
    return [
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-b:v",
        f"{bitrate_kbps}k",
        "-maxrate",
        f"{bitrate_kbps}k",
        "-bufsize",
        f"{2 * bitrate_kbps}k",
        "-g",
        gop,
        "-keyint_min",
        gop,
        "-sc_threshold",
        "0",
    ]


def render_video(
    clip: Clip,
    out_path: Path,
    opts: RenderOptions | None = None,
    start_s: float = 0.0,
    end_s: float | None = None,
    progress: Callable[[int, int], None] | None = None,
    side_by_side: bool = False,
    video: Path | None = None,
    codec_args: list[str] | None = None,
    silent_audio: bool = False,
) -> Path:
    """Encode the replay to MP4. Stream preparation passes its own codec
    arguments and a silent AAC track, which live platforms require."""
    opts = (
        opts
        if opts is not None
        else (
            RenderOptions(width=3840, height=1080) if side_by_side else RenderOptions()
        )
    )
    if opts.width <= 0 or opts.height <= 0 or opts.width % 2 or opts.height % 2:
        raise ValueError("video dimensions must be positive and even")
    first, stop = frame_range(clip.meta.n_frames, clip.meta.fps, start_s, end_s)
    total = stop - first
    if total <= 0:
        raise ValueError("nothing to render")
    executable = _ffmpeg_executable()
    renderer = Renderer(clip)
    source_path = video if video is not None else clip.meta.source_video
    if side_by_side and (source_path is None or not Path(source_path).is_file()):
        raise ValueError(
            "side-by-side render requires an existing source video; use --video PATH"
        )
    boxes = pd.DataFrame(columns=["frame", "track_id", "x1", "y1", "x2", "y2"])
    if (
        side_by_side
        and clip._folder is not None
        and (clip._folder / "boxes.parquet").exists()
    ):
        boxes = pd.read_parquet(clip._folder / "boxes.parquet")
    by_frame = {int(f): g for f, g in boxes.groupby("frame")}
    roles = clip.frames.drop_duplicates("track_id").set_index("track_id").role.to_dict()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{out_path.stem}.", suffix=".partial.mp4", dir=out_path.parent
    )
    os.close(fd)
    temp_path = Path(temporary)
    command = [
        executable,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{opts.width}x{opts.height}",
        "-framerate",
        str(clip.meta.fps),
        "-i",
        "pipe:0",
        *(
            [
                "-f",
                "lavfi",
                "-i",
                "anullsrc=channel_layout=stereo:sample_rate=44100",
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-shortest",
            ]
            if silent_audio
            else ["-an"]
        ),
        *(FILE_CODEC_ARGS if codec_args is None else codec_args),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-f",
        "mp4",
        str(temp_path),
    ]
    process = None
    resources = ExitStack()
    try:
        reader = None
        if side_by_side:
            from .extract import require_extract

            require_extract()
            from .extract.video import VideoReader
            from .extract.annotate import annotate_frame
            import cv2

            reader = resources.enter_context(
                VideoReader(Path(source_path), clip.meta.video_start_s)
            )
            if (
                not np.isclose(reader.info.fps, clip.meta.fps, rtol=0.001)
                or reader.info.n_frames < stop
            ):
                raise ValueError(
                    "source video frame rate or duration does not match tracking clip"
                )
            left_width = opts.width // 2
            replay_opts = replace(opts, width=opts.width - left_width, compact_hud=True)

        def image_for_frame(frame):
            if reader is None:
                return renderer.frame_image(frame, opts)
            source = reader.read(frame)
            scale = min(left_width / source.shape[1], opts.height / source.shape[0])
            w, h = (
                max(1, round(source.shape[1] * scale)),
                max(1, round(source.shape[0] * scale)),
            )
            scaled_boxes = by_frame.get(frame, boxes.iloc[:0]).copy()
            scaled_boxes[["x1", "x2"]] *= w / source.shape[1]
            scaled_boxes[["y1", "y2"]] *= h / source.shape[0]
            resized = cv2.resize(source, (w, h), interpolation=cv2.INTER_AREA)
            if opts.label_mode == "speed":
                speeds = {
                    int(t): renderer._smooth.get((frame, int(t)), float("nan"))
                    for t in scaled_boxes.track_id
                }
                annotated = annotate_frame(
                    resized,
                    scaled_boxes,
                    roles,
                    renderer.colours,
                    opts.labels,
                    speeds=speeds,
                )
            else:
                annotated = annotate_frame(
                    resized,
                    scaled_boxes,
                    roles,
                    renderer.colours,
                    opts.label_mode == "id",
                )
            canvas = np.zeros((opts.height, opts.width, 3), np.uint8)
            x, y = (left_width - w) // 2, (opts.height - h) // 2
            canvas[y : y + h, x : x + w] = annotated
            canvas[:, left_width:] = renderer.frame_image(frame, replay_opts)
            return canvas

        # A file avoids pipe-buffer deadlocks even if the encoder is very noisy.
        with tempfile.TemporaryFile() as errors:
            process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors
            )
            try:
                for i, frame in enumerate(range(first, stop), 1):
                    process.stdin.write(image_for_frame(frame).tobytes())
                    if progress is not None:
                        progress(i, total)
                process.stdin.close()
            except BrokenPipeError:
                try:
                    process.stdin.close()
                except BrokenPipeError:
                    pass
            code = process.wait()
            if code:
                errors.seek(0, os.SEEK_END)
                errors.seek(max(0, errors.tell() - 4096))
                tail = errors.read().decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"ffmpeg failed ({code}): {tail}")
        temp_path.replace(out_path)
        return out_path
    finally:
        resources.close()
        if process is not None:
            if process.poll() is None:
                process.kill()
                process.wait()
            if process.stdin and not process.stdin.closed:
                process.stdin.close()
        temp_path.unlink(missing_ok=True)
