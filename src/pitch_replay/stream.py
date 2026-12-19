"""Live streaming of a rendered replay to YouTube (or any RTMP server or file).

Rendering a 1080p frame can take longer than one frame interval, so streaming
happens in two steps: the replay is first rendered to an MP4 with live-ingest
settings (constant bitrate, two-second keyframes, silent AAC audio), then FFmpeg
publishes that file at its real frame rate without re-encoding.
"""

import os
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

from .export import _ffmpeg_executable, render_video, stream_codec_args
from .renderer import RenderOptions
from .tracking import Clip

YOUTUBE_RTMP = "rtmp://a.rtmp.youtube.com/live2"
DEFAULT_KEY_ENV = "YOUTUBE_STREAM_KEY"


def youtube_url(key: str) -> str:
    key = key.strip()
    if not key or "/" in key or any(c.isspace() for c in key):
        raise ValueError("invalid YouTube stream key")
    return f"{YOUTUBE_RTMP}/{key}"


def resolve_url(url: str | None, key_env: str = DEFAULT_KEY_ENV) -> str:
    """An explicit URL or file wins; otherwise the stream key from the environment."""
    if url:
        return url
    key = os.environ.get(key_env, "")
    if not key.strip():
        raise ValueError(
            f"no destination: set {key_env} to your YouTube stream key or pass --url"
        )
    return youtube_url(key)


def _is_network(url: str) -> bool:
    return url.split("://", 1)[0].lower() in ("rtmp", "rtmps", "srt", "rtsp")


def redact(text: str, url: str) -> str:
    """Hide the stream key (the URL's last path segment) in messages."""
    if not _is_network(url):
        return text
    secret = url.rstrip("/").rsplit("/", 1)[-1]
    shown = url[: len(url) - len(secret)] + "****"
    text = text.replace(url, shown)
    return text.replace(secret, "****") if len(secret) >= 4 else text


def describe(url: str) -> str:
    return redact(url, url)


def publish_command(executable: str, video: Path, url: str, loop: bool) -> list[str]:
    command = [executable, "-hide_banner", "-loglevel", "error", "-re"]
    if loop:
        command += ["-stream_loop", "-1"]
    command += ["-i", str(video), "-c", "copy"]
    command += ["-f", "flv", "-flvflags", "no_duration_filesize", url]
    return command


def publish(video: Path, url: str, loop: bool = False) -> bool:
    """Send a prepared MP4 at real-time pace. Returns False if interrupted."""
    video = Path(video)
    if not video.is_file():
        raise ValueError(f"prepared video not found: {video}")
    if not _is_network(url):
        Path(url).parent.mkdir(parents=True, exist_ok=True)
    command = publish_command(_ffmpeg_executable(), video, url, loop)
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=errors,
        )
        try:
            code = process.wait()
        except KeyboardInterrupt:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            return False
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
        if code:
            errors.seek(0, os.SEEK_END)
            errors.seek(max(0, errors.tell() - 4096))
            tail = errors.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg stream failed ({code}): {redact(tail, url)}")
    return True


def prepare(
    clip: Clip,
    out_path: Path,
    opts: RenderOptions | None = None,
    start_s: float = 0.0,
    end_s: float | None = None,
    progress: Callable[[int, int], None] | None = None,
    side_by_side: bool = False,
    video: Path | None = None,
    bitrate_kbps: int = 6000,
) -> Path:
    """Render the replay once with live-ingest encoding."""
    return render_video(
        clip,
        out_path,
        opts,
        start_s,
        end_s,
        progress,
        side_by_side=side_by_side,
        video=video,
        codec_args=stream_codec_args(clip.meta.fps, bitrate_kbps),
        silent_audio=True,
    )


def stream_clip(
    clip: Clip,
    url: str,
    opts: RenderOptions | None = None,
    start_s: float = 0.0,
    end_s: float | None = None,
    loop: bool = False,
    prepared: Path | None = None,
    progress: Callable[[int, int], None] | None = None,
    side_by_side: bool = False,
    video: Path | None = None,
    bitrate_kbps: int = 6000,
    on_live: Callable[[], None] | None = None,
) -> bool:
    """Prepare (or reuse ``prepared`` if it exists) and publish to ``url``.

    A ``prepared`` path that does not exist yet is rendered and kept, so later
    streams of the same replay start immediately. Returns False if interrupted.
    """
    with tempfile.TemporaryDirectory(prefix="pitch-replay-stream-") as temp:
        target = Path(prepared) if prepared is not None else Path(temp) / "live.mp4"
        if not target.is_file():
            prepare(
                clip,
                target,
                opts,
                start_s,
                end_s,
                progress,
                side_by_side,
                video,
                bitrate_kbps,
            )
        if on_live is not None:
            on_live()
        return publish(target, url, loop)
