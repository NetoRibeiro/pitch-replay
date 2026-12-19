import subprocess

import pytest

from pitch_replay import stream
from pitch_replay.cli import main
from pitch_replay.export import _ffmpeg_executable, stream_codec_args
from pitch_replay.renderer import RenderOptions
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.tracking import save_clip


def test_youtube_url_from_environment(monkeypatch):
    monkeypatch.setenv("YOUTUBE_STREAM_KEY", " abcd-1234-efgh ")
    assert stream.resolve_url(None) == "rtmp://a.rtmp.youtube.com/live2/abcd-1234-efgh"
    monkeypatch.setenv("OTHER_KEY", "zzzz")
    assert stream.resolve_url(None, "OTHER_KEY").endswith("/live2/zzzz")
    assert stream.resolve_url("rtmp://host/app/key") == "rtmp://host/app/key"


def test_missing_or_invalid_key_is_rejected(monkeypatch):
    monkeypatch.delenv("YOUTUBE_STREAM_KEY", raising=False)
    with pytest.raises(ValueError, match="YOUTUBE_STREAM_KEY"):
        stream.resolve_url(None)
    for key in ("", "a/b", "a b"):
        with pytest.raises(ValueError):
            stream.youtube_url(key)


def test_stream_key_never_appears_in_messages():
    url = "rtmp://a.rtmp.youtube.com/live2/abcd-1234-efgh"
    text = f"Error opening {url}: refused (abcd-1234-efgh)"
    hidden = stream.redact(text, url)
    assert "abcd-1234-efgh" not in hidden
    assert "rtmp://a.rtmp.youtube.com/live2/****" in hidden
    assert stream.describe(url) == "rtmp://a.rtmp.youtube.com/live2/****"
    assert stream.redact("build/out.flv", "build/out.flv") == "build/out.flv"


@pytest.mark.parametrize(
    ("url", "secrets", "shown"),
    [
        (
            "rtmps://user:hunter22@live.example.com/app/key-9876",
            ["hunter22", "key-9876"],
            "rtmps://****@live.example.com/app/****",
        ),
        (
            "srt://ingest.example.com:9000?streamid=sid-5555&passphrase=pass-4444",
            ["sid-5555", "pass-4444"],
            "srt://ingest.example.com:9000?streamid=****&passphrase=****",
        ),
        (
            "rtmp://tok-2222@live.example.com/app/key-1111",
            ["tok-2222", "key-1111"],
            "rtmp://****@live.example.com/app/****",
        ),
        (
            "rtmp://live.example.com/app/key#part-7777",
            ["part-7777", "key#part-7777"],
            "rtmp://live.example.com/app/****#****",
        ),
        (
            "rtmp://live.example.com/app/key-6666?flag-8888",
            ["flag-8888", "key-6666"],
            "rtmp://live.example.com/app/****?****",
        ),
        (
            "http://upload.example.com/live/tok-3333",
            ["tok-3333"],
            "http://upload.example.com/live/****",
        ),
    ],
)
def test_redact_masks_credentials_queries_and_keys_for_any_scheme(url, secrets, shown):
    text = f"Failed {url}; " + " ".join(secrets)
    hidden = stream.redact(text, url)
    for secret in secrets:
        assert secret not in hidden
    assert stream.describe(url) == shown


def test_publish_command_copies_at_real_time_and_can_loop(tmp_path):
    once = stream.publish_command("ffmpeg", tmp_path / "v.mp4", "rtmp://h/a/k", False)
    assert "-re" in once and "-stream_loop" not in once
    assert once[once.index("-c") + 1] == "copy"
    assert once[once.index("-f") + 1] == "flv" and once[-1] == "rtmp://h/a/k"
    looped = stream.publish_command("ffmpeg", tmp_path / "v.mp4", "x.flv", True)
    assert looped[looped.index("-stream_loop") + 1] == "-1"
    assert looped.index("-stream_loop") < looped.index("-i")


def test_stream_encoding_has_two_second_keyframes_and_constant_rate():
    args = stream_codec_args(25, 4500)
    assert args[args.index("-g") + 1] == "50"
    assert args[args.index("-keyint_min") + 1] == "50"
    assert args[args.index("-b:v") + 1] == args[args.index("-maxrate") + 1] == "4500k"
    with pytest.raises(ValueError):
        stream_codec_args(25, 0)


def probe(path):
    result = subprocess.run(
        [_ffmpeg_executable(), "-hide_banner", "-i", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stderr


def test_stream_to_file_has_video_and_silent_audio(tmp_path):
    out = tmp_path / "live" / "out.flv"
    opts = RenderOptions(width=320, height=180, team_lines=True, ball_path=True)
    went_live = []
    finished = stream.stream_clip(
        synthetic_clip(0.4), str(out), opts, on_live=lambda: went_live.append(True)
    )
    assert finished and went_live == [True]
    info = probe(out)
    assert "Video: h264" in info and "Audio: aac" in info
    assert "320x180" in info


def test_prepared_video_is_kept_and_reused(tmp_path, monkeypatch):
    prepared = tmp_path / "prepared.mp4"
    opts = RenderOptions(width=320, height=180)
    clip = synthetic_clip(0.2)
    stream.stream_clip(clip, str(tmp_path / "a.flv"), opts, prepared=prepared)
    assert prepared.is_file()

    def fail(*args, **kwargs):
        raise AssertionError("prepared video should be reused")

    monkeypatch.setattr(stream, "render_video", fail)
    stream.stream_clip(clip, str(tmp_path / "b.flv"), opts, prepared=prepared)
    assert (tmp_path / "b.flv").stat().st_size > 0


def test_publish_rejects_missing_prepared_video(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        stream.publish(tmp_path / "missing.mp4", str(tmp_path / "x.flv"))


def test_cli_stream_and_missing_key(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "clip"
    save_clip(synthetic_clip(0.2), folder)
    out = tmp_path / "out.flv"
    code = main(
        [
            "stream",
            str(folder),
            "--url",
            str(out),
            "--size",
            "320x180",
            "--team-lines",
            "--ball-path",
        ]
    )
    assert code == 0 and out.stat().st_size > 0
    assert "Live: streaming to" in capsys.readouterr().err
    monkeypatch.delenv("YOUTUBE_STREAM_KEY", raising=False)
    assert main(["stream", str(folder)]) == 2
    assert "YOUTUBE_STREAM_KEY" in capsys.readouterr().err


def test_cli_stats_reports_plays(tmp_path, capsys):
    import json

    folder = tmp_path / "clip"
    save_clip(synthetic_clip(), folder)
    assert main(["stats", str(folder)]) == 0
    plays = json.loads(capsys.readouterr().out)["plays"]
    assert plays["home"]["lost"] == 1 and plays["away"]["won"] == 1
