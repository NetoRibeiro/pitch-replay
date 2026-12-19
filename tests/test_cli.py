import json
from unittest.mock import Mock

import imageio_ffmpeg

from pitch_replay.cli import main
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.tracking import load_clip, save_clip


def test_stats_prints_json(tmp_path, capsys):
    save_clip(synthetic_clip(0.2), tmp_path)
    assert main(["stats", str(tmp_path)]) == 0
    data = json.loads(capsys.readouterr().out)
    assert set(data) == {
        "possession_share",
        "pass_count",
        "tracks",
        "teams",
        "attack_directions",
        "plays",
    }


def test_render_writes_file(tmp_path):
    save_clip(synthetic_clip(0.2), tmp_path / "clip")
    out = tmp_path / "out.mp4"
    assert (
        main(
            [
                "render",
                str(tmp_path / "clip"),
                "-o",
                str(out),
                "--size",
                "320x180",
                "--trails",
                "--shape",
                "--heatmap",
                "away",
                "--no-hud",
                "--no-labels",
            ]
        )
        == 0
    )
    assert imageio_ffmpeg.count_frames_and_secs(str(out))[0] == 5


def test_missing_folder_returns_2(tmp_path, capsys):
    assert main(["stats", str(tmp_path / "missing")]) == 2
    error = capsys.readouterr().err
    assert len(error.splitlines()) == 1 and "Traceback" not in error


def test_bad_size_returns_2(tmp_path, capsys):
    assert (
        main(
            ["render", str(tmp_path), "-o", str(tmp_path / "o.mp4"), "--size", "banana"]
        )
        == 2
    )
    error = capsys.readouterr().err
    assert "size" in error and "Traceback" not in error


def test_demo_offline_saves_clip(tmp_path, monkeypatch):
    viewer = Mock()
    monkeypatch.setattr("pitch_replay.cli.run_viewer", viewer)
    assert main(["demo", "--offline", "-o", str(tmp_path)]) == 0
    assert load_clip(tmp_path).meta.n_frames == 250
    viewer.assert_called_once()


def test_demo_no_view(tmp_path, monkeypatch):
    viewer = Mock()
    monkeypatch.setattr("pitch_replay.cli.run_viewer", viewer)
    assert main(["demo", "--offline", "--no-view", "-o", str(tmp_path)]) == 0
    viewer.assert_not_called()


def test_demo_falls_back_when_network_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "pitch_replay.cli.import_open_data", Mock(side_effect=OSError("offline"))
    )
    assert main(["demo", "--no-view", "-o", str(tmp_path)]) == 0
    assert load_clip(tmp_path).meta.source.startswith("Synthetic")


def test_import_and_view_dispatch(tmp_path, monkeypatch):
    importer = Mock(return_value=synthetic_clip(0.2))
    viewer = Mock()
    monkeypatch.setattr("pitch_replay.cli.import_open_data", importer)
    monkeypatch.setattr("pitch_replay.cli.run_viewer", viewer)
    assert (
        main(
            [
                "import",
                "metrica",
                "--match-id",
                "1",
                "--start",
                "3",
                "--end",
                "4",
                "-o",
                str(tmp_path),
            ]
        )
        == 0
    )
    importer.assert_called_once_with("metrica", "1", 3.0, 4.0)
    assert main(["view", str(tmp_path)]) == 0
    viewer.assert_called_once()


def test_invalid_clip_returns_2(tmp_path, capsys):
    (tmp_path / "match.json").write_text("bad json")
    assert main(["view", str(tmp_path)]) == 2
    error = capsys.readouterr().err
    assert len(error.splitlines()) == 1 and "Traceback" not in error


def test_non_object_metadata_returns_2(tmp_path, capsys):
    for root in [[], None, 5, "metadata"]:
        (tmp_path / "match.json").write_text(json.dumps(root))
        assert main(["stats", str(tmp_path)]) == 2
        error = capsys.readouterr().err
        assert len(error.splitlines()) == 1 and "Traceback" not in error


def test_nonfinite_import_window_returns_2(tmp_path, capsys):
    assert (
        main(
            [
                "import",
                "metrica",
                "--match-id",
                "1",
                "--end",
                "inf",
                "-o",
                str(tmp_path),
            ]
        )
        == 2
    )
    error = capsys.readouterr().err
    assert len(error.splitlines()) == 1 and "time window" in error


def test_kloppy_error_returns_one_line_and_2(tmp_path, monkeypatch, capsys):
    from kloppy.exceptions import KloppyError

    monkeypatch.setattr(
        "pitch_replay.cli.import_open_data",
        Mock(side_effect=KloppyError("invalid match\nid")),
    )
    assert (
        main(["import", "skillcorner", "--match-id", "bad", "-o", str(tmp_path)]) == 2
    )
    error = capsys.readouterr().err
    assert error == "pitch-replay: invalid match id\n"


def test_extract_requires_calibration_or_weights(capsys, tmp_path):
    assert (
        main(["extract", str(tmp_path / "missing.mp4"), "-o", str(tmp_path / "out")])
        == 2
    )
    assert "calibration" in capsys.readouterr().err


def test_extract_missing_video_returns_2(capsys, tmp_path):
    assert (
        main(
            [
                "extract",
                str(tmp_path / "missing.mp4"),
                "-o",
                str(tmp_path / "out"),
                "--calibration",
                str(tmp_path / "cal.json"),
            ]
        )
        == 2
    )
    assert "video" in capsys.readouterr().err.lower()


def test_extract_missing_extra_one_line(tmp_path, monkeypatch, capsys):
    from pitch_replay.extract import ExtractNotInstalled

    video = tmp_path / "exists.mp4"
    video.touch()

    def missing():
        raise ExtractNotInstalled(
            'Install extraction support: pip install "pitch-replay[extract]"'
        )

    monkeypatch.setattr("pitch_replay.extract.require_extract", missing)
    assert (
        main(
            [
                "extract",
                str(video),
                "-o",
                str(tmp_path / "out"),
                "--calibration",
                "none.json",
            ]
        )
        == 2
    )
    assert "pip install" in capsys.readouterr().err
