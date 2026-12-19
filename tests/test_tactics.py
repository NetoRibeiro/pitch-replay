import numpy as np
import pandas as pd
import pytest
from test_stats import point
from test_tracking import meta, rows

from pitch_replay import tactics
from pitch_replay.tracking import Clip, Segment

# Home attacks right: depth grows with x for home, with -x for away.
HOME_433 = [(-30, y) for y in (-20, -7, 7, 20)]
HOME_433 += [(-10, y) for y in (-15, 0, 15)]
HOME_433 += [(10, y) for y in (-15, 0, 15)]


def formation(players, frames=1, keeper=(-50, 0), role="home", view=None, **kw):
    m = meta(frames, kw.get("segments"))
    m.home_attacks = kw.get("direction", "right")
    data = []
    for f in range(frames):
        if keeper is not None:
            data.append(point(f, *keeper, track=1, role=role))
        for i, (x, y) in enumerate(players):
            data.append(point(f, x, y, track=i + 2, role=role))
    return Clip(m, rows(data), view=view)


def test_three_lines_from_a_433_excluding_the_keeper():
    lines = tactics.team_lines(formation(HOME_433), 0, "home")
    assert [line["name"] for line in lines] == ["defence", "midfield", "attack"]
    assert [line["n"] for line in lines] == [4, 3, 3]
    assert [line["x"] for line in lines] == pytest.approx([-30, -10, 10])
    assert (lines[0]["y_min"], lines[0]["y_max"]) == (-20, 20)
    assert lines[0]["depth_m"] == pytest.approx(22.5)


def test_lines_follow_attack_direction_for_the_away_team():
    mirrored = [(-x, y) for x, y in HOME_433]
    clip = formation(mirrored, keeper=(50, 0), role="away")
    lines = tactics.team_lines(clip, 0, "away")
    assert [line["x"] for line in lines] == pytest.approx([30, 10, -10])
    assert [line["n"] for line in lines] == [4, 3, 3]


def test_lone_striker_is_its_own_line():
    players = [(-30, y) for y in (-20, -7, 7, 20)]
    players += [(-12, y) for y in (-24, -12, 0, 12, 24)]
    players += [(15, 0)]
    lines = tactics.team_lines(formation(players), 0, "home")
    assert [line["n"] for line in lines] == [4, 5, 1]


def test_lines_need_enough_visible_outfield_players():
    assert tactics.team_lines(formation(HOME_433[:6]), 0, "home") is None
    assert tactics.team_lines(formation(HOME_433[:7]), 0, "home") is not None


def test_lines_ignore_unobserved_players_and_unusable_frames():
    clip = formation(HOME_433, frames=2, segments=[Segment(1, 1, False)])
    assert tactics.team_lines(clip, 1, "home") is None
    df = clip.frames.copy()
    df.loc[df.track_id.isin([2, 3, 4, 5]), "observed"] = False
    hidden = Clip(clip.meta, df)
    assert tactics.team_lines(hidden, 0, "home") is None  # six observed outfield


def test_lines_need_known_direction_and_full_camera_coverage():
    m = meta(1)
    data = [point(0, x, y, track=i + 2) for i, (x, y) in enumerate(HOME_433)]
    assert tactics.team_lines(Clip(m, rows(data)), 0, "home") is None
    half = pd.DataFrame(
        {"frame": [0], "polygon": [[-52.5, -34, 0, -34, 0, 34, -52.5, 34]]}
    )
    assert tactics.team_lines(formation(HOME_433, view=half), 0, "home") is None
    whole = pd.DataFrame(
        {"frame": [0], "polygon": [[-52.5, -34, 52.5, -34, 52.5, 34, -52.5, 34]]}
    )
    assert tactics.team_lines(formation(HOME_433, view=whole), 0, "home") is not None
    assert tactics.team_lines(formation(HOME_433), 0, "referee") is None


# Plays: A(1) and B(2) are home, C(11) is away; the ball is track 99.
PLAYERS = {1: ("home", -10, 0), 2: ("home", 0, 0), 11: ("away", 10, 0)}


def play_clip(ball, segments=None, observed=None, direction="right"):
    n = len(ball)
    m = meta(n, segments)
    m.home_attacks = direction
    data = []
    for f, (bx, by) in enumerate(ball):
        for track, (role, x, y) in PLAYERS.items():
            data.append(point(f, x, y, track=track, role=role))
        seen = True if observed is None else observed(f)
        data.append(point(f, bx, by, track=99, role="ball", observed=seen))
    return Clip(m, rows(data))


def near(track):
    _, x, y = PLAYERS[track]
    return (x + 0.5, y)


def test_play_ends_when_the_other_team_wins_the_ball():
    ball = [near(1)] * 10 + [(-5, 5)] * 5 + [near(2)] * 10 + [near(11)] * 15
    plays = tactics.plays(play_clip(ball))
    assert list(plays.team) == ["home", "away"]
    first, second = plays.iloc[0], plays.iloc[1]
    assert (first.start_frame, first.end_frame, first.outcome) == (0, 25, "lost")
    assert first.passes == 1
    assert plays.attrs["pass_frames"] == [[15], []]
    assert (second.start_frame, second.end_frame) == (25, 39)
    assert second.outcome == "end"


def test_brief_contact_by_the_opponent_is_not_a_turnover():
    ball = [near(1)] * 12 + [near(11)] * 3 + [near(2)] * 12
    plays = tactics.plays(play_clip(ball))
    assert list(plays.team) == ["home"]
    assert plays.iloc[0].passes == 1


def kick_off_after(shot, restart=(0.0, 0.0)):
    """Ball held by B, then shot; hidden, then still at the restart point."""
    ball = [near(2)] * 20 + shot + [restart] * 7 + [restart] * 30
    hidden = range(20 + len(shot), 27 + len(shot))
    return play_clip(ball, observed=lambda f: f not in hidden)


def test_goal_ends_the_play_and_credits_the_attacking_team():
    clip = kick_off_after([(30, 0), (45, 1), (53, 1)])
    assert tactics.goals(clip) == {22: 1}
    plays = tactics.plays(clip)
    play = plays.iloc[0]
    assert (play.outcome, play.end_frame, play.goal_for) == ("goal", 22, "home")
    # B stands on the centre spot, so the kick-off starts a new play.
    assert plays.iloc[1].start_frame == 30


def test_goal_needs_a_kick_off_restart():
    # Over the bar: same crossing, but the restart is a goal kick.
    clip = kick_off_after([(30, 0), (45, 1), (53, 1)], restart=(47.0, 3.0))
    assert tactics.goals(clip) == {}
    assert "goal" not in set(tactics.plays(clip).outcome)


def test_wide_or_unobserved_ball_is_not_a_goal():
    wide = kick_off_after([(53, 9)])
    assert tactics.goals(wide) == {}
    ball = [near(2)] * 20 + [(53, 0)] * 3 + [(0.0, 0.0)] * 30
    hidden = play_clip(ball, observed=lambda f: not 20 <= f < 23)
    assert tactics.goals(hidden) == {}
    # Already behind the line and running along it: no crossing between posts.
    along = play_clip([near(2)] * 20 + [(53, -9), (53, -4), (53, 0), (53, 4)])
    assert tactics.goals(along) == {}


def test_unusable_span_interrupts_a_play():
    ball = [near(1)] * 20 + [near(2)] * 20
    plays = tactics.plays(play_clip(ball, segments=[Segment(15, 24, False)]))
    assert list(plays.outcome) == ["interrupted", "end"]
    assert plays.iloc[0].end_frame == 14 and plays.iloc[1].start_frame == 25
    assert list(plays.passes) == [0, 0]


def test_long_loose_ball_ends_the_play():
    ball = [near(1)] * 20 + [(-5, 20)] * 150 + [near(1)] * 20
    plays = tactics.plays(play_clip(ball))
    assert list(plays.outcome) == ["loose", "end"]
    assert plays.iloc[0].end_frame == 19


def test_no_ball_or_empty_clip_has_no_plays():
    for clip in (Clip(meta(0), rows([])), play_clip([])):
        plays = tactics.plays(clip)
        assert plays.empty and list(plays.columns) == list(tactics.PLAY_COLUMNS)


def test_play_index_maps_every_frame_to_its_play():
    ball = [near(1)] * 10 + [(-5, 5)] * 5 + [near(2)] * 10 + [near(11)] * 15
    clip = play_clip(ball)
    index = tactics.play_index(clip, tactics.plays(clip))
    assert index[0] == 0 and index[24] == 0 and index[25] == 1 and index[39] == 1
    assert len(index) == clip.meta.n_frames


def test_ball_path_uses_only_observed_usable_samples():
    ball = [(float(f), 0.0) for f in range(10)]
    clip = play_clip(ball, segments=[Segment(6, 6, False)], observed=lambda f: f != 3)
    runs = tactics.ball_path(clip, 0, 9)
    assert [list(r[:, 0]) for r in runs] == [[0, 1, 2], [4, 5], [7, 8, 9]]
    assert tactics.ball_path(clip, 8, 3) == []
    np.testing.assert_allclose(tactics.ball_path(clip, 4, 5)[0], [[4, 0], [5, 0]])


def test_renderer_draws_lines_path_and_highlight():
    from pitch_replay.renderer import Renderer, RenderOptions

    ball = [near(1)] * 10 + [(-5, 5)] * 5 + [near(2)] * 10 + [near(11)] * 15
    clip = play_clip(ball)
    renderer = Renderer(clip)
    plain = RenderOptions(width=640, height=360)
    tactical = RenderOptions(width=640, height=360, ball_path=True)
    before = renderer.frame_image(20, plain)
    assert (renderer.frame_image(20, tactical) != before).any()
    # Just after the away team wins the ball, a banner sits above the pitch.
    top = slice(0, 40), slice(150, 320)
    after_plain = renderer.frame_image(30, plain)[top]
    after = renderer.frame_image(30, tactical)[top]
    assert (after != after_plain).any()
    late = RenderOptions(width=640, height=360, ball_path=True, highlight_seconds=0)
    assert (renderer.frame_image(30, late)[top] == after_plain).all()
    lines = formation(HOME_433)
    r = Renderer(lines)
    assert (
        r.frame_image(0, RenderOptions(width=640, height=360, team_lines=True))
        != r.frame_image(0, RenderOptions(width=640, height=360))
    ).any()


def test_renderer_tactics_on_empty_and_ball_free_clips():
    from pitch_replay.renderer import Renderer, RenderOptions

    opts = RenderOptions(width=320, height=180, team_lines=True, ball_path=True)
    for clip in (Clip(meta(0), rows([])), formation(HOME_433)):
        image = Renderer(clip).frame_image(0, opts)
        assert image.shape == (180, 320, 3)


def test_play_summary_counts_per_team():
    ball = [near(1)] * 10 + [(-5, 5)] * 5 + [near(2)] * 10 + [near(11)] * 15
    summary = tactics.play_summary(play_clip(ball))
    assert summary["home"] == {"plays": 1, "goals": 0, "lost": 1, "won": 0, "passes": 1}
    assert summary["away"] == {"plays": 1, "goals": 0, "lost": 0, "won": 1, "passes": 0}


def test_kick_off_seen_only_once_the_ball_is_moving():
    # Some providers track the ball only in play: it reappears already rolling.
    shot = [(30, 0), (45, 1), (53, 1)]
    rolling = [(0.3 * i - 0.6, 0.1) for i in range(20)]
    ball = [near(2)] * 20 + shot + [(53, 1)] * 40 + rolling
    hidden = range(23, 63)
    clip = play_clip(ball, observed=lambda f: f not in hidden)
    assert tactics.goals(clip) == {22: 1}
    # A ball resting in the net is not the restart; the still kick-off is.
    still_in_net = play_clip([near(2)] * 20 + shot + [(53, 1)] * 40 + [(0, 0)] * 30)
    assert tactics.goals(still_in_net) == {22: 1}
