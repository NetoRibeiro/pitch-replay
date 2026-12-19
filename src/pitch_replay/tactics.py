"""Team lines and ball-possession plays from observed tracks in usable frames.

Lines split a team's visible outfield players into defence, midfield and attack
by depth. Plays follow one team's spell on the ball, from winning it until the
opponent wins it, a goal, a long loose ball, an unusable span or the clip end.
Both follow the tracking-format visibility rules: carried (unobserved)
positions and unusable frames never contribute.
"""

import numpy as np
import pandas as pd

from . import stats
from .tracking import Clip

LINE_NAMES = ("defence", "midfield", "attack")
MIN_LINE_PLAYERS = 7
GOAL_HALF_WIDTH_M = 3.66
BALL_RADIUS_M = 0.11
# Kick-off confirmation: the next restart (the ball reappearing after STILL_S
# seconds unseen, or still for STILL_S on the pitch) must be at the centre spot
# within RESTART_S seconds of the ball crossing.
RESTART_S = 180.0
STILL_S = 1.0
STILL_M = 0.5
CENTRE_SPOT_M = 2.0
PLAY_COLUMNS = {
    "team": "string",
    "start_frame": "int64",
    "end_frame": "int64",
    "outcome": "string",
    "passes": "int64",
    "goal_for": "object",
}
OUTCOMES = ("goal", "lost", "loose", "interrupted", "end")


def directions(clip: Clip) -> dict[str, int] | None:
    """Attack directions, cached on the immutable clip for per-frame use."""
    key = clip.meta.home_attacks
    if getattr(clip, "_tactics_directions_key", object()) != key:
        clip._tactics_directions = stats.attack_directions(clip)
        clip._tactics_directions_key = key
    return clip._tactics_directions


def team_lines(clip: Clip, frame: int, role: str) -> list[dict] | None:
    """Defence, midfield and attack lines, deepest first, or None if unknown.

    Needs a known attack direction, at least seven observed outfield players
    and a camera view covering the team's full depth across both touchlines.
    """
    if role not in ("home", "away") or not clip.usable(frame):
        return None
    known = directions(clip)
    if not known or role not in known:
        return None
    points = stats._team_points(clip, frame, role, known)
    return _lines(clip, frame, points, known[role])


def _lines(clip, frame, points, sign):
    if len(points) < MIN_LINE_PLAYERS:
        return None
    polygon = clip.visible_polygon(frame)
    if polygon is None:
        return None
    half_length = clip.meta.pitch_length / 2
    edge = clip.meta.pitch_width / 2 - 0.5
    x0 = max(-half_length, float(points[:, 0].min()) - 5)
    x1 = min(half_length, float(points[:, 0].max()) + 5)
    corners = np.array([[x0, -edge], [x1, -edge], [x1, edge], [x0, edge]])
    if not stats._inside(polygon, corners).all():
        return None
    order = np.argsort(sign * points[:, 0], kind="stable")
    ordered = points[order].astype(float)
    depth = sign * ordered[:, 0]
    total = np.concatenate(([0.0], np.cumsum(depth)))
    squares = np.concatenate(([0.0], np.cumsum(depth**2)))

    def cost(a, b):
        s = total[b] - total[a]
        return squares[b] - squares[a] - s * s / (b - a)

    n = len(depth)
    _, i, j = min(
        (cost(0, i) + cost(i, j) + cost(j, n), i, j)
        for i in range(1, n - 1)
        for j in range(i + 1, n)
    )
    lines = []
    for name, group in zip(LINE_NAMES, (ordered[:i], ordered[i:j], ordered[j:])):
        x = float(group[:, 0].mean())
        lines.append(
            {
                "name": name,
                "x": x,
                "y_min": float(group[:, 1].min()),
                "y_max": float(group[:, 1].max()),
                "n": len(group),
                "depth_m": float(sign * x + half_length),
            }
        )
    return lines


def _ball_samples(clip):
    """Observed ball positions in usable frames, one per frame, cached."""
    if not hasattr(clip, "_tactics_ball"):
        df = stats._usable_rows(clip)
        df = df.loc[df.role == "ball"].drop_duplicates("frame")
        clip._tactics_ball = (
            df.frame.to_numpy(dtype=np.int64),
            df[["x", "y"]].to_numpy(dtype=float),
        )
    return clip._tactics_ball


def ball_path(clip: Clip, start: int, end: int) -> list[np.ndarray]:
    """Observed ball positions in frames start..end, split where samples break."""
    if end < start:
        return []
    frames, xy = _ball_samples(clip)
    lo = np.searchsorted(frames, start, side="left")
    hi = np.searchsorted(frames, end, side="right")
    if hi <= lo:
        return []
    breaks = np.flatnonzero(np.diff(frames[lo:hi]) != 1) + 1
    return [run for run in np.split(xy[lo:hi], breaks) if len(run)]


def _restart_position(frames, xy, k, last_frame, still_frames, half_length):
    """Where play next restarts after sample k: the ball reappearing after at
    least still_frames unseen, or sitting still that long on the pitch."""
    start = k
    for i in range(k + 1, len(frames)):
        if frames[i] > last_frame:
            break
        if frames[i] - frames[i - 1] > still_frames:
            return xy[i]
        if (
            frames[i] - frames[i - 1] != 1
            or np.hypot(*(xy[i] - xy[start])) > STILL_M
            or abs(xy[start][0]) >= half_length
        ):
            start = i
        elif frames[i] - frames[start] >= still_frames:
            return xy[start]
    return None


def goals(clip: Clip) -> dict[int, int]:
    """Frames where a goal is confirmed, mapped to the goal side (+1 right, -1 left).

    Tracking has no ball height, so a ball between the posts may have gone over
    the bar. A goal therefore needs the observed ball to cross the goal line
    between the posts from inside the pitch, and the next restart to be a
    kick-off at the centre spot: the ball reappearing there after being unseen,
    or sitting still there.
    """
    if hasattr(clip, "_tactics_goals"):
        return clip._tactics_goals
    frames, xy = _ball_samples(clip)
    fps = clip.meta.fps
    half = clip.meta.pitch_length / 2
    still = max(1, round(STILL_S * fps))
    result = {}
    for k in range(1, len(frames)):
        (x0, y0), (x1, y1) = xy[k - 1], xy[k]
        if frames[k] - frames[k - 1] > 5 or not (
            abs(x0) < half <= abs(x1) - BALL_RADIUS_M
        ):
            continue
        side = 1 if x1 > 0 else -1
        y = y0 + (side * half - x0) / (x1 - x0) * (y1 - y0)
        if abs(y) > GOAL_HALF_WIDTH_M:
            continue
        restart = _restart_position(
            frames, xy, k, frames[k] + RESTART_S * fps, still, half
        )
        if restart is not None and np.hypot(*restart) <= CENTRE_SPOT_M:
            result[int(frames[k])] = side
    clip._tactics_goals = result
    return result


def _empty_plays():
    return pd.DataFrame(
        {name: pd.Series(dtype=dtype) for name, dtype in PLAY_COLUMNS.items()}
    )


def _owners(clip, radius_m, min_frames):
    """Per-frame owner role and track, with brief opponent contacts removed."""
    owners = stats.possession(clip, radius_m)
    roles = np.array(
        [None if pd.isna(r) else str(r) for r in owners.owner_role], dtype=object
    )
    tracks = np.array(
        [None if pd.isna(t) else int(t) for t in owners.owner_track_id], dtype=object
    )
    # Remove the shortest spells first, so a brief opponent contact cannot
    # split one long spell into pieces that are each too short to survive.
    for length in range(2, min_frames + 1):
        known = np.flatnonzero([r is not None for r in roles])
        if not len(known):
            break
        changes = np.flatnonzero(roles[known][1:] != roles[known][:-1]) + 1
        for run in np.split(known, changes):
            if len(run) < length:
                roles[run] = None
                tracks[run] = None
    return roles, tracks


def plays(
    clip: Clip,
    radius_m: float = 2.5,
    min_hold_s: float = 0.6,
    max_loose_s: float = 4.0,
) -> pd.DataFrame:
    """One row per play, in time order; see PLAY_COLUMNS and OUTCOMES.

    A spell shorter than min_hold_s is treated as a contact, not a change of
    possession. A same-team change of owner counts as a pass. A ball nobody
    owns for longer than max_loose_s ends the play at the last owned frame.
    A goal is confirmed as described in ``goals``.
    ``table.attrs["pass_frames"]`` lists each play's pass-reception frames.
    """
    n = clip.meta.n_frames
    if n == 0:
        return _empty_plays()
    fps = clip.meta.fps
    roles, tracks = _owners(clip, radius_m, max(1, round(min_hold_s * fps)))
    max_loose = max(1, round(max_loose_s * fps))
    confirmed = goals(clip)
    known = directions(clip)
    result = []
    pass_frames = []
    current = None

    def close(end, outcome, goal_for=None):
        pass_frames.append(current["pass_frames"])
        result.append(
            (
                current["team"],
                current["start"],
                end,
                outcome,
                current["passes"],
                goal_for,
            )
        )

    for f in range(n):
        if not clip.usable(f):
            if current is not None:
                close(f - 1, "interrupted")
                current = None
            continue
        side = confirmed.get(f)
        if current is not None and side is not None:
            scorer = current["team"]
            if known:
                scorer = next(team for team, s in known.items() if s == side)
            close(f, "goal", scorer)
            current = None
            continue
        role = roles[f]
        if role is None:
            if current is not None and f - current["last_owned"] > max_loose:
                close(current["last_owned"], "loose")
                current = None
            continue
        if current is not None and role != current["team"]:
            close(f, "lost")
            current = None
        if current is None:
            current = {
                "team": role,
                "start": f,
                "passes": 0,
                "track": tracks[f],
                "pass_frames": [],
            }
        elif tracks[f] != current["track"]:
            current["passes"] += 1
            current["pass_frames"].append(f)
            current["track"] = tracks[f]
        current["last_owned"] = f
    if current is not None:
        close(n - 1, "end")
    if not result:
        return _empty_plays()
    table = pd.DataFrame(result, columns=list(PLAY_COLUMNS)).astype(PLAY_COLUMNS)
    # Frames where a same-team pass reached its receiver, one list per play.
    table.attrs["pass_frames"] = pass_frames
    return table


def play_index(clip: Clip, table: pd.DataFrame) -> np.ndarray:
    """Row of the play covering each frame (the later play at a shared frame), or -1."""
    index = np.full(clip.meta.n_frames, -1, dtype=np.int64)
    for i, (start, end) in enumerate(zip(table.start_frame, table.end_frame)):
        index[int(start) : int(end) + 1] = i
    return index


def play_summary(clip: Clip) -> dict:
    """Whole-clip play counts per team, for the stats command."""
    table = plays(clip)
    result = {}
    for role in ("home", "away"):
        own = table.loc[table.team == role]
        result[role] = {
            "plays": len(own),
            "goals": int((table.goal_for == role).sum()),
            "lost": int((own.outcome == "lost").sum()),
            "won": int(((table.team != role) & (table.outcome == "lost")).sum()),
            "passes": int(own.passes.sum()),
        }
    return result
