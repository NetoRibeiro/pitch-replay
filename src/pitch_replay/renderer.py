"""One anti-aliased raster renderer shared by the window and MP4 exporter."""

from dataclasses import dataclass
import math

import numpy as np
import skia

from . import stats, tactics
from .tracking import Clip
from .colours import display_colours, control_tints


@dataclass
class RenderOptions:
    width: int = 1920
    height: int = 1080
    labels: str | bool = True
    trails: bool = False
    trail_seconds: float = 3.0
    heatmap: str | None = None
    shape: bool = False
    hud: bool = True
    selected_track: int | None = None
    playback_speed: float = 1.0
    compact_hud: bool = False
    control: bool = False
    lines: bool = False
    team_lines: bool = False
    ball_path: bool = False
    highlight_seconds: float = 3.0

    @property
    def label_mode(self):
        return (
            "id"
            if self.labels is True
            else "off"
            if self.labels is False
            else self.labels
        )

    def __post_init__(self):
        if self.label_mode not in ("id", "speed", "off"):
            raise ValueError("labels must be id, speed or off")


def _colour(hex_colour, alpha=1.0):
    return skia.ColorSetARGB(
        round(255 * alpha), *[int(hex_colour[i : i + 2], 16) for i in (1, 3, 5)]
    )


def _paint(colour, width=0):
    p = skia.Paint(Color=colour, AntiAlias=True)
    if width:
        p.setStyle(skia.Paint.kStroke_Style)
        p.setStrokeWidth(width)
    return p


def _typeface(families):
    for family in families:
        face = skia.Typeface.MakeFromName(family, skia.FontStyle())
        if face is not None:
            return face
    # Let the platform font manager choose if none of the named families exists.
    return skia.Typeface.MakeFromName(None, skia.FontStyle())


@dataclass
class _TrackSamples:
    role: str
    frames: np.ndarray
    points: np.ndarray
    eligible: np.ndarray
    first: int
    last: int


class Renderer:
    def __init__(self, clip: Clip):
        self.clip = clip
        self.colours = display_colours(
            {"home": clip.meta.home.colour, "away": clip.meta.away.colour}
        )
        self.control_colours = control_tints(self.colours)
        self._font = _typeface(
            ("Helvetica Neue", "Arial", "DejaVu Sans", "Liberation Sans", "sans-serif")
        )
        self._mono = _typeface(
            ("Menlo", "Consolas", "DejaVu Sans Mono", "Liberation Mono", "monospace")
        )
        self._static = {}
        self._heats = {r: stats.heatmap(clip, r) for r in ("home", "away")}
        self._heat_images = {}
        self._summary = stats.summary(clip)
        self._positions = stats.position_series(clip).to_dict("records")
        self._smooth = {
            (r.frame, r.track_id): r.speed_mps
            for r in stats.smoothed_speed(clip).itertuples(index=False)
        }
        self._shares, self._passes = stats.cumulative_team_stats(clip)
        self._kin = {
            (r.frame, r.track_id): (r.speed_mps, r.cum_distance_m)
            for r in stats.track_kinematics(clip).itertuples(index=False)
        }
        self._play_data = None
        self._trails = {}
        for track, group in clip.frames.groupby("track_id", sort=False):
            frames = group.frame.to_numpy()
            eligible = group.observed.to_numpy() & clip._usable[frames]
            self._trails[track] = _TrackSamples(
                str(group.role.iloc[0]),
                frames,
                group[["x", "y"]].to_numpy(),
                eligible,
                int(frames[0]),
                int(frames[-1]),
            )
        self._pitch_layer(RenderOptions())

    def _geometry(self, opts):
        if opts.width <= 0 or opts.height <= 0:
            raise ValueError("image dimensions must be positive")
        available = opts.width * (0.74 if opts.hud and not opts.compact_hud else 1)
        height = opts.height * (0.91 if opts.hud and opts.compact_hud else 1)
        margin = (
            min(available * 0.025, height * 0.025)
            if opts.compact_hud
            else min(available * 0.055, height * 0.10)
        )
        scale = min(
            (available - 2 * margin) / self.clip.meta.pitch_length,
            (height - 2 * margin) / self.clip.meta.pitch_width,
        )
        return available / 2, height / 2, scale, available

    def pitch_to_px(
        self, x: float, y: float, opts: RenderOptions
    ) -> tuple[float, float]:
        cx, cy, scale, _ = self._geometry(opts)
        return cx + x * scale, cy + y * scale

    def _text(self, canvas, text, x, y, size, colour="#E9F0F2", mono=False):
        if str(text).endswith(" km/h"):
            number, unit = str(text).split(" ", 1)
            font = skia.Font(self._mono if mono else self._font, size)
            canvas.drawString(number, x, y, font, _paint(_colour(colour)))
            canvas.drawString(
                " " + unit,
                x + font.measureText(number),
                y,
                skia.Font(self._mono if mono else self._font, size * 0.7),
                _paint(_colour(colour)),
            )
            return
        canvas.drawString(
            str(text),
            x,
            y,
            skia.Font(self._mono if mono else self._font, size),
            _paint(_colour(colour)),
        )

    def _hud_text(
        self, canvas, text, x, y, size, colour="#E9F0F2", mono=False, right=None
    ):
        """Fit the actual string before submitting glyphs to the clipped HUD."""
        right = self._hud_edge if right is None else min(right, self._hud_edge)
        font = skia.Font(self._mono if mono else self._font, size)
        text = str(text)
        if x + font.measureText(text) > right:
            while text and x + font.measureText(text + "…") > right:
                text = text[:-1]
            text = text + "…" if text else ""
        self._text(canvas, text, x, y, size, colour, mono)

    def _pitch_layer(self, opts):
        key = (opts.width, opts.height, opts.hud, opts.compact_hud)
        if key in self._static:
            return self._static[key]
        surface = skia.Surface(opts.width, opts.height)
        canvas = surface.getCanvas()
        canvas.clear(_colour("#0C151C"))
        cx, cy, scale, _ = self._geometry(opts)
        length, width = self.clip.meta.pitch_length, self.clip.meta.pitch_width
        canvas.save()
        canvas.translate(cx, cy)
        canvas.scale(scale, scale)
        rect = skia.Rect.MakeLTRB(-length / 2, -width / 2, length / 2, width / 2)
        canvas.drawRect(rect, _paint(_colour("#183D35")))
        for i in range(10):
            if i % 2 == 0:
                canvas.drawRect(
                    skia.Rect.MakeXYWH(
                        -length / 2 + i * length / 10, -width / 2, length / 10, width
                    ),
                    _paint(_colour("#1C443B")),
                )
        line = _paint(_colour("#A2BFB2", 0.85), max(0.13, 1.2 / scale))
        canvas.drawRect(rect, line)
        canvas.drawLine(0, -width / 2, 0, width / 2, line)
        canvas.drawCircle(0, 0, 9.15, line)
        canvas.drawCircle(0, 0, 0.22, _paint(_colour("#D2E1D8")))
        for sign in (-1, 1):
            goal_x = sign * length / 2
            for depth, box_width in [(16.5, 40.32), (5.5, 18.32)]:
                x0, x1 = sorted((goal_x, goal_x - sign * depth))
                canvas.drawRect(
                    skia.Rect.MakeLTRB(x0, -box_width / 2, x1, box_width / 2), line
                )
            spot_x = goal_x - sign * 11
            canvas.drawCircle(spot_x, 0, 0.22, _paint(_colour("#D2E1D8")))
            arc = skia.Rect.MakeLTRB(spot_x - 9.15, -9.15, spot_x + 9.15, 9.15)
            angle = math.degrees(math.acos(5.5 / 9.15))
            canvas.drawArc(
                arc, -angle if sign < 0 else 180 - angle, 2 * angle, False, line
            )
            x0, x1 = sorted((goal_x, goal_x + sign * 2))
            canvas.drawRect(skia.Rect.MakeLTRB(x0, -3.66, x1, 3.66), line)
            for sy in (-1, 1):
                corner_y = sy * width / 2
                oval = skia.Rect.MakeLTRB(
                    goal_x - 1, corner_y - 1, goal_x + 1, corner_y + 1
                )
                start = (
                    0
                    if sign < 0 and sy < 0
                    else 90
                    if sign > 0 and sy < 0
                    else 180
                    if sign > 0
                    else 270
                )
                canvas.drawArc(oval, start, 90, False, line)
        canvas.restore()
        # Only retain the current geometry, avoiding growth while resizing.
        self._static = {key: surface.makeImageSnapshot()}
        return self._static[key]

    def _heat_layer(self, role):
        if role not in self._heat_images:
            h = self._heats[role]
            rgba = np.zeros((*h.shape, 4), dtype=np.uint8)
            rgba[:, :, :3] = [int(self.colours[role][i : i + 2], 16) for i in (1, 3, 5)]
            rgba[:, :, 3] = (np.sqrt(h / max(1, h.max())) * 130).astype("uint8")
            self._heat_images[role] = skia.Image.fromarray(
                rgba, colorType=skia.ColorType.kRGBA_8888_ColorType
            )
        return self._heat_images[role]

    def frame_image(self, frame: int, opts: RenderOptions) -> np.ndarray:
        surface = skia.Surface(opts.width, opts.height)
        canvas = surface.getCanvas()
        canvas.drawImage(self._pitch_layer(opts), 0, 0)
        cx, cy, scale, available = self._geometry(opts)
        unit = min(opts.width / 1920, opts.height / 1080)
        radius = max(3, 8 * unit)
        pitch_rect = skia.Rect.MakeLTRB(
            *self.pitch_to_px(
                -self.clip.meta.pitch_length / 2, -self.clip.meta.pitch_width / 2, opts
            ),
            *self.pitch_to_px(
                self.clip.meta.pitch_length / 2, self.clip.meta.pitch_width / 2, opts
            ),
        )
        if opts.heatmap in ("home", "away"):
            canvas.drawImageRect(
                self._heat_layer(opts.heatmap),
                pitch_rect,
                skia.SamplingOptions(skia.FilterMode.kLinear),
            )
        if opts.control:
            self._draw_control(canvas, frame, opts, pitch_rect)
        if opts.lines:
            self._draw_lines(canvas, frame, opts)
        if opts.team_lines:
            self._draw_team_lines(canvas, frame, opts)
        if opts.shape:
            for role in ("home", "away"):
                points = stats.team_shape_hull(self.clip, frame, role)
                if len(points):
                    path = skia.Path()
                    path.moveTo(*self.pitch_to_px(*points[0], opts))
                    for p in points[1:]:
                        path.lineTo(*self.pitch_to_px(*p, opts))
                    path.close()
                    canvas.drawPath(path, _paint(_colour(self.colours[role], 0.16)))
                    canvas.drawPath(
                        path,
                        _paint(_colour(self.colours[role], 0.65), max(1, unit * 2)),
                    )
        if opts.trails:
            start = frame - max(0, opts.trail_seconds) * self.clip.meta.fps
            for data in self._trails.values():
                if data.first > frame or data.last < start:
                    continue
                lo = np.searchsorted(data.frames, start, side="left")
                hi = np.searchsorted(data.frames, frame, side="right")
                indices = np.flatnonzero(data.eligible[lo:hi]) + lo
                if len(indices) < 2:
                    continue
                breaks = np.flatnonzero(np.diff(data.frames[indices]) != 1) + 1
                points = data.points[indices] * scale + (cx, cy)
                path = skia.Path()
                for run in np.split(points, breaks):
                    if len(run) >= 2:
                        path.addPoly(list(zip(run[:, 0], run[:, 1])), False)
                canvas.drawPath(
                    path,
                    _paint(_colour(self.colours[data.role], 0.30), max(1, unit * 2)),
                )
        if opts.ball_path:
            self._draw_ball_path(canvas, frame, opts)
        data = self.clip.at(frame)
        # Draw every dot (ball last), then all labels above the dots.
        objects = sorted(data.itertuples(index=False), key=lambda r: r.role == "ball")
        for row in objects:
            x, y = self.pitch_to_px(row.x, row.y, opts)
            r = radius * (0.60 if row.role == "ball" else 1)
            colour = self.colours[row.role]
            if row.role == "unknown":
                box = skia.Rect.MakeXYWH(x - r, y - r, 2 * r, 2 * r)
                canvas.drawRect(box, _paint(_colour("#0A1720"), max(3, 4 * unit)))
                canvas.drawRect(
                    box,
                    _paint(
                        _colour(colour, 1 if row.observed else 0.35), max(1, 2 * unit)
                    ),
                )
            elif row.observed:
                canvas.drawCircle(
                    x, y, r + max(1, unit * 2), _paint(_colour("#0A1720"))
                )
                canvas.drawCircle(x, y, r, _paint(_colour(colour)))
            else:
                canvas.drawCircle(
                    x, y, r, _paint(_colour(colour, 0.35), max(1, 2 * unit))
                )
            if row.track_id == opts.selected_track:
                canvas.drawCircle(
                    x,
                    y,
                    r + 6 * unit,
                    _paint(_colour("#F5F1D6", 0.85), max(1, unit * 2)),
                )
        if opts.label_mode != "off":
            for row in objects:
                if row.observed and row.role != "ball":
                    x, y = self.pitch_to_px(row.x, row.y, opts)
                    text, colour = str(row.track_id), "#E9F0F2"
                    if opts.label_mode == "speed":
                        speed = self._smooth.get((frame, row.track_id), float("nan"))
                        if not np.isfinite(speed):
                            continue
                        text = f"{speed * 3.6:.0f} km/h"
                        colour = (
                            "#FFCB69"
                            if speed >= stats.SPRINT_THRESHOLD_MPS
                            else "#A9E8F5"
                        )
                    self._text(
                        canvas,
                        text,
                        x + radius + 4 * unit,
                        y + 4 * unit,
                        max(8, 15 * unit),
                        colour,
                    )
        if self.clip.meta.n_frames and not self.clip.usable(frame):
            canvas.drawRect(
                skia.Rect.MakeXYWH(0, 0, available, opts.height),
                _paint(_colour("#050B10", 0.60)),
            )
        if opts.ball_path:
            self._draw_highlight(canvas, frame, opts, available)
        if opts.hud:
            self._hud_edge = opts.width - 1
            canvas.save()
            if opts.compact_hud:
                canvas.clipRect(
                    skia.Rect.MakeLTRB(
                        0, opts.height - 135 * unit, opts.width - 1, opts.height - 1
                    )
                )
                self._draw_compact_hud(canvas, frame, opts)
            else:
                canvas.clipRect(
                    skia.Rect.MakeLTRB(
                        available - max(1, unit), 1, opts.width - 1, opts.height - 1
                    )
                )
                self._draw_hud(canvas, frame, opts, available)
            canvas.restore()
        rgba = surface.makeImageSnapshot().toarray(
            colorType=skia.ColorType.kRGBA_8888_ColorType
        )
        return np.ascontiguousarray(rgba[:, :, :3])

    def _current(self, frame):
        return self._positions[frame] if 0 <= frame < len(self._positions) else {}

    def _draw_control(self, canvas, frame, opts, rect):
        control = stats.space_control(self.clip, frame)
        if control is None:
            return
        grid, _ = control
        rgba = np.zeros((*grid.shape, 4), dtype=np.uint8)
        for i, role in enumerate(("home", "away")):
            rgba[grid == i, :3] = [
                int(self.control_colours[role][j : j + 2], 16) for j in (1, 3, 5)
            ]
            rgba[grid == i, 3] = round(255 * 0.28)
        image = skia.Image.fromarray(
            rgba, colorType=skia.ColorType.kRGBA_8888_ColorType
        )
        canvas.save()
        polygon = self.clip.visible_polygon(frame)
        path = skia.Path()
        path.addPoly([self.pitch_to_px(*p, opts) for p in polygon], True)
        # Clip after filtering as well: no interpolation halo outside the camera view.
        canvas.clipPath(path, doAntiAlias=False)
        canvas.drawImageRect(image, rect, skia.SamplingOptions(skia.FilterMode.kLinear))
        canvas.restore()
        if self.clip.view is not None:
            paint = _paint(_colour("#ADC4BF", 0.7), 1)
            paint.setPathEffect(skia.DashPathEffect.Make([5.0, 4.0], 0))
            canvas.drawPath(path, paint)

    def _draw_lines(self, canvas, frame, opts):
        current = self._current(frame)
        u = min(opts.width / 1920, opts.height / 1080)
        for role in ("home", "away"):
            x, height = (
                current.get(f"{role}_line_x", float("nan")),
                current.get(f"{role}_line", float("nan")),
            )
            if not np.isfinite(x):
                continue
            colour = self.colours[role]
            paint = _paint(_colour(colour, 0.9), max(1, 2 * u))
            paint.setPathEffect(skia.DashPathEffect.Make([8.0, 6.0], 0))
            p0 = self.pitch_to_px(x, -self.clip.meta.pitch_width / 2, opts)
            p1 = self.pitch_to_px(x, self.clip.meta.pitch_width / 2, opts)
            canvas.drawLine(*p0, *p1, paint)
            suffix = (
                "*"
                if self._summary["attack_directions"]["source"] == "inferred"
                else ""
            )
            self._text(
                canvas,
                f"{height:.0f} m{suffix}",
                p1[0] + 5 * u,
                p1[1] - 6 * u,
                max(8, 16 * u),
                colour,
            )

    def _plays(self):
        """Plays, frame index and pass frames, computed on first use."""
        if self._play_data is None:
            table = tactics.plays(self.clip)
            self._play_data = (
                table,
                tactics.play_index(self.clip, table),
                table.attrs.get("pass_frames", []),
            )
        return self._play_data

    def _play_at(self, frame):
        table, index, _ = self._plays()
        if not 0 <= frame < len(index) or index[frame] < 0:
            return None
        return int(index[frame])

    def _finished_play(self, frame, opts):
        """A play that ended in a goal or lost ball within the highlight window."""
        table, _, _ = self._plays()
        window = max(0.0, opts.highlight_seconds) * self.clip.meta.fps
        ended = table.loc[
            table.outcome.isin(["goal", "lost"])
            & (table.end_frame <= frame)
            & (table.end_frame >= frame - window)
        ]
        return None if ended.empty else int(ended.index[-1])

    def _path(self, canvas, runs, opts, colour, alpha, width):
        path = skia.Path()
        for run in runs:
            if len(run) >= 2:
                path.addPoly([self.pitch_to_px(*p, opts) for p in run], False)
        paint = _paint(_colour("#0A1720", alpha * 0.8), width + 3)
        paint.setStrokeJoin(skia.Paint.kRound_Join)
        paint.setStrokeCap(skia.Paint.kRound_Cap)
        canvas.drawPath(path, paint)
        paint = _paint(_colour(colour, alpha), width)
        paint.setStrokeJoin(skia.Paint.kRound_Join)
        paint.setStrokeCap(skia.Paint.kRound_Cap)
        canvas.drawPath(path, paint)

    def _ball_at(self, frame):
        runs = tactics.ball_path(self.clip, frame, frame)
        return runs[0][0] if runs else None

    def _draw_play(self, canvas, i, upto, opts, alpha):
        table, _, pass_frames = self._plays()
        play = table.iloc[i]
        u = min(opts.width / 1920, opts.height / 1080)
        colour = self.colours[play.team]
        end = min(upto, int(play.end_frame))
        runs = tactics.ball_path(self.clip, int(play.start_frame), end)
        self._path(canvas, runs, opts, colour, alpha, max(1.5, 3.5 * u))
        start = runs[0][0] if runs else None
        if start is not None:
            canvas.drawCircle(
                *self.pitch_to_px(*start, opts),
                max(3, 7 * u),
                _paint(_colour(colour, alpha), max(1, 2.5 * u)),
            )
        for f in pass_frames[i] if i < len(pass_frames) else []:
            if f > end:
                break
            position = self._ball_at(f)
            if position is not None:
                x, y = self.pitch_to_px(*position, opts)
                canvas.drawCircle(
                    x, y, max(2.5, 5 * u), _paint(_colour("#0A1720", alpha))
                )
                canvas.drawCircle(
                    x, y, max(1.5, 3.5 * u), _paint(_colour("#F5F1D6", alpha))
                )

    def _draw_ball_path(self, canvas, frame, opts):
        finished = self._finished_play(frame, opts)
        current = self._play_at(frame)
        if finished is not None and finished != current:
            self._draw_play(canvas, finished, frame, opts, 0.55)
        if current is not None:
            self._draw_play(canvas, current, frame, opts, 0.95)

    def _draw_highlight(self, canvas, frame, opts, available):
        i = self._finished_play(frame, opts)
        if i is None:
            return
        table, _, _ = self._plays()
        play = table.iloc[i]
        u = min(opts.width / 1920, opts.height / 1080)
        end = int(play.end_frame)
        seconds = (end - int(play.start_frame)) / self.clip.meta.fps
        if play.outcome == "goal":
            team = play.goal_for if play.goal_for in self.colours else play.team
            title = "GOAL"
        else:
            team = "away" if play.team == "home" else "home"
            title = "BALL WON"
            position = self._ball_at(end)
            if position is not None:
                canvas.drawCircle(
                    *self.pitch_to_px(*position, opts),
                    max(6, 16 * u),
                    _paint(_colour(self.colours[team], 0.9), max(1.5, 3 * u)),
                )
        name = (self.clip.meta.home if team == "home" else self.clip.meta.away).name
        team_name = {
            "home": self.clip.meta.home.name,
            "away": self.clip.meta.away.name,
        }
        if play.outcome != "goal":
            detail = f"from {team_name[play.team]} after {play.passes} passes"
        elif play.team == team:
            detail = f"{play.passes} passes, {seconds:.1f} s"
        else:
            detail = f"last touched by {team_name[play.team]}"
        big, small = skia.Font(self._font, 34 * u), skia.Font(self._font, 19 * u)
        heading = f"{title}  {name}"
        width = max(big.measureText(heading), small.measureText(detail)) + 48 * u
        x, y = available / 2 - width / 2, 22 * u
        canvas.drawRoundRect(
            skia.Rect.MakeXYWH(x, y, width, 82 * u),
            10 * u,
            10 * u,
            _paint(_colour("#0A1720", 0.86)),
        )
        canvas.drawRect(
            skia.Rect.MakeXYWH(x, y, 7 * u, 82 * u),
            _paint(_colour(self.colours[team])),
        )
        self._text(canvas, heading, x + 26 * u, y + 40 * u, 34 * u)
        self._text(canvas, detail, x + 26 * u, y + 68 * u, 19 * u, "#9DB4BF")

    def _draw_team_lines(self, canvas, frame, opts):
        u = min(opts.width / 1920, opts.height / 1080)
        for role in ("home", "away"):
            lines = tactics.team_lines(self.clip, frame, role)
            if not lines:
                continue
            colour = self.colours[role]
            for line in lines:
                p0 = self.pitch_to_px(line["x"], line["y_min"] - 2, opts)
                p1 = self.pitch_to_px(line["x"], line["y_max"] + 2, opts)
                paint = _paint(_colour(colour, 0.75), max(1.5, 4 * u))
                paint.setStrokeCap(skia.Paint.kRound_Cap)
                canvas.drawLine(*p0, *p1, paint)
                self._text(
                    canvas,
                    f"{line['name'][:3].upper()} {line['n']}",
                    p0[0] - 18 * u,
                    p0[1] - 8 * u,
                    max(8, 14 * u),
                    colour,
                )

    def _tactics_hud(self, canvas, frame, opts, x, y, u):
        row = y
        if opts.ball_path:
            table, _, _ = self._plays()
            i = self._play_at(frame)
            self._hud_text(canvas, "PLAY (now)", x, row, 16 * u, "#9DB4BF")
            if i is None:
                self._hud_text(canvas, "—", x, row + 29 * u, 21 * u)
            else:
                play = table.iloc[i]
                _, _, pass_frames = self._plays()
                made = sum(1 for f in pass_frames[i] if f <= frame)
                seconds = (min(frame, int(play.end_frame)) - int(play.start_frame)) / (
                    self.clip.meta.fps
                )
                self._hud_text(
                    canvas,
                    f"{made} passes  {seconds:.1f} s",
                    x,
                    row + 29 * u,
                    21 * u,
                    self.colours[play.team],
                    mono=True,
                )
            row += 62 * u
        if opts.team_lines:
            self._hud_text(
                canvas, "LINES (now): def / mid / att m", x, row, 16 * u, "#9DB4BF"
            )
            for i, role in enumerate(("home", "away")):
                lines = tactics.team_lines(self.clip, frame, role)
                text = (
                    "/".join(f"{line['depth_m']:.0f}" for line in lines)
                    if lines
                    else "—"
                )
                self._hud_text(
                    canvas,
                    text,
                    x + i * 190 * u,
                    row + 29 * u,
                    21 * u,
                    self.colours[role],
                    mono=True,
                    right=x + (i + 1) * 190 * u - 8 * u,
                )

    def _draw_hud(self, canvas, frame, opts, left):
        u = min(opts.width / 1920, opts.height / 1080)
        x, y = left + 35 * u, 86 * u
        width = opts.width - x - 35 * u
        canvas.drawLine(
            left,
            45 * u,
            left,
            opts.height - 45 * u,
            _paint(_colour("#2A3C44"), max(1, u)),
        )
        self._hud_text(canvas, "PITCH REPLAY", x, y, 22 * u, "#9DB4BF")
        t = max(0, min(frame, max(0, self.clip.meta.n_frames - 1))) / self.clip.meta.fps
        tenths = round(t * 10)
        minutes, remainder = divmod(tenths, 600)
        clock = f"{minutes:02d}:{remainder / 10:04.1f}"
        self._hud_text(canvas, clock, x, y + 85 * u, 54 * u, mono=True)
        self._hud_text(
            canvas,
            f"{opts.playback_speed:g}x  /  {self._status_text(frame)}",
            x,
            y + 124 * u,
            19 * u,
            "#9DB4BF",
        )
        if self._summary["attack_directions"]["source"] == "inferred":
            self._hud_text(
                canvas, "direction inferred", x, y + 158 * u, 17 * u, "#FFCB69"
            )
        for i, (role, team) in enumerate(
            (("home", self.clip.meta.home), ("away", self.clip.meta.away))
        ):
            ty = y + (206 + i * 48) * u
            canvas.drawCircle(
                x + 6 * u, ty - 6 * u, 6 * u, _paint(_colour(self.colours[role]))
            )
            self._hud_text(canvas, team.name, x + 26 * u, ty, 25 * u)
        self._hud_text(canvas, "POSSESSION", x, y + 336 * u, 18 * u, "#9DB4BF")
        index = max(0, min(frame, self.clip.meta.n_frames - 1))
        share = dict(
            zip(
                ("home", "away"),
                self._shares[index] if len(self._shares) else (0.0, 0.0),
            )
        )
        if sum(share.values()):
            self._hud_text(
                canvas,
                f"{share['home']:.0%}   /   {share['away']:.0%}",
                x,
                y + 382 * u,
                30 * u,
                mono=True,
            )
            canvas.drawRect(
                skia.Rect.MakeXYWH(x, y + 403 * u, width, 7 * u),
                _paint(_colour(self.colours["away"])),
            )
            canvas.drawRect(
                skia.Rect.MakeXYWH(x, y + 403 * u, width * share["home"], 7 * u),
                _paint(_colour(self.colours["home"])),
            )
        else:
            self._hud_text(canvas, "—", x, y + 382 * u, 30 * u)
        passes = dict(
            zip(("home", "away"), self._passes[index] if len(self._passes) else (0, 0))
        )
        self._hud_text(canvas, "PASSES", x, y + 471 * u, 18 * u, "#9DB4BF")
        self._hud_text(
            canvas,
            f"{passes['home']}   /   {passes['away']}",
            x,
            y + 515 * u,
            30 * u,
            mono=True,
        )
        current = self._current(frame)
        home_space = current.get("home_space", float("nan"))
        away_space = current.get("away_space", float("nan"))
        self._hud_text(canvas, "SPACE (visible now)", x, y + 560 * u, 18 * u, "#9DB4BF")
        if np.isfinite(home_space):
            self._hud_text(
                canvas,
                f"{home_space:.0%} / {away_space:.0%}",
                x,
                y + 594 * u,
                26 * u,
                mono=True,
            )
            canvas.drawRect(
                skia.Rect.MakeXYWH(x, y + 609 * u, width, 6 * u),
                _paint(_colour("#2A3C44")),
            )
            canvas.drawRect(
                skia.Rect.MakeXYWH(x, y + 609 * u, width * home_space, 6 * u),
                _paint(_colour(self.control_colours["home"])),
            )
            canvas.drawRect(
                skia.Rect.MakeXYWH(
                    x + width * (1 - away_space), y + 609 * u, width * away_space, 6 * u
                ),
                _paint(_colour(self.control_colours["away"])),
            )
        else:
            self._hud_text(canvas, "—", x, y + 594 * u, 26 * u)
        self._control_legend(canvas, x, y + 632 * u, u)
        self._hud_text(
            canvas, "SHAPE (now): width x length", x, y + 668 * u, 16 * u, "#9DB4BF"
        )
        for i, role in enumerate(("home", "away")):
            w = current.get(f"{role}_width", float("nan"))
            length = current.get(f"{role}_length", float("nan"))
            n = current.get(f"{role}_n", float("nan"))
            text = f"{w:.0f} x {length:.0f} m  n={n:.0f}" if np.isfinite(w) else "—"
            self._hud_text(
                canvas,
                text,
                x,
                y + (699 + i * 29) * u,
                23 * u,
                self.colours[role],
                mono=True,
            )
        if opts.selected_track is None and (opts.team_lines or opts.ball_path):
            self._tactics_hud(canvas, frame, opts, x, y + 770 * u, u)
        if opts.selected_track is not None:
            track = self._summary["tracks"].get(str(opts.selected_track))
            if track is not None:
                speed, distance = self._kin.get(
                    (frame, opts.selected_track), (float("nan"), None)
                )
                if distance is None:
                    # The selected object may be absent this frame: retain accrued distance.
                    history = self._trails[opts.selected_track]
                    previous = np.searchsorted(history.frames, frame, side="right") - 1
                    distance = (
                        self._kin.get(
                            (int(history.frames[previous]), opts.selected_track), (0, 0)
                        )[1]
                        if previous >= 0
                        else 0
                    )
                speed = self._smooth.get((frame, opts.selected_track), float("nan"))
                speed_text = (
                    f"{speed * 3.6:.1f} km/h" if np.isfinite(speed) else "— km/h"
                )
                self._hud_text(
                    canvas,
                    f"TRACK {opts.selected_track} / {track['role']} (on screen)",
                    x,
                    y + 754 * u,
                    18 * u,
                )
                self._hud_text(canvas, speed_text, x, y + 792 * u, 26 * u, mono=True)
                self._hud_text(
                    canvas, f"{distance:.1f} m", x, y + 823 * u, 23 * u, mono=True
                )
                self._hud_text(
                    canvas,
                    f"{track['sprints']} sprints (clip)",
                    x,
                    y + 853 * u,
                    18 * u,
                    mono=True,
                )
        self._hud_text(
            canvas, self._label_note(opts), x, opts.height - 99 * u, 16 * u, "#9DB4BF"
        )
        self._hud_text(
            canvas,
            "faded rings = unobserved",
            x,
            opts.height - 64 * u,
            16 * u,
            "#728B98",
        )
        self._hud_text(
            canvas,
            "C control  D line  F lines  B ball  L labels",
            x,
            opts.height - 28 * u,
            14 * u,
            "#728B98",
        )

    def _label_note(self, opts):
        return (
            "labels: speed (km/h)"
            if opts.label_mode == "speed"
            else f"labels: {opts.label_mode}"
        )

    def _control_legend(self, canvas, x, y, u):
        for i, role in enumerate(("home", "away")):
            px = x + i * 130 * u
            canvas.drawRect(
                skia.Rect.MakeXYWH(px, y - 9 * u, 9 * u, 9 * u),
                _paint(_colour(self.control_colours[role])),
            )
            self._hud_text(canvas, role, px + 15 * u, y, 13 * u)

    def _status_text(self, frame):
        if not self.clip.meta.n_frames or self.clip.usable(frame):
            return "tracking replay"
        reason = next(
            (
                s.reason
                for s in self.clip.meta.segments
                if s.start_frame <= frame <= s.end_frame
            ),
            None,
        )
        return "no pitch mapping" if reason == "mapping" else "camera away"

    def _draw_compact_hud(self, canvas, frame, opts):
        u = min(opts.width / 1920, opts.height / 1080)
        y = opts.height - 65 * u
        tenths = round(max(0, frame) / self.clip.meta.fps * 10)
        minutes, remainder = divmod(tenths, 600)
        self._hud_text(
            canvas,
            f"{minutes:02d}:{remainder / 10:04.1f}",
            35 * u,
            y,
            34 * u,
            mono=True,
        )
        self._hud_text(
            canvas, self._status_text(frame), 35 * u, y + 30 * u, 18 * u, "#9DB4BF"
        )
        index = max(0, min(frame, self.clip.meta.n_frames - 1))
        shares = self._shares[index] if len(self._shares) else (0.0, 0.0)
        passes = self._passes[index] if len(self._passes) else (0, 0)
        x, w = opts.width * 0.3, opts.width * 0.4
        canvas.save()
        canvas.clipRect(skia.Rect.MakeLTRB(x, y - 45 * u, x + w, opts.height - 1))
        self._hud_text(
            canvas,
            f"{self.clip.meta.home.name} {shares[0]:.0%}  /  {shares[1]:.0%} {self.clip.meta.away.name}",
            x,
            y - 15 * u,
            23 * u,
            right=x + w,
        )
        canvas.drawRect(
            skia.Rect.MakeXYWH(x, y, w, 8 * u), _paint(_colour(self.colours["away"]))
        )
        if sum(shares):
            canvas.drawRect(
                skia.Rect.MakeXYWH(x, y, w * shares[0], 8 * u),
                _paint(_colour(self.colours["home"])),
            )
        if opts.control:
            current = self._current(frame)
            home, away = (
                current.get("home_space", float("nan")),
                current.get("away_space", float("nan")),
            )
            text = (
                f"SPACE (visible now) {home:.0%} / {away:.0%}"
                if np.isfinite(home)
                else "SPACE (visible now) —"
            )
            self._hud_text(canvas, text, x, y + 31 * u, 20 * u, right=x + w)
            canvas.drawRect(
                skia.Rect.MakeXYWH(x, y + 37 * u, w, 4 * u), _paint(_colour("#2A3C44"))
            )
            if np.isfinite(home):
                canvas.drawRect(
                    skia.Rect.MakeXYWH(x, y + 37 * u, w * home, 4 * u),
                    _paint(_colour(self.control_colours["home"])),
                )
                canvas.drawRect(
                    skia.Rect.MakeXYWH(x + w * (1 - away), y + 37 * u, w * away, 4 * u),
                    _paint(_colour(self.control_colours["away"])),
                )
            self._control_legend(canvas, x, y + 53 * u, u)
        canvas.restore()
        if self._summary["attack_directions"]["source"] == "inferred":
            self._hud_text(
                canvas, "direction inferred", 35 * u, y + 53 * u, 15 * u, "#FFCB69"
            )
        self._hud_text(
            canvas,
            f"PASSES  {passes[0]} / {passes[1]}",
            opts.width * 0.76,
            y,
            25 * u,
            mono=True,
        )
        self._hud_text(
            canvas,
            self._label_note(opts),
            opts.width * 0.76,
            y + 30 * u,
            16 * u,
            "#9DB4BF",
        )

    def track_at_px(
        self, frame: int, px: float, py: float, opts: RenderOptions
    ) -> int | None:
        unit = min(opts.width / 1920, opts.height / 1080)
        closest, best = None, max(8, 16 * unit)
        for row in self.clip.at(frame).itertuples(index=False):
            x, y = self.pitch_to_px(row.x, row.y, opts)
            distance = math.hypot(px - x, py - y)
            if distance <= best:
                closest, best = int(row.track_id), distance
        return closest
