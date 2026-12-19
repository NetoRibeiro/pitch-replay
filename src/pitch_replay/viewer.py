"""Resizable pygame display for the shared renderer."""

import os

from .playback import Playback
from .renderer import Renderer, RenderOptions
from .tracking import Clip


def run_viewer(
    clip: Clip, opts: RenderOptions | None = None, max_frames: int | None = None
) -> None:
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame

    opts = opts if opts is not None else RenderOptions()
    playback = Playback(clip.meta.n_frames, clip.meta.fps)
    renderer = Renderer(clip)
    pygame.display.init()
    try:
        screen = pygame.display.set_mode((opts.width, opts.height), pygame.RESIZABLE)
        pygame.display.set_caption("pitch-replay")
        clock = pygame.time.Clock()
        drawn = 0
        running = True
        while running and (max_frames is None or drawn < max_frames):
            dt = clock.tick(60) / 1000
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.VIDEORESIZE:
                    screen = pygame.display.set_mode(
                        (max(1, event.w), max(1, event.h)), pygame.RESIZABLE
                    )
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    opts.selected_track = renderer.track_at_px(
                        playback.frame, *event.pos, opts
                    )
                elif event.type == pygame.KEYDOWN:
                    key = event.key
                    if key == pygame.K_ESCAPE:
                        running = False
                    elif key == pygame.K_SPACE:
                        playback.toggle_pause()
                    elif key in (pygame.K_LEFT, pygame.K_RIGHT):
                        playback.seek(-5 if key == pygame.K_LEFT else 5)
                    elif key == pygame.K_UP:
                        playback.faster()
                    elif key == pygame.K_DOWN:
                        playback.slower()
                    elif key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
                        playback.set_speed(
                            {
                                pygame.K_1: 0.5,
                                pygame.K_2: 1,
                                pygame.K_3: 2,
                                pygame.K_4: 4,
                            }[key]
                        )
                    elif key == pygame.K_r:
                        playback.restart()
                    elif key == pygame.K_l:
                        states = ("id", "speed", "off")
                        opts.labels = states[(states.index(opts.label_mode) + 1) % 3]
                    elif key == pygame.K_c:
                        opts.control = not opts.control
                    elif key == pygame.K_d:
                        opts.lines = not opts.lines
                    elif key == pygame.K_f:
                        opts.team_lines = not opts.team_lines
                    elif key == pygame.K_b:
                        opts.ball_path = not opts.ball_path
                    elif key == pygame.K_t:
                        opts.trails = not opts.trails
                    elif key == pygame.K_h:
                        states = (None, "home", "away")
                        opts.heatmap = states[
                            (states.index(opts.heatmap) + 1) % len(states)
                        ]
                    elif key == pygame.K_s:
                        opts.shape = not opts.shape
                    elif key == pygame.K_i:
                        opts.hud = not opts.hud
            if not running:
                break
            opts.width, opts.height = screen.get_size()
            opts.playback_speed = playback.speed
            rgb = renderer.frame_image(playback.frame, opts)
            screen.blit(
                pygame.image.frombuffer(rgb, (opts.width, opts.height), "RGB"), (0, 0)
            )
            pygame.display.flip()
            drawn += 1
            playback.tick(dt)
    finally:
        pygame.display.quit()
