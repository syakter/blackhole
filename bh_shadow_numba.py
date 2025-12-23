import math
import sys
import time

import numpy as np
import pygame
from numba import njit, prange


# ============================
# Numba helpers (no Python objs)
# ============================


@njit(cache=True)
def clamp01(x):
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x


@njit(cache=True)
def hsv_to_rgb_u8(h, s, v):
    # h in [0,1)
    h = h - math.floor(h)
    s = clamp01(s)
    v = clamp01(v)

    i = int(h * 6.0)
    f = (h * 6.0) - i
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    ii = i % 6

    if ii == 0:
        r, g, b = v, t, p
    elif ii == 1:
        r, g, b = q, v, p
    elif ii == 2:
        r, g, b = p, v, t
    elif ii == 3:
        r, g, b = p, q, v
    elif ii == 4:
        r, g, b = t, p, v
    else:
        r, g, b = v, p, q

    return np.uint8(r * 255.0), np.uint8(g * 255.0), np.uint8(b * 255.0)


@njit(cache=True)
def sample_background_rgb(phi_end, azimuth, ny, bg_contrast, bg_swirl):
    # Hue swirls with bending angle + azimuth
    h = (bg_swirl * phi_end / (2.0 * math.pi) + 0.25 * azimuth / (2.0 * math.pi)) % 1.0
    s = 0.85 - 0.25 * abs(ny)
    v = 0.75 + 0.25 * math.cos(2.0 * phi_end) - 0.15 * abs(ny)
    v = clamp01(v)
    # contrast-ish curve
    v = clamp01(v ** (1.0 / bg_contrast))
    return hsv_to_rgb_u8(h, s, v)


@njit(cache=True, fastmath=True)
def photon_trace_captured_and_phi_end(
    M, r0, beta, dphi, max_steps, r_escape, capture_eps
):
    """
    2D Schwarzschild null geodesic integration:
      d2u/dphi2 + u = 3 M u^2, where u=1/r.
    Returns (captured: 0/1, phi_end).
    """
    # Horizon guard
    if r0 <= 2.0 * M * (1.0 + 1e-6):
        return 1, 0.0

    f0 = 1.0 - (2.0 * M / r0)
    if f0 <= 0.0:
        return 1, 0.0

    sb = math.sin(beta)
    # impact parameter b
    b = (r0 * sb) / math.sqrt(f0)

    if abs(b) < 1e-12:
        return 1, 0.0

    u = 1.0 / r0

    # First integral to get initial v = du/dphi (inward => positive)
    r = r0
    rad = 1.0 - (1.0 - 2.0 * M / r) * (b * b) / (r * r)
    if rad < 0.0:
        return 0, 0.0
    v = (1.0 / abs(b)) * math.sqrt(rad)

    phi = 0.0
    r_h = 2.0 * M * (1.0 + capture_eps)

    for _ in range(max_steps):
        r = 1.0 / u

        # capture
        if r <= r_h:
            return 1, phi

        # escape (only when heading outward => v < 0, and sufficiently far)
        if r >= r_escape and v < 0.0:
            return 0, phi

        # RK4 on (u, v)
        # du/dphi = v
        # dv/dphi = 3 M u^2 - u
        k1u = dphi * v
        k1v = dphi * (3.0 * M * u * u - u)

        u2 = u + 0.5 * k1u
        v2 = v + 0.5 * k1v
        k2u = dphi * v2
        k2v = dphi * (3.0 * M * u2 * u2 - u2)

        u3 = u + 0.5 * k2u
        v3 = v + 0.5 * k2v
        k3u = dphi * v3
        k3v = dphi * (3.0 * M * u3 * u3 - u3)

        u4 = u + k3u
        v4 = v + k3v
        k4u = dphi * v4
        k4v = dphi * (3.0 * M * u4 * u4 - u4)

        u += (k1u + 2.0 * k2u + 2.0 * k3u + k4u) / 6.0
        v += (k1v + 2.0 * k2v + 2.0 * k3v + k4v) / 6.0
        phi += dphi

        if u <= 1e-12:
            return 0, phi

    # Out of steps: decide by last position
    r = 1.0 / u
    if r <= r_h:
        return 1, phi
    return 0, phi


@njit(cache=True, parallel=True, fastmath=True)
def render_frame_numba(
    out_img,  # uint8 (H,W,3)
    beta_map,  # float32 (H,W)
    az_map,  # float32 (H,W)
    ny_map,  # float32 (H,W)
    vignette,  # float32 (H,W)
    M,
    r_cam,
    yaw,
    dphi,
    max_steps,
    r_escape,
    capture_eps,
    bg_contrast,
    bg_swirl,
):
    H, W, _ = out_img.shape
    for y in prange(H):
        for x in range(W):
            beta = float(beta_map[y, x])
            az = float(az_map[y, x])
            ny = float(ny_map[y, x])

            captured, phi_end = photon_trace_captured_and_phi_end(
                M, r_cam, beta, dphi, max_steps, r_escape, capture_eps
            )

            if captured == 1:
                r = np.uint8(0)
                g = np.uint8(0)
                b = np.uint8(0)
            else:
                r, g, b = sample_background_rgb(
                    phi_end + yaw, az, ny, bg_contrast, bg_swirl
                )

            v = float(vignette[y, x])
            out_img[y, x, 0] = np.uint8(float(r) * v)
            out_img[y, x, 1] = np.uint8(float(g) * v)
            out_img[y, x, 2] = np.uint8(float(b) * v)


# ============================
# Python-side setup / UI
# ============================


def make_maps(W, H, fov_deg):
    """
    Precompute beta/az/ny maps and vignette for current resolution+FOV.
    """
    cx = (W - 1) * 0.5
    cy = (H - 1) * 0.5
    fov = math.radians(fov_deg)
    tan_half = math.tan(fov / 2.0)

    beta = np.zeros((H, W), dtype=np.float32)
    az = np.zeros((H, W), dtype=np.float32)
    ny = np.zeros((H, W), dtype=np.float32)
    vign = np.zeros((H, W), dtype=np.float32)

    for y in range(H):
        nny = (y - cy) / (cy if cy != 0 else 1.0)
        for x in range(W):
            nnx = (x - cx) / (cx if cx != 0 else 1.0)
            rho = math.sqrt(nnx * nnx + nny * nny)
            beta[y, x] = math.atan(min(rho * tan_half, 50.0))
            az[y, x] = math.atan2(nny, nnx)
            ny[y, x] = nny

    # vignette
    yy, xx = np.mgrid[0:H, 0:W]
    dx = (xx - cx) / (cx if cx != 0 else 1.0)
    dy = (yy - cy) / (cy if cy != 0 else 1.0)
    rr = np.sqrt(dx * dx + dy * dy)
    vign = np.clip(1.0 - 0.35 * (rr**1.6), 0.0, 1.0).astype(np.float32)

    return beta, az, ny, vign


def main():
    # --- Tuned defaults for realtime ---
    M = 1.0
    r_cam = 10.0
    fov_deg = 70.0

    # Integrator controls (trade speed vs sharpness)
    dphi = 0.02
    max_steps = 1600
    r_escape = 45.0
    capture_eps = 1e-3

    # Render controls
    internal_w = 220
    internal_h = 220
    window_scale = 4

    # Background look
    bg_contrast = 1.2
    bg_swirl = 0.35

    pygame.init()
    pygame.display.set_caption("Ray-traced BH Shadow (Numba JIT, Schwarzschild 2D)")
    screen = pygame.display.set_mode(
        (internal_w * window_scale, internal_h * window_scale)
    )
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Menlo", 16)

    yaw = 0.0

    # Precompute maps (recompute if res or FOV changes)
    beta_map, az_map, ny_map, vignette = make_maps(internal_w, internal_h, fov_deg)
    frame = np.zeros((internal_h, internal_w, 3), dtype=np.uint8)

    # "dirty render" so we only re-render when needed
    dirty = True

    # Trigger initial compilation early (first run cost)
    # (Render a tiny frame once)
    _tmp = np.zeros((4, 4, 3), dtype=np.uint8)
    _b, _a, _n, _v = make_maps(4, 4, 70.0)
    render_frame_numba(
        _tmp,
        _b,
        _a,
        _n,
        _v,
        M,
        r_cam,
        0.0,
        dphi,
        32,
        r_escape,
        capture_eps,
        bg_contrast,
        bg_swirl,
    )

    running = True
    while running:
        dt = clock.tick(60) / 1000.0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        keys = pygame.key.get_pressed()
        if keys[pygame.K_ESCAPE]:
            running = False

        changed = False

        # yaw
        if keys[pygame.K_LEFT]:
            yaw -= 0.9 * dt
            changed = True
        if keys[pygame.K_RIGHT]:
            yaw += 0.9 * dt
            changed = True

        # camera radius
        if keys[pygame.K_UP]:
            r_cam = max(2.05 * M, r_cam - 5.0 * dt)
            changed = True
        if keys[pygame.K_DOWN]:
            r_cam = min(80.0, r_cam + 5.0 * dt)
            changed = True

        # FOV
        if keys[pygame.K_LEFTBRACKET]:
            fov_deg = max(20.0, fov_deg - 40.0 * dt)
            changed = True
        if keys[pygame.K_RIGHTBRACKET]:
            fov_deg = min(120.0, fov_deg + 40.0 * dt)
            changed = True

        # quality (resolution)
        if keys[pygame.K_COMMA]:
            internal_w = max(120, internal_w - 2)
            internal_h = max(120, internal_h - 2)
            screen = pygame.display.set_mode(
                (internal_w * window_scale, internal_h * window_scale)
            )
            changed = True
        if keys[pygame.K_PERIOD]:
            internal_w = min(420, internal_w + 2)
            internal_h = min(420, internal_h + 2)
            screen = pygame.display.set_mode(
                (internal_w * window_scale, internal_h * window_scale)
            )
            changed = True

        # speed/quality knobs on the fly
        if keys[pygame.K_MINUS] or keys[pygame.K_KP_MINUS]:
            dphi = min(0.06, dphi + 0.02 * dt)
            changed = True
        if keys[pygame.K_EQUALS] or keys[pygame.K_KP_PLUS]:
            dphi = max(0.005, dphi - 0.02 * dt)
            changed = True

        if changed:
            dirty = True

        # Recompute maps if FOV or resolution changed
        # (We just do it when dirty and the shapes don't match)
        if dirty and (frame.shape[0] != internal_h or frame.shape[1] != internal_w):
            frame = np.zeros((internal_h, internal_w, 3), dtype=np.uint8)
            beta_map, az_map, ny_map, vignette = make_maps(
                internal_w, internal_h, fov_deg
            )
        elif dirty:
            # If only FOV changed, maps must be recomputed too (beta depends on FOV)
            # We detect it by just recomputing when FOV changes; simplest: always recompute on dirty.
            beta_map, az_map, ny_map, vignette = make_maps(
                internal_w, internal_h, fov_deg
            )

        render_ms = 0.0
        if dirty:
            t0 = time.time()
            render_frame_numba(
                frame,
                beta_map,
                az_map,
                ny_map,
                vignette,
                M,
                r_cam,
                yaw,
                dphi,
                max_steps,
                r_escape,
                capture_eps,
                bg_contrast,
                bg_swirl,
            )
            render_ms = (time.time() - t0) * 1000.0
            dirty = False

        # Blit
        surf = pygame.surfarray.make_surface(np.transpose(frame, (1, 0, 2)))
        surf = pygame.transform.smoothscale(
            surf, (internal_w * window_scale, internal_h * window_scale)
        )
        screen.blit(surf, (0, 0))

        hud = [
            f"r_cam={r_cam:.2f}M  fov={fov_deg:.1f}°  dphi={dphi:.3f}  max_steps={max_steps}",
            f"res={internal_w}x{internal_h}  render={render_ms:.0f} ms  (only re-renders on input)",
            "Controls: ← → yaw | ↑ ↓ radius | [ ] fov | , . res | -/+ step size | Esc quit",
        ]
        y0 = 8
        for line in hud:
            txt = font.render(line, True, (240, 240, 240))
            screen.blit(txt, (8, y0))
            y0 += 18

        pygame.display.flip()

    pygame.quit()
    sys.exit(0)


if __name__ == "__main__":
    main()
