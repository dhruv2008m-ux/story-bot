"""
kids3d.py - soft 3D-look baby animals that move their hands and legs (drawn in code, no AI images).
Animals: bunny, bear, kitten, puppy, duckling.  Backgrounds: meadow, forest, farm, pond, beach, night.
"""
import math, random, wave
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

L = np.array([-0.45, -0.6, 0.66]); L = L / np.linalg.norm(L)
HV = L + np.array([0, 0, 1.0]); HV = HV / np.linalg.norm(HV)

ANIMAL_NAMES = ["bunny", "bear", "kitten", "puppy", "duckling"]
BACKGROUNDS = ["meadow", "forest", "farm", "pond", "beach", "night"]
ACTIONS = ["idle", "wave", "clap", "jump", "walk", "run", "dance", "sleep", "cry", "laugh",
           "eat", "point", "sad", "surprised"]


# ------------------------------------------------------------------ 3D-look primitives
def sphere(cv, cx, cy, rx, ry, col, ang=0.0, spec=0.28, amb=0.60, alpha=1.0):
    H, W, _ = cv.shape
    m = max(rx, ry) * 1.05 + 3
    x0, x1 = int(max(0, cx - m)), int(min(W, cx + m))
    y0, y1 = int(max(0, cy - m)), int(min(H, cy + m))
    if x1 <= x0 or y1 <= y0:
        return
    ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx, dy = xs - cx, ys - cy
    c, s = math.cos(ang), math.sin(ang)
    u = (dx * c + dy * s) / rx
    v = (-dx * s + dy * c) / ry
    r2 = u * u + v * v
    r = np.sqrt(r2)
    a = np.clip((1 - r) * min(rx, ry) + 0.5, 0, 1) * alpha
    nz = np.sqrt(np.clip(1 - r2, 0, 1))
    nx = u * c - v * s
    ny = u * s + v * c
    nl = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    nx /= nl; ny /= nl; nz = nz / nl
    diff = np.clip(nx * L[0] + ny * L[1] + nz * L[2], 0, 1)
    shade = amb + (1.12 - amb) * diff + 0.10 * np.clip(ny, 0, 1)
    sp = spec * np.clip(nx * HV[0] + ny * HV[1] + nz * HV[2], 0, 1) ** 26
    col = np.array(col, np.float32)
    rgb = np.clip(col[None, None, :] * shade[..., None] + 255 * sp[..., None], 0, 255)
    reg = cv[y0:y1, x0:x1, :]
    cv[y0:y1, x0:x1, :] = reg * (1 - a[..., None]) + rgb * a[..., None]


def capsule(cv, p0, p1, r0, r1, col, **k):
    d = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    n = int(d / max(1.0, min(r0, r1) * 0.10)) + 1
    for i in range(n + 1):
        t = i / n
        r = r0 + (r1 - r0) * t
        sphere(cv, p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t, r, r, col, **k)


def shadow(cv, cx, cy, rx, ry, strength=0.30):
    H, W, _ = cv.shape
    x0, x1 = int(max(0, cx - rx - 2)), int(min(W, cx + rx + 2))
    y0, y1 = int(max(0, cy - ry - 2)), int(min(H, cy + ry + 2))
    if x1 <= x0 or y1 <= y0:
        return
    ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    r2 = ((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2
    m = np.clip(1 - r2, 0, 1) ** 0.6 * strength
    cv[y0:y1, x0:x1, :] *= (1 - m[..., None])


def vgrad(cv, y0, y1, c0, c1):
    y0, y1 = int(y0), int(y1)
    if y1 <= y0:
        return
    t = np.linspace(0, 1, y1 - y0, dtype=np.float32)[:, None, None]
    cv[y0:y1] = np.array(c0, np.float32) * (1 - t) + np.array(c1, np.float32) * t


def poly(cv, pts, col, shade=0.12):
    H, W, _ = cv.shape
    m = Image.new("L", (W, H), 0)
    ImageDraw.Draw(m).polygon(pts, fill=255)
    a = (np.asarray(m, np.float32) / 255)[..., None]
    ys = np.linspace(1.0, 1 - shade, H, dtype=np.float32)[:, None, None]
    cv[:] = cv * (1 - a) + np.array(col, np.float32) * ys * a


# ------------------------------------------------------------------ backgrounds
_bg_cache = {}


def cloud(cv, x, y, u):
    for dx, dy, rx, ry in [(0, 0, 56, 36), (50, -14, 44, 34), (-50, -6, 38, 28), (96, 4, 36, 26)]:
        sphere(cv, x + dx * u, y + dy * u, rx * u, ry * u, (255, 255, 255), amb=0.78, spec=0.05)


def sky(cv, W, H, u, top=(150, 210, 250), bot=(235, 247, 255)):
    vgrad(cv, 0, H, top, bot)
    sphere(cv, 0.84 * W, 0.14 * H, 50 * u, 50 * u, (255, 225, 110), amb=0.9, spec=0.1)
    cloud(cv, 0.18 * W, 0.16 * H, u); cloud(cv, 0.52 * W, 0.10 * H, 0.8 * u)


def hills(cv, W, H, g1=(120, 200, 110), g2=(100, 185, 100), ground=(132, 208, 116)):
    sphere(cv, 0.15 * W, 0.90 * H, 0.50 * W, 0.28 * H, g1)
    sphere(cv, 0.85 * W, 0.92 * H, 0.46 * W, 0.26 * H, g2)
    vgrad(cv, 0.80 * H, H, ground, tuple(min(255, c + 18) for c in ground))
    sphere(cv, 0.5 * W, 1.18 * H, 0.95 * W, 0.34 * H, tuple(min(255, c + 8) for c in ground), amb=0.72)


def flowers(cv, W, H, u, seed, n=9):
    rr = random.Random(seed)
    cols = [(255, 120, 150), (255, 205, 60), (255, 255, 255), (190, 120, 255), (255, 150, 80)]
    for _ in range(n):
        x = rr.uniform(0.03, 0.97) * W
        y = rr.uniform(0.84, 0.97) * H
        capsule(cv, (x, y + 28 * u), (x, y), 2 * u, 2 * u, (70, 150, 70))
        sphere(cv, x, y, 12 * u, 12 * u, rr.choice(cols)); sphere(cv, x, y, 4.5 * u, 4.5 * u, (255, 220, 80))


def tree(cv, x, gy, u, crown=(60, 140, 80), h=200):
    capsule(cv, (x, gy), (x, gy - h * 0.55 * u), 12 * u, 9 * u, (140, 98, 64))
    for dx, dy, r in [(0, -h, 70), (-48, -h * 0.82, 55), (48, -h * 0.82, 55), (0, -h * 0.7, 62)]:
        sphere(cv, x + dx * u, gy + dy * u, r * u, r * u, crown)


def make_background(kind, W, H):
    key = (kind, W, H)
    if key in _bg_cache:
        return _bg_cache[key].copy()
    u = H / 720.0
    cv = np.zeros((H, W, 3), np.float32)
    if kind == "meadow":
        sky(cv, W, H, u); hills(cv, W, H); flowers(cv, W, H, u, 1)
    elif kind == "forest":
        vgrad(cv, 0, H, (140, 205, 170), (214, 240, 205))
        for x in (0.08, 0.30, 0.58, 0.80):
            tree(cv, x * W, 0.74 * H, 0.8 * u, (96, 170, 118), 220)
        hills(cv, W, H, (92, 170, 100), (84, 160, 96), (110, 190, 108))
        tree(cv, 0.05 * W, 0.95 * H, 1.1 * u, (52, 132, 76), 260); tree(cv, 0.95 * W, 0.95 * H, 1.1 * u, (52, 132, 76), 260)
        for x, y in [(0.25, 0.92), (0.72, 0.94)]:
            capsule(cv, (x * W, y * H), (x * W, (y - 0.04) * H), 9 * u, 8 * u, (250, 240, 225))
            sphere(cv, x * W, (y - 0.05) * H, 26 * u, 18 * u, (230, 70, 70))
            for dx in (-10, 8): sphere(cv, x * W + dx * u, (y - 0.06) * H, 4 * u, 4 * u, (255, 255, 255), amb=1.0, spec=0)
        flowers(cv, W, H, u, 2, 6)
    elif kind == "farm":
        sky(cv, W, H, u); hills(cv, W, H)
        bx0, bx1, by0, by1 = 0.07 * W, 0.31 * W, 0.46 * H, 0.80 * H
        poly(cv, [(bx0, by1), (bx0, by0), (bx1, by0), (bx1, by1)], (205, 62, 56))
        poly(cv, [(bx0 - 14 * u, by0 + 4), ((bx0 + bx1) / 2, by0 - 90 * u), (bx1 + 14 * u, by0 + 4)], (150, 52, 52))
        poly(cv, [(bx0 + 0.07 * W, by1), (bx0 + 0.07 * W, by0 + 90 * u), (bx0 + 0.17 * W, by0 + 90 * u), (bx0 + 0.17 * W, by1)], (245, 238, 228))
        for x in np.linspace(0.58, 0.97, 6):
            capsule(cv, (x * W, 0.84 * H), (x * W, 0.70 * H), 6 * u, 6 * u, (235, 220, 190))
        for y in (0.74, 0.80):
            capsule(cv, (0.57 * W, y * H), (0.98 * W, y * H), 5 * u, 5 * u, (235, 220, 190))
        sphere(cv, 0.45 * W, 0.80 * H, 46 * u, 34 * u, (240, 200, 90)); flowers(cv, W, H, u, 3, 6)
    elif kind == "pond":
        sky(cv, W, H, u); hills(cv, W, H)
        sphere(cv, 0.5 * W, 0.79 * H, 0.40 * W, 0.075 * H, (84, 160, 225), amb=0.78)
        sphere(cv, 0.5 * W, 0.785 * H, 0.35 * W, 0.05 * H, (120, 195, 245), amb=0.9, spec=0.1)
        for x, y in [(0.35, 0.80), (0.62, 0.78), (0.5, 0.82)]:
            sphere(cv, x * W, y * H, 36 * u, 10 * u, (96, 190, 110)); sphere(cv, (x + 0.01) * W, (y - 0.01) * H, 8 * u, 5 * u, (255, 170, 200))
        for x in (0.1, 0.13, 0.9):
            capsule(cv, (x * W, 0.88 * H), (x * W, 0.62 * H), 5 * u, 4 * u, (90, 150, 80)); sphere(cv, x * W, 0.61 * H, 9 * u, 24 * u, (140, 95, 60))
        flowers(cv, W, H, u, 4, 5)
    elif kind == "beach":
        sky(cv, W, H, u, (140, 205, 250), (230, 246, 255))
        vgrad(cv, 0.50 * H, 0.70 * H, (70, 165, 230), (125, 205, 242))
        for x in np.linspace(0.05, 0.95, 7):
            sphere(cv, x * W, 0.70 * H, 70 * u, 9 * u, (255, 255, 255), amb=0.85, spec=0.05, alpha=0.9)
        vgrad(cv, 0.70 * H, H, (250, 226, 164), (238, 202, 140))
        sphere(cv, 0.5 * W, 1.15 * H, 0.9 * W, 0.34 * H, (252, 232, 176), amb=0.72)
        capsule(cv, (0.90 * W, 0.82 * H), (0.88 * W, 0.40 * H), 15 * u, 10 * u, (150, 106, 68))
        for ang, c in [(-0.5, 0), (0.5, 0), (-1.2, 0), (1.2, 0), (0, 0)]:
            sphere(cv, 0.88 * W + math.sin(ang) * 70 * u, 0.40 * H - abs(math.cos(ang)) * 10 * u, 70 * u, 18 * u, (70, 170, 90), ang=ang * 0.6)
        for x, y in [(0.2, 0.92), (0.7, 0.95)]:
            sphere(cv, x * W, y * H, 16 * u, 12 * u, (255, 190, 200)); sphere(cv, (x + 0.03) * W, (y + 0.01) * H, 12 * u, 9 * u, (255, 140, 110))
    else:  # night
        vgrad(cv, 0, H, (24, 28, 80), (80, 66, 140))
        rr = random.Random(5)
        for _ in range(46):
            sphere(cv, rr.uniform(0, W), rr.uniform(0, 0.55 * H), 2.6 * u, 2.6 * u, (255, 255, 225), amb=1.0, spec=0)
        sphere(cv, 0.80 * W, 0.20 * H, 74 * u, 74 * u, (250, 244, 205), amb=0.85, spec=0.1)
        for dx, dy, r in [(-20, -10, 12), (16, 14, 9), (-4, 24, 7)]:
            sphere(cv, 0.80 * W + dx * u, 0.20 * H + dy * u, r * u, r * u, (225, 218, 175), amb=0.9, spec=0)
        hills(cv, W, H, (58, 56, 120), (50, 52, 112), (66, 100, 104))
        for _ in range(9):
            sphere(cv, rr.uniform(0.05, 0.95) * W, rr.uniform(0.62, 0.9) * H, 5 * u, 5 * u, (255, 245, 140), amb=1.0, spec=0)
    _bg_cache[key] = cv
    return cv.copy()


# ------------------------------------------------------------------ animals
ANIMALS = {
    "bunny": dict(fur=(246, 238, 232), belly=(255, 250, 246), sole=(255, 170, 185), ear="long", ear_in=(255, 170, 185),
                  nose=(255, 120, 150), mouth_y=-212),
    "bear": dict(fur=(196, 140, 92), belly=(240, 206, 160), sole=(230, 170, 140), ear="round", ear_in=(232, 176, 136),
                 nose=(70, 45, 40), muzzle=(240, 206, 160), mouth_y=-205),
    "kitten": dict(fur=(246, 174, 100), belly=(255, 236, 210), sole=(255, 170, 185), ear="point", ear_in=(255, 170, 185),
                   nose=(255, 130, 150), whisk=True, tail="curl", mouth_y=-212),
    "puppy": dict(fur=(226, 188, 140), belly=(252, 238, 218), sole=(120, 90, 70), ear="floppy", ear_col=(170, 118, 76),
                  nose=(60, 45, 45), muzzle=(252, 238, 218), tail="wag", mouth_y=-204),
    "duckling": dict(fur=(255, 224, 92), belly=(255, 241, 160), sole=(255, 150, 40), ear="tuft", beak=(255, 152, 40),
                     feet=(255, 150, 40)),
}
_fonts = {}


def get_font(size, bold=True):
    key = (size, bold)
    if key not in _fonts:
        for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
                  "/Library/Fonts/Arial Bold.ttf", "C:/Windows/Fonts/arialbd.ttf"]:
            try:
                _fonts[key] = ImageFont.truetype(p, size)
                break
            except Exception:
                pass
        else:
            _fonts[key] = ImageFont.load_default(size=size)
    return _fonts[key]


def base_pose():
    return dict(Lh=(-104, -120), Rh=(104, -120), Lf=(-46, -22), Rf=(46, -22), lift=0, bob=0, ear=0.0,
                mouth="smile", eyes="open", tear=False, zzz=False, tail=0.0, hands_front=False)


def pose_for(action, t, talking=False):
    p = base_pose()
    sn = lambda hz: math.sin(2 * math.pi * hz * t)
    p["bob"] = 3 * sn(0.7)
    if action == "wave":
        p["Rh"] = (116 + 14 * sn(2.2), -332 + 8 * math.cos(2 * math.pi * 2.2 * t)); p["mouth"] = "open"; p["ear"] = 0.05 * sn(1.1)
    elif action == "clap":
        k = 0.5 + 0.5 * sn(2.0)
        p["Lh"] = (-(22 + 40 * k), -168); p["Rh"] = (22 + 40 * k, -168); p["mouth"] = "open"; p["bob"] = -5 * abs(sn(2.0))
    elif action == "jump":
        ph = abs(math.sin(math.pi * 1.3 * t))
        p["lift"] = -78 * ph; p["Lh"] = (-120 + 8 * sn(3), -330); p["Rh"] = (120 - 8 * sn(3), -330)
        p["Lf"] = (-40, -18); p["Rf"] = (40, -18); p["ear"] = 0.25 * ph; p["mouth"] = "open"
    elif action in ("walk", "run"):
        hz = 1.2 if action == "walk" else 2.0
        s = math.sin(2 * math.pi * hz * t)
        p["Lf"] = (-46, -22 - 44 * max(0, s)); p["Rf"] = (46, -22 - 44 * max(0, -s))
        p["Lh"] = (-104, -120 - 26 * s); p["Rh"] = (104, -120 + 26 * s)
        p["bob"] = -6 * abs(s); p["ear"] = 0.07 * s; p["tail"] = s
    elif action == "dance":
        s = math.sin(2 * math.pi * 1.6 * t)
        p["bob"] = -12 * abs(s); p["Lh"] = (-112, -300 + 44 * s); p["Rh"] = (112, -300 - 44 * s)
        p["Lf"] = (-46, -22 - 30 * max(0, s)); p["Rf"] = (46, -22 - 30 * max(0, -s)); p["ear"] = 0.2 * s
        p["mouth"] = "open"; p["tail"] = s
    elif action == "sleep":
        p["eyes"] = "closed"; p["mouth"] = "o"; p["Lh"] = (-34, -118); p["Rh"] = (34, -118); p["ear"] = -0.18
        p["bob"] = 4 * sn(0.4); p["zzz"] = True
    elif action == "cry":
        p["mouth"] = "sad"; p["tear"] = True; p["Lh"] = (-70, -215); p["Rh"] = (70, -215); p["hands_front"] = True
        p["ear"] = -0.3; p["bob"] = 3 * sn(2.0)
    elif action == "laugh":
        s = abs(math.sin(2 * math.pi * 1.5 * t))
        p["eyes"] = "happy"; p["mouth"] = "open"; p["Lh"] = (-44, -120); p["Rh"] = (44, -120); p["bob"] = -10 * s; p["ear"] = 0.1 * s
    elif action == "eat":
        k = 0.5 + 0.5 * sn(1.0)
        p["Rh"] = (104 - 84 * k, -120 - 98 * k); p["hands_front"] = True; p["mouth"] = "open" if k > 0.6 else "smile"
    elif action == "point":
        p["Rh"] = (158, -222); p["mouth"] = "smile"; p["ear"] = 0.05
    elif action == "sad":
        p["mouth"] = "sad"; p["ear"] = -0.32; p["bob"] = 3 * sn(0.4); p["Lh"] = (-96, -108); p["Rh"] = (96, -108)
    elif action == "surprised":
        p["eyes"] = "wide"; p["mouth"] = "o"; p["Lh"] = (-86, -232); p["Rh"] = (86, -232); p["lift"] = -10 * abs(sn(1.5)); p["ear"] = 0.3
        p["hands_front"] = True
    else:  # idle
        p["Lh"] = (-104 + 3 * sn(0.7), -120); p["Rh"] = (104 - 3 * sn(0.7), -120); p["tail"] = sn(0.8) * 0.5
    if talking and p["mouth"] in ("smile", "open"):
        p["mouth"] = "open" if math.sin(2 * math.pi * 5.5 * t) > -0.1 else "smile"
    return p


def draw_animal(cv, kind, gx, gy, s, pose):
    A = ANIMALS[kind]
    fur = A["fur"]
    lift, bob = pose["lift"], pose["bob"]
    PU = lambda x, y: (gx + x * s, gy + (y + lift + bob) * s)      # upper body
    PL = lambda x, y: (gx + x * s, gy + (y + lift) * s)           # legs
    shadow(cv, gx, gy + 4 * s, 100 * s * (1 - abs(lift) / 220), 16 * s, 0.32)
    et = pose["ear"]
    # tail
    if A.get("tail") == "curl":
        capsule(cv, PL(60, -70), PL(124, -118), 11 * s, 9 * s, fur); capsule(cv, PL(124, -118), PL(134 + 6 * pose["tail"], -196), 9 * s, 8 * s, fur)
    if A.get("tail") == "wag":
        capsule(cv, PL(60, -72), PL(116 + 22 * pose["tail"], -126), 12 * s, 9 * s, A["ear_col"])
    # ears
    for sx in (-1, 1):
        if A["ear"] == "long":
            ex, ey = PU(sx * 48, -352); ang = sx * (0.18 + et)
            sphere(cv, ex, ey, 26 * s, 84 * s, fur, ang=ang); sphere(cv, ex, ey + 6 * s, 14 * s, 62 * s, A["ear_in"], ang=ang, spec=0.1)
        elif A["ear"] == "round":
            ex, ey = PU(sx * 70, -318 - et * 30)
            sphere(cv, ex, ey, 34 * s, 34 * s, fur); sphere(cv, ex, ey, 19 * s, 19 * s, A["ear_in"], spec=0.1)
        elif A["ear"] == "point":
            ex, ey = PU(sx * 62, -330 - et * 20); ang = sx * (0.42 + et * 0.5)
            sphere(cv, ex, ey, 28 * s, 44 * s, fur, ang=ang); sphere(cv, ex, ey + 6 * s, 15 * s, 28 * s, A["ear_in"], ang=ang, spec=0.1)
        elif A["ear"] == "floppy":
            ex, ey = PU(sx * 100, -236 + 40 * (-et)); ang = -sx * (0.22 + et * 0.4)
            sphere(cv, ex, ey, 30 * s, 64 * s, A["ear_col"], ang=ang)
    if A["ear"] == "tuft":
        sphere(cv, *PU(0, -344), 11 * s, 22 * s, fur)
    # legs / feet
    for sx, (fx, fy) in ((-1, pose["Lf"]), (1, pose["Rf"])):
        capsule(cv, PL(sx * 34, -50), PL(fx, fy - 14), 24 * s, 22 * s, fur)
        if kind == "duckling":
            sphere(cv, *PL(fx + sx * 8, fy + 2), 52 * s, 17 * s, A["feet"])
        else:
            sphere(cv, *PL(fx + sx * 6, fy), 44 * s, 24 * s, fur)
            sphere(cv, *PL(fx + sx * 6, fy - 3), 26 * s, 12 * s, A["sole"], spec=0.1)
    # body
    sphere(cv, *PU(0, -125), 80 * s, 96 * s, fur)
    sphere(cv, *PU(0, -112), 52 * s, 64 * s, A["belly"], amb=0.8)

    def arms():
        for sx, (hx, hy) in ((-1, pose["Lh"]), (1, pose["Rh"])):
            capsule(cv, PU(sx * 66, -175), PU(hx, hy), 21 * s, 18 * s, fur)
            sphere(cv, *PU(hx, hy), 24 * s, 24 * s, fur)

    if not pose["hands_front"]:
        arms()
    # head
    sphere(cv, *PU(0, -252), 98 * s, 88 * s, fur)
    if A.get("muzzle"):
        sphere(cv, *PU(0, -222), 48 * s, 36 * s, A["muzzle"], amb=0.78)
    ev = pose["eyes"]
    for sx in (-1, 1):
        if ev in ("open", "wide"):
            k = 1.25 if ev == "wide" else 1.0
            sphere(cv, *PU(sx * 36, -250), 15 * s * k, 20 * s * k, (30, 24, 36), spec=0.9, amb=0.5)
            sphere(cv, *PU(sx * 36 - 5, -259), 5 * s * k, 6 * s * k, (255, 255, 255), amb=1.0, spec=0)
    if kind == "duckling":
        op = 9 if pose["mouth"] in ("open", "o") else 0
        sphere(cv, *PU(0, -228), 38 * s, 15 * s, A["beak"])
        sphere(cv, *PU(0, -214 + op), 30 * s, 12 * s, (240, 125, 30))
    else:
        ny = -238 if A.get("muzzle") else -228
        nw = 15 if A.get("muzzle") else 11
        sphere(cv, *PU(0, ny), nw * s, 0.75 * nw * s, A["nose"], spec=0.5)
    if pose["hands_front"]:
        arms()
    # --- 2D face details on a local crop
    x0, x1 = int(max(0, gx - 260 * s)), int(min(cv.shape[1], gx + 260 * s))
    y0, y1 = int(max(0, gy - 540 * s)), int(min(cv.shape[0], gy + 20 * s))
    img = Image.fromarray(np.clip(cv[y0:y1, x0:x1], 0, 255).astype(np.uint8)).convert("RGBA")
    PX = lambda x, y: (gx + x * s - x0, gy + (y + lift + bob) * s - y0)
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
    for sx in (-1, 1):
        x, y = PX(sx * 66, -222)
        d.ellipse([x - 26 * s, y - 17 * s, x + 26 * s, y + 17 * s], fill=(255, 140, 160, 110))
    ov = ov.filter(ImageFilter.GaussianBlur(max(1, 5 * s)))
    img = Image.alpha_composite(img, ov); d = ImageDraw.Draw(img)
    for sx in (-1, 1):
        x, y = PX(sx * 36, -250)
        if ev == "closed":
            d.arc([x - 16 * s, y - 10 * s, x + 16 * s, y + 12 * s], 20, 160, fill=(60, 40, 50), width=max(2, int(4 * s)))
        elif ev == "happy":
            d.arc([x - 16 * s, y - 8 * s, x + 16 * s, y + 18 * s], 200, 340, fill=(60, 40, 50), width=max(2, int(4 * s)))
    if kind != "duckling":
        mx, my = PX(0, A["mouth_y"])
        m = pose["mouth"]
        w2 = max(2, int(4 * s))
        if A.get("muzzle"):
            d.line([mx, my - 16 * s, mx, my - 2 * s], fill=(90, 50, 55), width=w2)
        else:
            d.line([mx, my - 8 * s, mx, my], fill=(190, 90, 110), width=max(2, int(3 * s)))
        if m == "open":
            d.pieslice([mx - 24 * s, my - 14 * s, mx + 24 * s, my + 34 * s], 0, 180, fill=(150, 45, 70))
            d.pieslice([mx - 14 * s, my + 8 * s, mx + 14 * s, my + 32 * s], 0, 180, fill=(245, 125, 135))
            if kind == "bunny":
                d.rounded_rectangle([mx - 12 * s, my - 2 * s, mx + 12 * s, my + 11 * s], radius=int(4 * s), fill=(255, 255, 255))
        elif m == "o":
            d.ellipse([mx - 9 * s, my - 2 * s, mx + 9 * s, my + 20 * s], fill=(140, 40, 62))
        elif m == "sad":
            d.arc([mx - 20 * s, my + 4 * s, mx + 20 * s, my + 30 * s], 200, 340, fill=(120, 60, 75), width=w2)
        else:
            d.arc([mx - 22 * s, my - 18 * s, mx + 22 * s, my + 14 * s], 15, 165, fill=(150, 60, 80), width=w2)
        if A.get("whisk"):
            for sx in (-1, 1):
                for dy in (-4, 8):
                    d.line([PX(sx * 40, A["mouth_y"] + dy), PX(sx * 96, A["mouth_y"] + dy - 10 + 20 * (dy > 0))], fill=(120, 80, 70), width=max(1, int(2 * s)))
    if pose["tear"]:
        for sx, off in ((-1, 0.0), (1, 0.5)):
            for k in range(2):
                ph = (pose.get("_t", 0) * 0.9 + off + k * 0.5) % 1.0
                x, y = PX(sx * 40, -228 + 70 * ph)
                d.ellipse([x - 6 * s, y - 9 * s, x + 6 * s, y + 9 * s], fill=(120, 190, 255, int(230 * (1 - ph))))
    if pose["zzz"]:
        ph = (pose.get("_t", 0) * 0.5) % 1.0
        for k, (txt, sz) in enumerate((("Z", 34), ("z", 26), ("z", 20))):
            x, y = PX(96 + k * 26, -330 - k * 30 - 30 * ph)
            d.text((x, y), txt, fill=(255, 255, 255, 230), font=get_font(int(sz * s)), stroke_width=2, stroke_fill=(70, 60, 120, 255))
    cv[y0:y1, x0:x1] = np.asarray(img.convert("RGB"), np.float32)


# ------------------------------------------------------------------ frames, captions, thumbnail
def wrap_text(text, font, maxw):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if font.getlength(t) <= maxw or not cur:
            cur = t
        else:
            lines.append(cur); cur = w
    if cur:
        lines.append(cur)
    return lines


def add_caption(img, text, W, H, size=None):
    size = size or int(min(W, H) * 0.058)
    f = get_font(size)
    lines = wrap_text(text, f, W * 0.86)
    lh = int(size * 1.25)
    boxh = lh * len(lines) + int(size * 0.5)
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
    y0 = H - boxh - int(H * 0.03)
    d.rounded_rectangle([W * 0.05, y0, W * 0.95, y0 + boxh], radius=int(size * 0.6), fill=(30, 20, 60, 120))
    for i, ln in enumerate(lines):
        tw = f.getlength(ln)
        d.text(((W - tw) / 2, y0 + int(size * 0.25) + i * lh), ln, fill=(255, 255, 255, 255), font=f, stroke_width=max(2, size // 12), stroke_fill=(60, 30, 90, 255))
    return Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")


def layout(n, W, H):
    s = min(0.58 * H / 470.0, 0.92 * W / (n * 250.0))
    xs = [W * (i + 1) / (n + 1) for i in range(n)]
    return s, xs, H * 0.80


def render_frame(bg, chars, t, W, H, caption=None):
    """chars: [{'animal','action','talking','phase'}]"""
    cv = bg.copy()
    n = len(chars)
    s, xs, gy = layout(n, W, H)
    for x, c in zip(xs, chars):
        tt = t + c.get("phase", 0.0)
        pose = pose_for(c["action"], tt, c.get("talking", False)); pose["_t"] = tt
        draw_animal(cv, c["animal"], x, gy, s, pose)
    img = Image.fromarray(np.clip(cv, 0, 255).astype(np.uint8))
    if caption:
        img = add_caption(img, caption, W, H)
    return np.asarray(img)


def make_thumbnail(title, animals, bgname, path, W=1280, H=720):
    bg = make_background(bgname, W, H)
    chars = [dict(animal=a, action="jump", phase=0.35 + 0.2 * i) for i, a in enumerate(animals[:3])]
    frame = render_frame(bg, chars, 0.4, W, H)
    img = Image.fromarray(frame).convert("RGBA")
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
    f = get_font(int(H * 0.11))
    lines = wrap_text(title, f, W * 0.9)[:3]
    y = int(H * 0.03)
    for ln in lines:
        tw = f.getlength(ln)
        d.text(((W - tw) / 2, y), ln, fill=(255, 235, 80, 255), font=f, stroke_width=int(H * 0.012), stroke_fill=(110, 30, 120, 255))
        y += int(H * 0.125)
    Image.alpha_composite(img, ov).convert("RGB").save(path, quality=92)


# ------------------------------------------------------------------ background tune (made in code)
def make_tune(path, duration, mood="happy", seed=1, sr=44100):
    rr = random.Random(seed)
    bpm = 108 if mood == "happy" else 66
    beat = 60.0 / bpm
    out = np.zeros(int((duration + 2) * sr), np.float32)
    penta = [0, 2, 4, 7, 9, 12, 14]
    root = 261.63 * (1 if mood == "happy" else 0.5)
    chords = [(0, 4, 7), (5, 9, 12), (7, 11, 14), (0, 4, 7)]
    motif = [rr.choice(penta) for _ in range(8)]

    def note(freq, t0, dur, amp, decay=4.0):
        i0 = int(t0 * sr)
        n = int(min(dur, 2.0) * sr)
        if i0 + n > len(out) or n <= 0:
            return
        t = np.arange(n, dtype=np.float32) / sr
        env = np.exp(-decay * t) * np.minimum(1, t / 0.008)
        w = np.sin(2 * np.pi * freq * t) + 0.35 * np.sin(2 * np.pi * 2 * freq * t) + 0.12 * np.sin(2 * np.pi * 3 * freq * t)
        out[i0:i0 + n] += amp * env * w

    bar = 0
    t = 0.0
    while t < duration:
        ch = chords[bar % 4]
        for k, semi in enumerate(ch):
            note(root * 0.5 * 2 ** (semi / 12), t + k * beat * 0.5, beat * 2, 0.10, 2.2)
        for step in range(8 if mood == "happy" else 4):
            st = beat * (0.5 if mood == "happy" else 1.0)
            semi = motif[(bar * 3 + step) % 8] if rr.random() > 0.15 else rr.choice(penta)
            note(root * 2 * 2 ** (semi / 12), t + step * st, st * 1.6, 0.17, 5.0)
        t += beat * 4
        bar += 1
    out = out[:int(duration * sr)]
    peak = float(np.max(np.abs(out))) or 1.0
    out = out / peak * 0.9
    with wave.open(path, "w") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr)
        wf.writeframes((out * 32767).astype("<i2").tobytes())
    return path
