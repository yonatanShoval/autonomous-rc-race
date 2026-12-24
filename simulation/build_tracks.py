"""Build the top-view images and the exact track geometry (run once).

For every track this writes into simulation/tracks/:
  <name>.png       top view, straight, PX_PER_CM pixels per cm
  <name>_road.png  white = road surface between the solid edges
  <name>.npy       center line in cm, in driving order, starting at the start line
"""
import tomllib
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
PHOTOS = HERE.parent / "docs" / "track"
OUT = HERE / "tracks"
PX_PER_CM = 16


def read(path):
    """cv2.imread that also works when the folder name is not English."""
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def write(path, image):
    cv2.imencode(".png", image)[1].tofile(str(path))


def resample(points, step):
    """Evenly spaced points along a closed curve."""
    closed = np.vstack([points, points[:1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
    t = np.linspace(0, s[-1], max(8, int(round(s[-1] / step))), endpoint=False)
    return np.c_[np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])]


def smooth(points, sigma):
    """Circular Gaussian smoothing; sigma is in samples."""
    r = int(4 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.vstack([points[-r:], points, points[:r]])
    return np.c_[np.convolve(pad[:, 0], k, "valid"), np.convolve(pad[:, 1], k, "valid")]


# ---------------------------------------------------------------- printed track

# Corners of the mat in track_full_small.png: top-left, top-right,
# bottom-right, bottom-left.
MAT_CORNERS = np.float32([[108, 75], [869, 80], [933, 1229], [91, 1251]]) / 2.6

# Rough center line in the same photo, in the direction of the printed arrows.
# It only tells which dashes belong to the road and in which order.
ROUGH_CENTER = np.float32([
    [213, 510], [213, 700], [213, 900], [213, 1060], [240, 1112], [300, 1126],
    [360, 1105], [430, 1074], [510, 1058], [590, 1064], [660, 1092], [725, 1110],
    [780, 1090], [802, 1030], [800, 940], [790, 870], [755, 830], [700, 821],
    [580, 825], [470, 829], [390, 829], [362, 800], [358, 745], [370, 695],
    [430, 687], [560, 683], [680, 680], [709, 650], [706, 580], [700, 515],
    [650, 502], [560, 503], [450, 503], [420, 480], [418, 400], [420, 325],
    [450, 303], [520, 305], [600, 325], [680, 350], [735, 373], [770, 350],
    [768, 270], [750, 200], [700, 172], [600, 170], [450, 173], [290, 176],
    [235, 205], [215, 260], [213, 380]]) / 2.6


def photo_to_top_view(w, h):
    small = read(PHOTOS / "track_full_small.png")
    sharp = read(PHOTOS / "track_sharp_cropped.png")
    to_top = cv2.getPerspectiveTransform(
        MAT_CORNERS, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))

    # Align the sharp photo with the full one by matching details.
    sift = cv2.SIFT_create(6000, contrastThreshold=0.01)
    big = cv2.resize(small, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    k1, d1 = sift.detectAndCompute(cv2.cvtColor(sharp, cv2.COLOR_BGR2GRAY), None)
    k2, d2 = sift.detectAndCompute(cv2.cvtColor(big, cv2.COLOR_BGR2GRAY), None)
    good = [a for a, b in cv2.BFMatcher().knnMatch(d1, d2, k=2)
            if a.distance < 0.75 * b.distance]
    align, _ = cv2.findHomography(
        np.float32([k1[m.queryIdx].pt for m in good]),
        np.float32([k2[m.trainIdx].pt for m in good]) / 2, cv2.RANSAC, 1.0)

    full_top = cv2.warpPerspective(small, to_top, (w, h), flags=cv2.INTER_CUBIC,
                                   borderMode=cv2.BORDER_REPLICATE)
    sharp_to_top = to_top @ align
    sharp_top = cv2.warpPerspective(sharp, sharp_to_top, (w, h), flags=cv2.INTER_CUBIC)

    # The sharp photo has rounded corners, so shrink its usable area a little.
    valid = np.zeros(sharp.shape[:2], np.uint8)
    cv2.rectangle(valid, (45, 4), (sharp.shape[1] - 45, sharp.shape[0] - 5), 255, -1)
    valid = cv2.warpPerspective(valid, sharp_to_top, (w, h))
    valid[[0, -1]] = 0
    weight = np.clip(cv2.distanceTransform((valid > 128).astype(np.uint8), cv2.DIST_L2, 5)
                     / PX_PER_CM, 0, 1)[..., None]

    inside = valid > 128
    gain = full_top[inside].mean(0) / sharp_top[inside].mean(0)
    top = full_top * (1 - weight) + np.clip(sharp_top * gain, 0, 255) * weight
    return top.astype(np.uint8)


def clean_photo(top):
    """Remove the tape on the corners, flatten the lighting, sharpen."""
    h, w = top.shape[:2]
    # Slow brightness changes come from the room light: even them out using
    # the dark road, which is the most common brightness in every region.
    value = top.max(axis=2)
    small = cv2.resize(value, (w // 8, h // 8), interpolation=cv2.INTER_AREA)
    dark = cv2.GaussianBlur(cv2.medianBlur(cv2.erode(small, np.ones((9, 9))), 41), (0, 0), 25)
    light = cv2.resize(dark, (w, h)).astype(np.float32)
    top = np.clip(top * np.clip(np.median(light) / light, 0.8, 1.25)[..., None], 0, 255)

    top = top.astype(np.uint8)
    border = np.median(top[int(h * .45):int(h * .55), 8:int(.02 * w)].reshape(-1, 3), axis=0)
    cm = PX_PER_CM
    # Triangles that hold the tape at each corner (size in cm along each side).
    for corner, a, b in [((0, 0), 8, 7), ((w, 0), 7, 5.2), ((w, h), 9, 8), ((0, h), 9.5, 5)]:
        sx, sy = (1 if corner[0] == 0 else -1), (1 if corner[1] == 0 else -1)
        tri = np.int32([corner, (corner[0] + sx * a * cm, corner[1]),
                        (corner[0], corner[1] + sy * b * cm)])
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [tri], 255)
        soft = cv2.GaussianBlur(mask, (0, 0), 4)[..., None] / 255.0
        top = (top * (1 - soft) + border * soft).astype(np.uint8)

    top = cv2.bilateralFilter(top, 9, 22, 5)
    blur = cv2.GaussianBlur(top, (0, 0), 3)
    return cv2.addWeighted(top, 1.5, blur, -0.5, 0)


def center_from_dashes(top, rough):
    """Exact center line: join the centers of the white dashes near `rough`."""
    cm = PX_PER_CM
    hsv = cv2.cvtColor(top, cv2.COLOR_BGR2HSV)
    white = ((hsv[..., 2] > 140) & (hsv[..., 1] < 70)).astype(np.uint8)
    near = np.zeros_like(white)
    cv2.polylines(near, [np.int32(rough)], True, 1, int(2.4 * cm))
    count, _, stats, centers = cv2.connectedComponentsWithStats(white & near)
    path = resample(rough, 2.0)
    found = []
    for i in range(1, count):
        area = stats[i, cv2.CC_STAT_AREA] / cm ** 2
        longest = max(stats[i, 2], stats[i, 3]) / cm
        if 0.35 < area < 2.5 and 1.0 < longest < 3.2:
            d = np.linalg.norm(path - centers[i], axis=1)
            if d.min() < 1.0 * cm:
                found.append((int(d.argmin()), *centers[i]))
    found.sort()
    return np.array(found)[:, 1:]


def road_from_photo(top, center):
    """Road = the dark area around the center line, up to the painted edges."""
    cm = PX_PER_CM
    hsv = cv2.cvtColor(top, cv2.COLOR_BGR2HSV)
    paint = ((hsv[..., 2] > 125)).astype(np.uint8)
    line = np.ones(top.shape[:2], np.uint8)
    cv2.polylines(line, [np.int32(center)], True, 0, 1)
    distance = cv2.distanceTransform(line, cv2.DIST_L2, 5) / cm
    paint = cv2.morphologyEx(paint, cv2.MORPH_CLOSE, np.ones((9, 9)))
    paint[distance < 4.6] = 0               # dashes, arrows, start line
    free = ((paint == 0) & (distance < 9.5)).astype(np.uint8)
    free = cv2.morphologyEx(free, cv2.MORPH_OPEN, cv2.getStructuringElement(2, (19, 19)))
    _, labels = cv2.connectedComponents(free)
    road = (labels == labels[int(center[0][1]), int(center[0][0])]).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * cm, 2 * cm))
    road = cv2.morphologyEx(road, cv2.MORPH_CLOSE, k)
    # Closing also covers thin lines between two roads: paint is never road.
    green = (hsv[..., 0] > 30) & (hsv[..., 0] < 90) & (hsv[..., 1] > 80)
    road[(paint > 0) & ~green] = 0
    return cv2.morphologyEx(road, cv2.MORPH_OPEN, np.ones((7, 7)))


def build_printed(cfg):
    w, h = int(cfg["width_cm"] * PX_PER_CM), int(cfg["height_cm"] * PX_PER_CM)
    top = clean_photo(photo_to_top_view(w, h))
    to_top = cv2.getPerspectiveTransform(
        MAT_CORNERS, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    rough = cv2.perspectiveTransform(ROUGH_CENTER[None], to_top)[0]
    dashes = center_from_dashes(top, rough)
    gaps = np.linalg.norm(np.roll(dashes, -1, 0) - dashes, axis=1) / PX_PER_CM
    print(f"printed: {len(dashes)} dashes, gaps {gaps.min():.1f}-{gaps.max():.1f} cm")
    center = resample(smooth(resample(dashes, 0.25 * PX_PER_CM), 2), 0.25 * PX_PER_CM)
    start = np.linalg.norm(center - rough[0], axis=1).argmin()
    center = np.roll(center, -start, axis=0)
    return top, road_from_photo(top, center), center


# ------------------------------------------------------------------ white board

BOARD_CENTER = np.float32([          # in % of the board size
    [12, 50], [15, 26], [34, 16], [60, 16], [82, 18], [90, 34], [81, 51],
    [63, 54], [51, 66], [38, 82], [20, 78]])


def build_board(cfg):
    """White board, black solid edges, black dashed center, drawn by 'hand'."""
    cm = PX_PER_CM
    w, h = int(cfg["width_cm"] * cm), int(cfg["height_cm"] * cm)
    rng = np.random.default_rng(4)
    center = resample(BOARD_CENTER * [w / 100, h / 100], 0.25 * cm)
    center = resample(smooth(center, 14), 0.25 * cm)

    line = np.ones((h, w), np.uint8)
    cv2.polylines(line, [np.int32(center)], True, 0, 1)
    distance = cv2.distanceTransform(line, cv2.DIST_L2, 5) / cm
    wobble = cv2.GaussianBlur(rng.normal(size=(h // 8, w // 8)).astype(np.float32), (0, 0), 6)
    wobble = cv2.resize(wobble / wobble.std() * 0.15, (w, h), interpolation=cv2.INTER_CUBIC)
    half_line = 0.24 + 0.06 * np.roll(wobble, h // 3, 0) / 0.15
    to_edge = np.abs(distance + wobble - cfg["lane_width_cm"] / 2)

    shade = np.linspace(226, 238, w)[None, :, None]
    top = np.ones((h, w, 3)) * shade * [1.0, 0.99, 0.965]
    ink = np.clip((half_line - to_edge) * cm + 0.5, 0, 1).astype(np.float32)
    s, n = 0.0, len(center)
    while s < n * 0.25 - 4:                     # dashes, in cm along the line
        length = rng.uniform(2.2, 3.0)
        part = center[int(s * 4):int((s + length) * 4)] + rng.normal(0, 0.08 * cm, 2)
        dash = np.zeros((h, w), np.uint8)
        cv2.polylines(dash, [np.int32(part * 16)], False, 255, int(0.55 * cm), cv2.LINE_AA, 4)
        dash = cv2.GaussianBlur(dash, (0, 0), 1.2)
        ink = np.maximum(ink, dash / 255.0)
        s += length + rng.uniform(2.6, 3.4)
    top = top * (1 - ink[..., None]) + 24 * ink[..., None]

    inner = distance + wobble < cfg["lane_width_cm"] / 2 - half_line
    return top.astype(np.uint8), inner.astype(np.uint8) * 255, center


BUILDERS = {"printed": build_printed, "board": build_board}


def main():
    config = tomllib.loads((HERE / "config.toml").read_text("utf-8"))
    OUT.mkdir(exist_ok=True)
    for name, build in BUILDERS.items():
        top, road, center = build(config["tracks"][name])
        write(OUT / f"{name}.png", top)
        write(OUT / f"{name}_road.png", road)
        np.save(OUT / f"{name}.npy", center / PX_PER_CM)
        length = np.linalg.norm(np.roll(center, -1, 0) - center, axis=1).sum() / PX_PER_CM
        print(f"{name}: lap length {length:.0f} cm")


if __name__ == "__main__":
    main()
