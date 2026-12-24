"""Build the top-view images and the exact track geometry (run once).

  python simulation/build_tracks.py               all tracks
  python simulation/build_tracks.py board_real    only this one

For every track this writes into simulation/tracks/:
  <name>.png       top view, straight, PX_PER_CM pixels per cm
  <name>_road.png  white = road surface between the solid edges
  <name>.npy       center line in cm, in driving order, starting at the start line
"""
import sys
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


# ------------------------------------------------------- the lecturer's white board

# Points in board_real_reference.png and where they are on the printed mat (cm, with
# the mat turned so that x runs along its 100 cm side). The mat lies under the board and
# we know how it looks from above, so it gives the perspective of the photo.
PHOTO_TO_MAT = np.float32([
    [440, 98, 8.5, 33], [340, 142, 4.2, 49], [696, 42, 35.8, 3.3], [744, 48, 43, 3.3],
    [583, 27, 16.5, 3.5], [452, 240, 30.6, 65], [797, 322, 74.5, 65.8],
    [337, 210, 13, 65.3], [751, 308, 68.5, 65]])
# The board in the photo: the two left corners, and one more point on the top and bottom edge.
BOARD_LEFT = np.float32([[530, 49], [369, 210]])
BOARD_EDGES = np.float32([[800, 85], [848, 311]])

# Lines marked by hand in the photo, clockwise. Pixels, 4 times enlarged, from (350, 40).
# The part to the right of the photo is a GUESS: GUESS_... below, in % of the board size.
REAL_CENTER = [                     # the middle of every dash; starts next to the car
    [383, 627], [362, 590], [363, 552], [390, 516], [424, 480], [458, 445], [492, 411],
    [527, 375], [560, 341], [594, 306], [626, 271], [660, 237], [697, 200], [735, 170],
    [790, 143], [852, 128], [910, 126], [983, 133], [1042, 140], [1103, 149], [1160, 158],
    [1215, 166], [1275, 178], [1350, 190], [1415, 201], [1478, 210], [1545, 218],
    [1605, 229], [1660, 238], [1745, 247], [1950, 278]]
REAL_CENTER_BOTTOM = [
    [1930, 940], [1843, 921], [1760, 895], [1692, 860], [1650, 818], [1622, 776], [1623, 742],
    [1632, 698], [1643, 663], [1662, 632], [1683, 589], [1668, 548], [1627, 494], [1562, 455],
    [1467, 432], [1380, 419], [1280, 429], [1200, 463], [1144, 513], [1101, 564], [1050, 605],
    [994, 646], [931, 680], [857, 695], [776, 703], [703, 704], [622, 697], [566, 685],
    [492, 670], [433, 652]]
REAL_OUTER = [
    [270, 685], [200, 655], [182, 625], [200, 598], [250, 548], [350, 447], [450, 345],
    [550, 243], [650, 143], [710, 85], [760, 66], [830, 62], [900, 70], [1000, 85],
    [1200, 115], [1400, 143], [1600, 170]]
REAL_OUTER_BOTTOM = [
    [1992, 1022], [1900, 1010], [1800, 992], [1690, 950], [1600, 900], [1540, 845],
    [1497, 790], [1480, 765], [1477, 720], [1492, 670], [1515, 640], [1555, 605], [1557, 560],
    [1530, 520], [1480, 492], [1390, 480], [1310, 488], [1260, 508], [1212, 543], [1192, 600],
    [1170, 640], [1130, 675], [1080, 712], [1000, 740], [900, 755], [800, 762], [700, 762],
    [560, 753], [450, 737], [370, 715], [300, 687]]
REAL_INNER = [
    [470, 547], [520, 490], [600, 405], [700, 300], [760, 240], [800, 200], [830, 183],
    [900, 178], [960, 184], [1010, 196], [1200, 230], [1400, 258], [1600, 288], [1800, 316],
    [1992, 345]]
REAL_INNER_BOTTOM = [
    [1992, 866], [1940, 870], [1880, 865], [1800, 835], [1735, 785], [1720, 735], [1740, 675],
    [1800, 630], [1870, 575], [1883, 535], [1865, 505], [1820, 470], [1700, 428], [1600, 400],
    [1480, 372], [1390, 365], [1320, 367], [1230, 382], [1160, 406], [1100, 445], [1040, 500],
    [980, 570], [920, 615], [830, 648], [740, 660], [640, 654], [560, 630], [500, 590]]
GUESS_CENTER = [[84, 9.5], [88, 11], [90.5, 15], [91, 25], [91, 40], [91, 55], [91, 70], [90.5, 80],
                [88.5, 86], [85, 89]]
GUESS_OUTER = [[88, 2.5], [93.5, 4], [96.5, 9], [97, 18], [97, 50], [97, 80], [96, 88], [92.5, 93.5],
               [88, 95]]
GUESS_INNER = [[80, 19.5], [83, 20.5], [84.7, 24], [85, 30], [85, 50], [85, 70], [84.5, 76]]
REAL_START = 64                     # % of the board length: where the car stands in the photo


def photo_to_board(points, w, h):
    """Pixels of the enlarged photo -> top view of the board, w x h."""
    to_mat, _ = cv2.findHomography(PHOTO_TO_MAT[:, :2], PHOTO_TO_MAT[:, 2:])
    move = lambda p, m: cv2.perspectiveTransform(np.float32(p)[None], m)[0]
    left, edges = move(BOARD_LEFT, to_mat), move(BOARD_EDGES, to_mat)
    # The right corners are outside the photo: follow the top and bottom edge
    along = (edges - left) / np.linalg.norm(edges - left, axis=1)[:, None]
    right = left + along * np.linalg.norm(left[1] - left[0]) * w / h
    to_board = cv2.getPerspectiveTransform(np.float32([left[0], right[0], right[1], left[1]]),
                                           np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    return move(np.float32(points) / 4 + [350, 40], to_board @ to_mat)


def build_board_real(cfg):
    """The lecturer's board: lines traced from the photo, the right end is a guess."""
    cm = PX_PER_CM
    w, h = int(cfg["width_cm"] * cm), int(cfg["height_cm"] * cm)
    size = cfg["width_cm"] / 100        # line thickness and dashes grow with the board
    rng = np.random.default_rng(7)

    def closed(first, guess, last, sigma):
        points = np.vstack([photo_to_board(first, w, h), np.float32(guess) * [w / 100, h / 100],
                            photo_to_board(last, w, h)])
        line = resample(points, 0.25 * cm)
        return resample(smooth(line, sigma * size), 0.25 * cm)

    center = closed(REAL_CENTER, GUESS_CENTER, REAL_CENTER_BOTTOM, 5)
    outer = closed(REAL_OUTER, GUESS_OUTER, REAL_OUTER_BOTTOM, 4)
    inner = closed(REAL_INNER, GUESS_INNER, REAL_INNER_BOTTOM, 4)
    top_part = np.where(center[:, 1] < h / 4, np.abs(center[:, 0] - w * REAL_START / 100), np.inf)
    center = np.roll(center, -int(top_part.argmin()), axis=0)       # start next to the car

    ink = np.zeros((h, w), np.uint8)
    for edge in (outer, inner):
        cv2.polylines(ink, [np.int32(edge * 16)], True, 255, int(0.45 * size * cm), cv2.LINE_AA, 4)
    s, n = 1.0, len(center) / 4                 # dashes, in cm along the line
    while s < n - 2.2 * size:
        length = rng.uniform(1.4, 1.8) * size
        part = center[int(s * 4):int((s + length) * 4) + 1] + rng.normal(0, 0.05 * cm, 2)
        cv2.polylines(ink, [np.int32(part * 16)], False, 255, int(0.5 * size * cm), cv2.LINE_AA, 4)
        s += length + rng.uniform(1.8, 2.3) * size
    ink = cv2.GaussianBlur(ink, (0, 0), 1.2)[..., None] / 255.0
    top = np.ones((h, w, 3)) * np.linspace(226, 238, w)[None, :, None] * [0.94, 0.98, 1.0]
    top = top * (1 - ink) + 40 * ink

    road = np.zeros((h, w), np.uint8)
    cv2.fillPoly(road, [np.int32(outer)], 255)
    cv2.fillPoly(road, [np.int32(inner)], 0)
    for edge in (outer, inner):                 # the lines themselves are not road
        cv2.polylines(road, [np.int32(edge)], True, 0, int(0.45 * size * cm))
    print(f"board_real: mean road width {(road > 0).sum() / cm / len(center) * 4 / cm:.1f} cm")
    return top.astype(np.uint8), road, center


BUILDERS = {"printed": build_printed, "board": build_board, "board_real": build_board_real}


def main(names):
    config = tomllib.loads((HERE / "config.toml").read_text("utf-8"))
    OUT.mkdir(exist_ok=True)
    for name in names or BUILDERS:
        build = BUILDERS[name]
        top, road, center = build(config["tracks"][name])
        write(OUT / f"{name}.png", top)
        write(OUT / f"{name}_road.png", road)
        np.save(OUT / f"{name}.npy", center / PX_PER_CM)
        length = np.linalg.norm(np.roll(center, -1, 0) - center, axis=1).sum() / PX_PER_CM
        print(f"{name}: lap length {length:.0f} cm")


if __name__ == "__main__":
    main(sys.argv[1:])
