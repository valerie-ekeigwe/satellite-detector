import argparse
import csv
from collections import deque
from math import hypot

import cv2
import numpy as np

WINDOW = 31
THRESHOLD = 3.5
NOISE_FLOOR = 3     # dark clips measure as zero noise without this
MIN_AREA = 2
MAX_AREA = 150
LINK_DIST = 12      # pixels
MAX_MISSES = 2
MIN_TRACK = 45      # frames
SPEED_GAP = 15      # one frame is too short to measure speed
MIN_SPEED = 5       # pixels per second
MAX_SPEED = 500
MAX_SPEED_CHANGE = 0.4
MIN_STRAIGHT = 0.8

GREEN = (0, 220, 0)
GREY = (160, 160, 160)
WHITE = (255, 255, 255)


def find_blobs(gray, background):
    diff = cv2.absdiff(gray, background)
    median = np.median(diff)
    noise = max(np.median(np.abs(diff - median)), NOISE_FLOOR)
    mask = ((diff - median) / (1.4826 * noise) > THRESHOLD).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    count, _, stats, centres = cv2.connectedComponentsWithStats(mask)
    blobs = []
    for i in range(1, count):
        if MIN_AREA <= stats[i, cv2.CC_STAT_AREA] <= MAX_AREA:
            blobs.append(tuple(centres[i]))
    return blobs


class Track:
    def __init__(self, id, frame, blob):
        self.id = id
        self.points = [(frame, *blob)]
        self.misses = 0

    def predict(self):
        _, x, y = self.points[-1]
        if len(self.points) == 1:
            return x, y
        _, old_x, old_y = self.points[-2]
        return 2 * x - old_x, 2 * y - old_y

    def is_satellite(self, fps):
        if len(self.points) < MIN_TRACK:
            return False

        points = np.array(self.points)
        frames, dx, dy = (points[SPEED_GAP:] - points[:-SPEED_GAP]).T
        speeds = np.hypot(dx, dy) / frames * fps
        speed = speeds.mean()
        if speed <= MIN_SPEED or speed >= MAX_SPEED:
            return False
        if speeds.std() / speed > MAX_SPEED_CHANGE:
            return False

        frames, dx, dy = points[-1] - points[0]
        return hypot(dx, dy) > MIN_STRAIGHT * speed * frames / fps


def match_blobs(tracks, blobs, frame_no):
    for track in tracks:
        x, y = track.predict()
        nearest = min(blobs, key=lambda b: hypot(b[0] - x, b[1] - y), default=None)
        if nearest and hypot(nearest[0] - x, nearest[1] - y) <= LINK_DIST:
            track.points.append((frame_no, *nearest))
            track.misses = 0
            blobs.remove(nearest)
        else:
            track.misses += 1
    return blobs


def draw(frame, tracks, satellites):
    for track in tracks:
        colour = GREEN if track in satellites else GREY
        line = np.array([(int(x), int(y)) for _, x, y in track.points[-30:]])
        cv2.polylines(frame, [line], False, colour, 1)
        x, y = line[-1]
        cv2.putText(frame, str(track.id), (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour, 1)
    cv2.putText(frame, f"satellites {len(satellites)}", (8, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1)


def save_csv(path, satellites):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["track", "frame", "x", "y"])
        for track in satellites:
            for point in track.points:
                writer.writerow([track.id, *point])


def main():
    parser = argparse.ArgumentParser(description="find satellites in night sky video")
    parser.add_argument("video")
    parser.add_argument("--out", default="annotated.mp4")
    parser.add_argument("--csv", help="save tracks to a csv")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    video = cv2.VideoCapture(args.video)
    if not video.isOpened():
        raise SystemExit(f"couldn't open {args.video}")
    fps = video.get(cv2.CAP_PROP_FPS) or 30
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    recent = deque(maxlen=WINDOW)
    tracks = []
    satellites = []
    next_id = 1
    frame_no = 0

    while True:
        ok, frame = video.read()
        if not ok:
            break
        gray = cv2.blur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3))
        recent.append(gray)

        if len(recent) >= WINDOW // 2:
            # stars stay put so they survive the median, satellites don't
            background = np.median(recent, axis=0).astype(np.uint8)
            blobs = find_blobs(gray, background)

            for blob in match_blobs(tracks, blobs, frame_no):
                tracks.append(Track(next_id, frame_no, blob))
                next_id += 1
            tracks = [t for t in tracks if t.misses <= MAX_MISSES]

            for track in tracks:
                if track not in satellites and track.is_satellite(fps):
                    satellites.append(track)
                    print(f"satellite {len(satellites)} at frame {frame_no}")
            draw(frame, tracks, satellites)

        out.write(frame)
        if args.show:
            cv2.imshow("satellite detector", frame)
            if cv2.waitKey(1) == 27:
                break
        frame_no += 1

    video.release()
    out.release()
    print(f"done, {len(satellites)} satellites")

    if args.csv:
        save_csv(args.csv, satellites)


if __name__ == "__main__":
    main()
