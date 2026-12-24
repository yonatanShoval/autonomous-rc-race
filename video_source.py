"""Where the frames come from. Later the simulation and the car can offer the
same interface: iterate and get (frame_number, time_in_seconds, image)."""
import cv2


class VideoFile:
    def __init__(self, path, width, height):
        self.capture = cv2.VideoCapture(str(path))
        if not self.capture.isOpened():
            raise FileNotFoundError(f"Cannot open video: {path}")
        self.size = (width, height)
        self.fps = self.capture.get(cv2.CAP_PROP_FPS)
        self.frame_count = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))

    def __iter__(self):
        number = 0
        while True:
            ok, image = self.capture.read()
            if not ok:
                break
            if (image.shape[1], image.shape[0]) != self.size:
                image = cv2.resize(image, self.size, interpolation=cv2.INTER_AREA)
            yield number, number / self.fps, image
            number += 1
        self.capture.release()
