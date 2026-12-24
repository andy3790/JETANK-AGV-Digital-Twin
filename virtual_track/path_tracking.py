"""Center a virtual chassis on the visible tape using RGB and relative ego motion."""
import math

import numpy as np

from jetank_ml.camera import pixels_to_ground, project


def pursuit(target, speed):
    target = np.asarray(target, dtype=float)
    radius_squared = float(target @ target)
    if target[0] <= 0 or radius_squared < .01:
        raise ValueError("No forward ground waypoint")
    return float(2 * speed * target[1] / radius_squared)


class PathTracker:
    """Keep a short-lived trace in current chassis coordinates."""

    def __init__(self, camera):
        self.camera = camera
        self.forward = float(np.asarray(camera["body_from_camera_opencv"])[0, 3])
        self.x = self.forward + np.arange(.022, .215, .011)
        self.y = np.arange(-.27, .271, .004)
        xx, yy = np.meshgrid(self.x, self.y, indexing="ij")
        ground = np.stack((xx, yy, np.full_like(xx, camera.get("ground_z_m", .003))), axis=-1)
        samples, valid, _ = project(ground, camera, camera["body_from_camera_opencv"])
        pixel = np.floor(samples).astype(int)
        self.u = np.clip(pixel[:, 0], 0, camera["width"]-1).reshape(xx.shape)
        self.v = np.clip(pixel[:, 1], 0, camera["height"]-1).reshape(xx.shape)
        self.valid = valid.reshape(xx.shape)
        self.trace = np.empty((0, 3))
        self.distance = 0.

    def advance(self, initial_twist, final_twist, seconds):
        """Transport previously seen points using the two endpoint ego twists."""
        if seconds <= 0:
            return
        v, w = (np.asarray(initial_twist) + final_twist) / 2
        angle = w * seconds
        c, s = math.cos(angle), math.sin(angle)
        distance = v * seconds
        self.distance += max(0., distance)
        if not len(self.trace):
            return
        x, y = self.trace[:, :2].T
        x = x - distance * math.cos(angle / 2)
        y = y - distance * math.sin(angle / 2)
        self.trace[:, 0], self.trace[:, 1] = c*x + s*y, -s*x + c*y
        self.trace[:, 2] += seconds
        self.trace = self.trace[(self.trace[:, 0] >= -.04) & (self.trace[:, 2] <= 4.8)]

    def stripe(self, rgb, predicted):
        """Follow nearby dark contrast peaks along consecutive ground sections."""
        value = np.max(np.asarray(rgb)[self.v, self.u, :3], axis=-1).astype(float)
        reference = np.interp(self.x, predicted[:, 0], predicted[:, 1])
        shift = 5  # 2 cm to either side of the narrow tape.
        start, end = shift, len(self.y)-shift
        center = (value[:, start-1:end-1] + 2*value[:, start:end] + value[:, start+1:end+1])/4
        contrast = np.minimum(value[:, :end-start], value[:, 2*shift:]) - center
        scores = contrast.copy()
        visible = self.valid[:, start:end] & self.valid[:, :end-start] & self.valid[:, 2*shift:]
        scores[~visible | (contrast < 12) | (center > 115)] = -np.inf
        scores[:, 1:-1][(contrast[:, 1:-1] < contrast[:, :-2]) | (contrast[:, 1:-1] < contrast[:, 2:])] = -np.inf
        ys = self.y[start:end]
        path = []
        for x, guess, row in zip(self.x, reference, scores):
            score = row - 440 * np.abs(ys-guess)
            score[np.abs(ys-guess) > .11] = -np.inf
            prior = self.trace[(np.abs(self.trace[:, 0]-x) < .012) & (self.trace[:, 2] < .65)]
            if len(prior) >= 3:
                score -= 420 * np.abs(ys-np.median(prior[:, 1]))
            if path:
                dx = x-path[-1][0]
                estimate = path[-1][1]
                if len(path) >= 2:
                    a, b = path[-2:]
                    estimate += np.clip((b[1]-a[1])/(b[0]-a[0]), -2, 2) * dx
                score -= 850 * np.abs(ys-estimate)
                score[np.abs(ys-path[-1][1]) > .013+2.7*dx] = -np.inf
            match = int(np.argmax(score))
            if np.isfinite(score[match]):
                path.append((float(x), float(ys[match])))
        return np.asarray(path).reshape(-1, 2)

    def steering(self, rgb, pixels, weights, speed):
        predicted = pixels_to_ground(pixels, self.camera)
        fallback = np.average(predicted, axis=0, weights=weights)
        baseline = pursuit(fallback, speed)
        found = self.stripe(rgb, predicted[np.argsort(predicted[:, 0])])
        if len(found) >= 4:
            self.trace = np.vstack((self.trace, np.column_stack((found, np.zeros(len(found))))))
        if self.distance < self.forward or len(pixels) < 2 or len(found) < 4:
            return baseline

        # The camera is ahead of the chassis. Past surveys supply the closer
        # look-ahead as we drive into them. A bounded median limits stale forks.
        for x in (.145, .18):
            window = ((np.abs(self.trace[:, 0]-x) <= .024)
                      & (np.abs(self.trace[:, 1]) <= .18))
            band = self.trace[window]
            if len(band) < 8 or np.ptp(band[:, 0]) < .018:
                continue
            overlap = band[np.abs(band[:, 0]-x) < .012]
            if len(overlap) < 4:
                continue
            lateral = float(np.median(overlap[:, 1]))
            if np.median(np.abs(overlap[:, 1]-lateral)) < .019:
                earlier = pursuit((x, lateral), speed)
                return float(baseline + np.clip(.42 * (earlier-baseline), -.17, .17))
        return baseline
