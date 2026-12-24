"""FP32 decoding of the frozen near_border_v3 head on Jetson Nano (NumPy 1.13+)."""
import numpy as np


CORE_SHAPES = {"image": (1, 3, 224, 224), "edge_crops": (2, 3, 72, 80),
               "global_logits": (1, 7), "edge_logits": (2, 3)}


def edge_crops(image):
    strip = image[:, :, 152:224, :]
    return np.concatenate((strip[:, :, :, :80], strip[:, :, :, -1:-81:-1]), axis=0)


def _gradient(strip):
    padded = np.pad(strip, ((0, 0), (0, 0), (3, 2)), mode="edge")
    means = (padded[:, :, :-2] + padded[:, :, 1:-1] + padded[:, :, 2:]) / np.float32(3.)
    return means[:, :, 3:] - means[:, :, :-3]


class EdgeDecoder:
    """Same boundary templates, search windows and visibility tests as the selected ONNX."""
    def __init__(self, path):
        with np.load(str(path), allow_pickle=False) as data:
            self.table = {key: data[key] for key in data.files}

    def _border(self, crops, prior):
        t = self.table
        rows = np.take(crops, t["boundary_rows"], axis=2)
        strip = (rows * t["stripe_luma"]).sum(axis=1)
        grad = np.clip(_gradient(strip), -.08, .25)
        values = grad.reshape(2, -1)[:, t["boundary_samples"]].reshape(2, -1, 7)
        response = (values * t["boundary_weights"]).sum(axis=2)
        positions = t["boundary_positions"]
        distance = abs(positions - prior[:, None])
        score = np.where(distance < 18., response - .0016 * distance, np.float32(-1.))
        best = score.argmax(axis=1)
        nearby = abs(positions - positions[best, None]) < 3.
        weight = np.clip(score - score[np.arange(2), best, None] + .024, 0., .024) * nearby
        center = (weight * positions).sum(axis=1) / np.maximum(weight.sum(axis=1), 1e-5)
        return center, response[np.arange(2), best]

    def _contrast(self, image):
        t = self.table
        rows = np.take(image, t["stripe_rows"], axis=2)
        strip = (rows * t["stripe_luma"]).sum(axis=1).reshape(1, 3, 3, 224).mean(axis=2)
        grad = _gradient(strip)[0]
        entering = -grad[:, t["stripe_left"]].reshape(3, 12, 224)
        leaving = grad[:, t["stripe_right"]].reshape(3, 12, 224)
        return np.where(t["stripe_inside"], np.minimum(entering, leaving), np.float32(-2.)).max(axis=1)

    def _stripe(self, contrast, prior):
        cols = self.table["stripe_columns"]
        delta = abs(cols - prior[:, None])
        score = np.where(delta <= 17., contrast - .0017 * delta, np.float32(-2.))
        best = score.argmax(axis=1)
        top = score[np.arange(3), best]
        keep = abs(cols - (best.astype(np.float32) + .5)[:, None]) < 2.8
        weight = np.clip(score - top[:, None] + .038, 0., .038) * keep
        center = (weight * cols).sum(axis=1) / np.maximum(weight.sum(axis=1), 1e-5)
        return center, (contrast[np.arange(3), best] > .046) & (top > .026)

    def decode(self, image, crops, global_logits, edge_logits):
        raw = global_logits[0]
        x = (np.float32(1.) / (1. + np.exp(-np.clip(raw[:3], -80., 80.)))) * 223. + .5
        gates = raw[3:6].copy()
        road = raw[6:7].copy().reshape(1, 1)
        u, near = x[0], gates[0]
        distance = edge_logits[:, 0] * 24. + 12.
        visible, relevant = edge_logits[:, 1], edge_logits[:, 2]
        # Left and mirrored right crops use the same boundary coordinate system.
        near_distance = np.asarray([u, 224. - u], dtype=np.float32)
        can = ((relevant > 1.65) & (distance < 48.)
               & ((near_distance < 67.) | ((near < .40) & (relevant > 3.6) & (near_distance < 127.))))
        can &= (near_distance < 12.) | (near < 1.5) | ((visible > .41) & (abs(distance - near_distance) < 8.))
        hint = .65 * distance + .35 * np.clip(near_distance, -20., 55.)
        local, strength = self._border(crops, hint)
        support = ((relevant > 1.5) & (strength > .052) & (near_distance < 52.)
                   & (local < 34.) & (abs(local - distance) < 14.))
        adjusted = np.where(support, .87 * local + .13 * distance, distance)
        allowed = np.where(support, .78 * np.clip(local / .95, -9., 9.) + .22 * np.clip(visible, -5., 5.), visible)
        can |= support
        selected = x.copy()
        if can[0] and (not can[1] or relevant[0] >= relevant[1]):
            selected[0], gates[0] = adjusted[0], allowed[0]
        elif can[1]:
            selected[0], gates[0] = 224. - adjusted[1], allowed[1]
        selected[0] = np.clip(selected[0], .5, 223.5)
        contrast = self._contrast(image)
        close, clear = self._stripe(contrast, selected)
        selected = np.where(clear & (gates > .4055), close, selected)
        full, clear = self._stripe(contrast, x)
        fx = full[0]
        plausible = (u < 47. and fx < 48. and relevant[0] > 1.3) or (u > 177. and fx > 176. and relevant[1] > 1.3)
        if clear[0] and abs(fx - u) < 12. and plausible and road[0, 0] > 0. and (near > .15 or gates[0] > 0.):
            selected[0], gates[0] = fx, max(gates[0], 2.2)
        points = np.column_stack((selected, self.table["waypoint_rows"])).astype(np.float32)
        return points[None], gates[None], road
