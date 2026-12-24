"""Find continuous printed-ink bands in the onboard RGB, including both sides of the yellow crossover."""
import math
import numpy as np

ROWS = (216, 206, 200, 194, 184, 160, 146, 140, 134, 112, 86, 80, 74, 56)


def bands(rgb, row, bright, cut):
    values = rgb[row - 1:row + 2].mean(axis=0, dtype=np.float32)
    lum = 0.22 * (0.213 * values[:, 0] + 0.715 * values[:, 1] + 0.072 * values[:, 2]) + 0.78 * values.max(1)
    smooth = np.convolve(np.pad(lum, (1, 1), mode='edge'), [0.25, 0.5, 0.25], mode='valid')
    # Ink is almost neutral on the printed original; the purple patch can be
    # as dark as the stripe in luminance but retains a high blue channel.
    pad = np.pad(smooth, (24, 24), mode='edge')
    background = np.maximum.reduce([pad[i:i + 224] for i in (0, 7, 15, 24, 33, 41, 48)])
    chroma = np.ptp(values, axis=1)
    neutral = chroma < 12.0 + 0.19 * values.max(1)
    inside = neutral & ((smooth < cut) | (background - smooth > 23.0) & (smooth < 0.73 * bright))
    edges = np.flatnonzero(np.diff(np.r_[False, inside, False].astype(np.int8)))
    found = []
    for l, r in edges.reshape(-1, 2):
        width = r - l
        if width < 3 or width > min(95.0, 0.42 * row + 18):
            continue
        core = values[l + width // 4:max(l + width // 4 + 1, r - width // 4)]
        center = float(smooth[l + width // 4:max(l + width // 4 + 1, r - width // 4)].mean())
        if center > min(0.75 * bright, cut + 11.0):
            continue
        # Vivid red, blue or yellow paint has one very bright channel even at low luminance.
        channel = core.mean(0)
        if channel.max() - channel.min() > max(27.0, 0.43 * (bright - center)):
            continue
        # The speckled carpet borders the mat with one sharp white edge. Unlike
        # printed ink its interior has a high pixel-to-pixel variation.
        lo = l + max(1, width // 4)
        hi = max(lo + 1, r - max(1, width // 4))
        patch = rgb[row - 3:row + 4, lo:hi].astype(np.float32)
        texture = float(np.abs(np.diff(patch, axis=0)).mean())
        if texture > max(7.6, 0.042 * bright):
            continue
        contrasts = []
        if l >= 4:
            contrasts.append(float(np.partition(smooth[max(0, l - 8):l], -3)[-3:].mean()) - center)
        if r <= 220:
            contrasts.append(float(np.partition(smooth[r:min(224, r + 8)], -3)[-3:].mean()) - center)
        if not contrasts or min(contrasts) < max(11.0, 0.09 * bright):
            continue
        found.append((float((l + r) / 2), l, r, min(contrasts), len(contrasts) == 2))
    return found


def paint(grid):
    r, g, b = np.moveaxis(grid, -1, 0)
    yellow = (np.minimum(r, g) - b > 24) & (abs(r - g) < 0.43 * np.maximum(r, g)) & (g > 85)
    orange = (r - g > 18) & (g - b > 10) & (r > 116)
    red = (r - g > 32) & (r - b > 28) & (r > 101) & ~orange
    return (yellow, orange, red)


class StripeObserver:
    def __init__(self):
        self.reset()
    def reset(self):
        self.last = None
        self.since = None
        self.previous = None
        self.after_until = None
        self.split_until = None
        self.lineage = None
        self.authorized = None

    def observe(self, rgb, grid, prob, points, scores, road, now, direction):
        if self.last is None or not 0 < now - self.last < 0.19:
            self.reset()
        self.last = now
        low = 0.22 * (0.213 * grid[11:, :, 0] + 0.715 * grid[11:, :, 1] + 0.072 * grid[11:, :, 2]) + 0.78 * grid[11:].max(2)
        bright = float(np.percentile(low, 84))
        dark = float(np.min(low))
        cut = min(0.65 * bright, dark + 0.43 * (bright - dark))
        stripes = {y: bands(rgb, y, bright, cut) for y in ROWS}
        yy, orange, red = paint(grid)
        next_mark = orange if direction == 'forward' else red
        ycoords = np.where(yy)[0]
        yellow_y = float(np.median(ycoords) * 8 + 4) if len(ycoords) >= 5 else None
        upcoming = bool(np.sum(next_mark[1:16]) >= 4)
        if yellow_y is not None and yellow_y >= 151 and upcoming:
            self.after_until = now + 4.2
        if yellow_y is not None and (upcoming or yellow_y >= 165) and any((len(stripes[y]) >= 2 for y in (200, 184, 140))):
            self.split_until = now + 3.4
        fork_memory = self.split_until is not None and now < self.split_until
        after = upcoming or fork_memory or (self.after_until is not None and now < self.after_until)
        xy = points.copy()
        vis = np.zeros(3, dtype=np.float32)
        details = []
        supported = []
        for k, y in enumerate((200, 140, 80)):
            region = stripes[y]
            visible = float(1.0 - prob[k, 28])
            prev = self.previous[k] if self.previous is not None else None
            candidates = []
            for line in region:
                x, l, r, contrast, bounded = line
                neighbors=sum(any(abs(x-u[0])<=max(16.,.74*(r-l)+12.) for u in stripes[h]) for h in ROWS if h!=y and abs(h-y)<=34)
                tracked = prev is not None and abs(x - prev) < 23
                if neighbors == 0 and (not (fork_memory and tracked and bounded and (contrast > 35))):
                    continue
                ids = np.arange(28)
                mass = float(prob[k, :28][abs(ids * 8 + 4 - x) < max(14.0, 0.35 * (r - l) + 5.0)].sum())
                raw_distance = abs(x - float(points[k, 0]))
                agree = float(scores[k]) * max(0.0, 1.0 - raw_distance / 24.0)
                rank = 1.25 * mass + 0.19 * agree + 0.08 * min(1.0, contrast / 65.0) + 0.05 * neighbors
                if prev is not None:
                    rank += 0.22 * math.exp(-abs(x - prev) / 19.0)
                candidates.append((rank, line, mass, neighbors))
            if not candidates:
                # A saturated colored patch can reduce one edge's luminance contrast.
                # Keep the original gate only when the RGB at its coordinate is dark
                # and an independently trained road-row distribution agrees.
                col = int(np.clip(points[k, 0], 0, 223))
                pixel = rgb[y - 1:y + 2, max(0, col - 2):min(224, col + 3)].mean((0, 1))
                mass = float(prob[k, :28][abs(np.arange(28) * 8 + 4 - col) < 20.0].sum())
                lo = max(0, col - 28)
                hi = min(224, col + 29)
                env = rgb[y - 2:y + 3, lo:hi].mean(axis=0).max(1)
                pigment = pixel.max() < min(0.84 * bright, np.percentile(env, 90) - 18.0) and np.ptp(pixel) < 42.0
                if scores[k] >= 0.6 and road >= 0.6 and (mass > 0.27 or (prev is not None and abs(col - prev) < 22)) and pigment:
                    vis[k] = scores[k]
                details.append(None)
                supported.append(False)
                continue
            candidates.sort(key=lambda entry: entry[1][0])
            # On this printed mat the outer strand is on the left before the yellow X
            # and on the right after it, relative to either nominal travel direction.
            separated = len(candidates) == 2 and candidates[1][1][0] - candidates[0][1][0] > (19.0 if fork_memory else 27.0)
            selected = max(candidates, key=lambda m: m[0])
            topology = False
            if separated and (after or yellow_y is not None):
                low_side = yellow_y is not None and y > yellow_y + 32 and (not after)
                strand = candidates[0] if low_side else candidates[1]
                _, band, mass, _ = strand
                tracked = prev is not None and abs(band[0] - prev) < 26
                if band[4] or mass > 0.16 or tracked or (abs(band[0] - float(points[k, 0])) < 13) or (fork_memory and band[3] > 50 and (strand[3] >= 2)):
                    selected = strand
                    topology = True
            # A colour marker can enter the wide-angle view well before the two
            # strands meet. It cannot move a continuous, independently observed
            # strand across a gap of white mat between consecutive frames.
            if separated and prev is not None and road >= .75 and scores[k] >= .75:
                previous_strand = min(candidates, key=lambda item: abs(item[1][0] - prev))
                band = previous_strand[1]
                continuous = abs(band[0] - prev) <= 20 and band[1] - 3 <= points[k,0] <= band[2] + 3
                clear_gap = abs(selected[1][0] - band[0]) >= 36
                independent = previous_strand[2] >= .18 or band[0] < 16 or band[0] > 208
                if continuous and clear_gap and independent:
                    selected = previous_strand
                    topology = False
            _, line, mass, neighbors = selected
            x, l, r, contrast, bounded = line
            if not bounded:
                if scores[k] >= 0.6 and l - 3 <= points[k, 0] <= r + 3:
                    x = float(points[k, 0])
                elif l==0:
                    x = max(0.5, x - 0.25 * (r - l))
                else:
                    x = min(223.5, x + 0.25 * (r - l))
            if (scores[k]>=.60 and road>=.60 and l+.5<=points[k,0]<r-.5 and
                (not topology or abs(points[k,0]-x)<max(4.,.23*(r-l)))):
                x = float(points[k, 0])
            confirmed = bounded and contrast >= max(19.0, bright * 0.115) and (neighbors >= 1) and (r - l >= 5)
            agree = l - 5 <= points[k, 0] <= r + 5
            # Fresh, spatially confirmed isolated stripes can disagree with both learned coordinates.
            tracked = prev is not None and abs(prev - x) < 29.0
            trace = self.lineage is not None and now - self.lineage < 0.45 and tracked
            identity = topology or (mass > 0.22 and visible > 0.63) or (agree and scores[k] >= 0.6 and (road >= 0.6)) or trace
            observed = confirmed and identity
            if topology and (not bounded) and (tracked or fork_memory) and (contrast > 35) and (neighbors >= 2):
                observed = True
            trusted = observed or ((mass > 0.15 and visible > 0.68 or (agree and scores[k] >= 0.6)) and (bounded or l < 5 or r > 219))
            xy[k, 0] = x
            if trusted:
                evidence = min(0.99, 0.68 + min(0.19, contrast / 425.0) + 0.035 * min(2, neighbors))
                vis[k] = max(evidence if observed else visible * min(1.0, mass + 0.35), float(scores[k]) if agree else 0.0)
            details.append(dict(x=round(x,1),lo=int(l),hi=int(r),bands=len(candidates),two_sides=bool(bounded),topology=topology,confirmed=bool(observed)))
            supported.append(observed)
        if supported[0] and vis[0] >= 0.6:
            self.lineage = now
            if self.since is None:
                self.since = now
        else:
            self.since = None
        linked = self.authorized is not None and now - self.authorized < 0.24
        if supported[0] and vis[0] >= 0.6 and (road >= 0.6 and scores[0] >= 0.6 or linked):
            self.authorized = now
        near_seen = self.since is not None and now - self.since >= 0.12 and (self.authorized == now)
        if not near_seen and (road < 0.6 or scores[0] < 0.6):
            vis[0] = 0.0
        rd = float(road)
        if supported[0] and near_seen:
            rd = max(rd, float(vis[0]))
        self.previous = [float(xy[i, 0]) if vis[i] >= 0.6 else None for i in range(3)]
        return xy,vis,rd,dict(rows=details,yellow_row=yellow_y,downstream=bool(after),independent_near=bool(near_seen),fork_memory=bool(fork_memory))
