"""Scoring only. Keep reference data out of replay and camera conversion."""
import numpy as np

from ..demo.evaluation import interpolate
from ._prepare import camera

CALIBRATION_S = 5.0


def _xy(data):
    return data[:, 0] + 1j * data[:, 1]


def _fit(reference, estimate, mask, lever, *, monocular, diagnostic=False):
    """Fit camera positions in W, anchored at the first matched heading and point."""
    indices = np.flatnonzero(mask & np.isfinite(estimate).all(axis=1))
    if not len(indices):
        return None
    obs, est = reference[indices], estimate[indices]
    target = _xy(obs) + lever * np.exp(1j * obs[:, 2])
    source = _xy(est)
    angle = obs[0, 2] - est[0, 2]
    rotation = np.exp(1j * angle)
    scale = 1.
    if monocular:
        # Full-interval diagnostic uses a free Sim(2). Main fit changes scale only.
        if len(indices) < 3:
            return None
        a = source.mean() if diagnostic else source[0]
        b = target.mean() if diagnostic else target[0]
        u, v = source - a, target - b
        energy = np.vdot(u, u).real
        if energy <= 1e-16 or np.vdot(v, v).real <= 1e-12:
            return None
        factor = np.vdot(u, v) / energy
        if diagnostic:
            angle = np.angle(factor)
            rotation = np.exp(1j * angle)
        scale = (factor / rotation).real
        if not np.isfinite(scale) or scale <= 0:
            return None
    else:
        a, b = source[0], target[0]
    translation = b - scale * rotation * a
    return dict(fit_n=len(indices), scale=float(scale), yaw_rad=float(angle),
                x_W=float(translation.real), y_W=float(translation.imag))


def _errors(reference, estimate, fit, lever):
    if fit is None:
        return np.full((len(reference), 2), np.nan)
    angle = fit["yaw_rad"]
    yaw = estimate[:, 2] + angle
    center = _xy(estimate) * fit["scale"] * np.exp(1j * angle) + complex(fit["x_W"], fit["y_W"])
    body = center - lever * np.exp(1j * yaw)
    return np.column_stack((np.abs(body - _xy(reference)),
                            np.abs(np.angle(np.exp(1j * (yaw - reference[:, 2]))))))


def _stats(t, errors, mask):
    valid = mask & np.isfinite(errors).all(axis=1)
    result = dict(n=int(valid.sum()), missing=int((mask & ~valid).sum()),
                  last_s=float(t[valid][-1]) if valid.any() else None)
    for unit, values in zip(("W", "rad"), errors.T):
        samples = values[valid]
        result["mean_" + unit] = float(samples.mean()) if len(samples) else None
        result["p95_" + unit] = float(np.percentile(samples, 95)) if len(samples) else None
        result["last_" + unit] = float(samples[-1]) if len(samples) else None
        result["endpoint_" + unit] = float(values[-1]) if valid[-1] else None
    return result


def evaluate(t, reference, baseline, orb=None):
    """Use log_mono_s at zero shift. Never realign at the start of the holdout."""
    boundary = t[0] + CALIBRATION_S
    tracked = np.isfinite(reference).all(axis=1)
    calibration = tracked & (t < boundary)
    test = tracked & (t >= boundary)
    if not calibration.any() or not test.any():
        raise ValueError("need tracked calibration and evaluation samples")
    methods = dict(baseline)
    if orb is not None:
        # Reuse the 1E linear sampler. These two temporary columns are still unitless.
        methods["orb"] = [dict(r, x_W=r["camera_x"], y_W=r["camera_y"]) for r in orb]
    scores, errors, coverage = {}, {}, {}
    diagnostic = None
    for name, rows in methods.items():
        lever = complex(*camera()[2]) if name == "orb" else 0j
        estimate = interpolate(rows, t)
        # A sample just before the cutoff must not use a frame from the holdout.
        prefix = [r for r in rows if r["capture_mono_s"] < boundary]
        fit = (_fit(reference, interpolate(prefix, t), calibration, lever, monocular=name == "orb")
               if prefix else None)
        errors[name] = _errors(reference, estimate, fit, lever)
        coverage[name] = test & np.isfinite(estimate).all(axis=1)
        scores[name] = dict(alignment=fit, observable=int(coverage[name].sum()),
                            held_out=_stats(t, errors[name], test))
        if name == "orb":
            full = _fit(reference, estimate, tracked, lever, monocular=True, diagnostic=True)
            diagnostic = dict(alignment=full,
                              in_sample=_stats(t, _errors(reference, estimate, full, lever), tracked))
    common = {}
    if orb is not None:
        for name in baseline:
            shared = test & np.isfinite(errors[name]).all(axis=1) & np.isfinite(errors["orb"]).all(axis=1)
            extra = coverage["orb"] & ~coverage[name]
            common[name] = dict(baseline=_stats(t, errors[name], shared),
                                orb=_stats(t, errors["orb"], shared),
                                orb_only_observable=int(extra.sum()),
                                orb_in_baseline_gaps=_stats(t, errors["orb"], extra))
    return dict(start_s=float(t[0]), cutoff_s=float(boundary), end_s=float(t[-1]),
                calibration_n=int(calibration.sum()), evaluation_n=int(test.sum()),
                methods=scores, pairwise=common, diagnostic_only_full_orb=diagnostic)
