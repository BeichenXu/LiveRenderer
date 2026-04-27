from __future__ import annotations


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def ema_scalars(
    alpha: float, prev: dict[str, float] | None, current: dict[str, float]
) -> dict[str, float]:
    if prev is None:
        return dict(current)
    out: dict[str, float] = {}
    a = min(max(alpha, 0.0), 1.0)
    b = 1.0 - a
    for k, v in current.items():
        if k in prev:
            out[k] = b * float(prev[k]) + a * float(v)
        else:
            out[k] = float(v)
    for k, v in prev.items():
        if k not in out:
            out[k] = float(v)
    return out


def smooth_scalar_series(
    alpha: float,
    values: list[float],
    debounce_state: bool = False,
    threshold: float | None = None,
) -> list[float]:
    """
    EMA over a 1D series. If debounce_state and threshold are set, first binarize
    the series by threshold, then EMA (useful for blink-like gates).
    """
    if not values:
        return []
    a = min(max(alpha, 0.0), 1.0)
    b = 1.0 - a
    series: list[float]
    if debounce_state and threshold is not None:
        thr = float(threshold)
        series = [1.0 if float(v) >= thr else 0.0 for v in values]
    else:
        series = [float(v) for v in values]
    out: list[float] = []
    ema: float | None = None
    for v in series:
        ema = v if ema is None else b * ema + a * v
        out.append(ema if ema is not None else 0.0)
    return out


def map_mouth_head(
    mouth_open: float,
    head_yaw: float,
    head_pitch: float,
    head_roll: float,
    mouth_scale: float = 1.0,
    head_scale: float = 1.0,
) -> dict[str, float]:
    return {
        "mouth_open": min(max(mouth_open * mouth_scale, 0.0), 1.0),
        "head_yaw": min(max(head_yaw * head_scale, -1.0), 1.0),
        "head_pitch": min(max(head_pitch * head_scale, -1.0), 1.0),
        "head_roll": min(max(head_roll * head_scale, -1.0), 1.0),
    }
