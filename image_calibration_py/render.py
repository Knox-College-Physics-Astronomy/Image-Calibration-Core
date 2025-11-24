import numpy as np
import cv2
from typing import Optional, Tuple, Union

try:
    from astropy.io.fits import Header  # only for type hints; not required at runtime
except Exception:
    Header = object  # fallback for hints

# Minimal protocol so this also works if you pass just a NumPy array
class _HasData:
    data: np.ndarray

def show_fitsimage(
    img: Union[_HasData, np.ndarray],
    *,
    window: str = "FITS",
    stretch: str = "linear",        # 'linear' | 'log' | 'asinh' | 'sqrt'
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    percent: Optional[Tuple[float, float]] = (1, 99),  # percentile clip; set to None to disable
    gamma: float = 1.0,             # display gamma (1.0 = none)
    cmap: Optional[str] = "gray",   # None | 'gray' | 'viridis' | 'turbo' | 'inferno' | 'plasma' | 'magma' (subset)
    resize_to: Optional[Tuple[int, int]] = None,  # (width, height); None = no resize
    wait: bool = True               # call cv2.waitKey(0)
) -> np.ndarray:
    """
    Render a FITSImage (or array) to the screen using OpenCV.

    Returns the displayed 8-bit BGR image (after stretch/colormap), which you can reuse in GUIs.
    """
    # Extract ndarray
    arr = img.data if hasattr(img, "data") else np.asarray(img)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D (grayscale) or 3D array; got shape {arr.shape}")

    # If it's multi-plane (e.g., HxWxC), convert to a single channel by mean
    if arr.ndim == 3 and arr.shape[2] != 1:
        arr = np.nanmean(arr, axis=2)

    arr = arr.astype(np.float32, copy=False)
    # Choose display limits
    work = arr.copy()
    # Replace inf with nan so they’re ignored in stats
    work[~np.isfinite(work)] = np.nan

    if percent is not None and (vmin is None or vmax is None):
        lo, hi = np.nanpercentile(work, percent)
        vmin = lo if vmin is None else vmin
        vmax = hi if vmax is None else vmax

    if vmin is None:
        vmin = float(np.nanmin(work)) if np.isfinite(work).any() else 0.0
    if vmax is None:
        vmax = float(np.nanmax(work)) if np.isfinite(work).any() else 1.0
    if vmax <= vmin:
        vmax = vmin + 1e-6  # avoid /0

    # Normalize to [0,1]
    norm = (arr - vmin) / (vmax - vmin)
    norm = np.clip(norm, 0.0, 1.0)

    # Stretch
    s = stretch.lower()
    if s == "linear":
        stretched = norm
    elif s == "log":
        # gentle log—avoid log(0)
        stretched = np.log1p(1000.0 * norm) / np.log1p(1000.0)
    elif s == "asinh":
        # good for astro: preserves highlights but lifts shadows
        a = 10.0  # scale factor; tweak as desired
        stretched = np.arcsinh(a * norm) / np.arcsinh(a)
    elif s == "sqrt":
        stretched = np.sqrt(norm)
    else:
        raise ValueError(f"Unknown stretch: {stretch}")

    # Gamma (display gamma)
    if gamma and gamma != 1.0:
        inv = 1.0 / float(gamma)
        stretched = np.power(stretched, inv, where=np.isfinite(stretched))

    # Convert to 8-bit
    img8 = np.clip(stretched * 255.0, 0, 255).astype(np.uint8)

    # Colormap → BGR for OpenCV display
    cmap_map = {
        None: None,
        "gray": cv2.COLORMAP_BONE,     # BONE looks nice; still grayscale-ish
        "viridis": cv2.COLORMAP_VIRIDIS,
        "turbo": getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET),  # fallback if Turbo missing
        "inferno": cv2.COLORMAP_INFERNO,
        "plasma": cv2.COLORMAP_PLASMA,
        "magma": cv2.COLORMAP_MAGMA,
    }
    if cmap not in cmap_map:
        raise ValueError(f"Unsupported cmap '{cmap}'. Try: {list(cmap_map.keys())}")

    if cmap is None:
        bgr = cv2.cvtColor(img8, cv2.COLOR_GRAY2BGR)
    elif cmap == "gray":
        # Use BONE (grayscale-ish). If you want pure gray, skip applyColorMap:
        # bgr = cv2.cvtColor(img8, cv2.COLOR_GRAY2BGR)
        bgr = cv2.applyColorMap(img8, cmap_map[cmap])
    else:
        bgr = cv2.applyColorMap(img8, cmap_map[cmap])

    # Optional resize for on-screen viewing
    if resize_to is not None:
        w, h = resize_to
        bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)

    # Show
    cv2.imshow(window, bgr)
    if wait:
        cv2.waitKey(0)
        cv2.destroyWindow(window)

    return bgr
