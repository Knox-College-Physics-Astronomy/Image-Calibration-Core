from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple, Union, Iterable
import numpy as np

try:
    import cv2  # noqa: F401  
except ImportError as e:
    raise ImportError("This class requires OpenCV (pip install opencv-python) to be installed.") from e

from astropy.io import fits
from astropy.io.fits import Header, HDUList


Number = Union[int, float, np.number]


@dataclass
class FITSImage:
    """
    Lightweight wrapper for a FITS image with OpenCV-friendly storage.

    Attributes
    ----------
    data : np.ndarray
        Image pixels stored as a C-contiguous NumPy array (dtype=float32 by default).
        This is directly usable with OpenCV (cv2) functions.
    header : Header
        The FITS Header from the selected HDU (typically the first with data).
    path : Optional[str]
        Source file path if loaded from disk.
    shape : Tuple[int, ...]
        Cached shape of the image data.
    """
    data: np.ndarray
    header: Header
    path: Optional[str] = None

    def __post_init__(self):
        
        if not isinstance(self.data, np.ndarray):
            raise TypeError("data must be a NumPy array")
        if self.data.dtype not in (np.float32, np.float64, np.uint16, np.int16, np.uint8, np.int32):
            # Normalize to float32 for robust arithmetic in CV
            self.data = self.data.astype(np.float32, copy=False)
        else:
            # Prefer float32 for later math unless user explicitly wants integers
            if self.data.dtype != np.float32 and np.issubdtype(self.data.dtype, np.floating):
                self.data = self.data.astype(np.float32, copy=False)

        if not self.data.flags["C_CONTIGUOUS"]:
            self.data = np.ascontiguousarray(self.data)

        self.shape: Tuple[int, ...] = tuple(self.data.shape)

    # -------- Constructors --------
    @classmethod
    def from_file(cls, path: str, ext: Optional[int] = None, prefer_float32: bool = True) -> "FITSImage":
        """
        Load a FITS file and create a FITSImage.

        Parameters
        ----------
        path : str
            Path to the FITS file.
        ext : Optional[int]
            HDU index to load. If None, uses the first HDU with non-None .data.
        prefer_float32 : bool
            If True, convert to float32 (recommended for OpenCV ops).

        Returns
        -------
        FITSImage
        """
        with fits.open(path, memmap=False) as hdul:  # type: HDUList
            hdu_idx = cls._select_data_hdu(hdul, ext)
            hdu = hdul[hdu_idx]
            data = hdu.data
            if data is None:
                raise ValueError(f"No image data found in HDU {hdu_idx} for file {path}")

            # FITS often stores images with NaNs; normalize dtype and NaNs
            data = np.array(data, copy=False)  # ensure ndarray
            if prefer_float32 and data.dtype != np.float32:
                data = data.astype(np.float32, copy=False)

            # Replace +/-inf with NaN, keep NaNs (OpenCV math will propagate)
            if np.issubdtype(data.dtype, np.floating):
                np.nan_to_num(data, copy=False, nan=np.nan, posinf=np.nan, neginf=np.nan)

            header = hdu.header.copy()
            return cls(data=data, header=header, path=path)

    @staticmethod
    def _select_data_hdu(hdul: HDUList, ext: Optional[int]) -> int:
        if ext is not None:
            if ext < 0 or ext >= len(hdul):
                raise IndexError(f"Requested ext={ext} out of range (0..{len(hdul)-1})")
            if hdul[ext].data is None:
                raise ValueError(f"HDU {ext} has no data.")
            return ext
        # Pick the first HDU with data
        for i, h in enumerate(hdul):
            if getattr(h, "data", None) is not None:
                return i
        raise ValueError("No HDU with image data found.")

    # -------- Accessors --------
    def as_opencv(self) -> np.ndarray:
        """Return the underlying array (OpenCV-ready)."""
        return self.data

    def copy(self) -> "FITSImage":
        """Deep copy of the image and header."""
        return FITSImage(data=self.data.copy(), header=self.header.copy(), path=self.path)

    
    def average(self) -> float:
        
        return self.data.mean()
    
    # -------- FITS export --------
    def to_fits(self, path: str, overwrite: bool = False) -> None:
        """
        Save the current image + header back to a FITS file.

        Notes
        -----
        - Converts float32 back to float32 in FITS (BITPIX=-32). If you need a
          different dtype, cast `self.data` before calling.
        """
        hdu = fits.PrimaryHDU(data=self.data, header=self.header)
        hdul = fits.HDUList([hdu])
        hdul.writeto(path, overwrite=overwrite)

    # -------- Shape validator --------
    def _require_same_shape(self, other: "FITSImage") -> None:
        if self.shape != other.shape:
            raise ValueError(f"Shape mismatch: {self.shape} vs {other.shape}")
    
    def normalized(
    self,
    *,
    clip: bool = True,
    dtype: np.dtype = np.float32
) -> "FITSImage":
        """
        Return a new FITSImage whose pixel values are normalized to [0, 1]
        based on this image's own min/max.

        Parameters
        ----------
        clip : bool, default=True
            If True, clip values outside [min, max] before normalization.
        dtype : np.dtype, default=np.float32
            Output array dtype.

        Returns
        -------
        FITSImage
            A new FITSImage with data scaled to [0, 1].
        """
        data = np.asarray(self.data, dtype=np.float32)

        # Ignore NaNs when computing range
        min_val = 0
        max_val = np.nanmax(data)

        if np.isclose(max_val, min_val, equal_nan=True):
            norm_data = np.zeros_like(data, dtype=dtype)
        else:
            if clip:
                data = np.clip(data, min_val, max_val)
            norm_data = (data - min_val) / (max_val - min_val)
            norm_data = norm_data.astype(dtype, copy=False)

        # Copy header but note normalization
        header = self.header.copy()
        header.add_history(f"Normalized to [0,1] using min={min_val:.6g}, max={max_val:.6g}")

        return FITSImage(data=norm_data, header=header, path=self.path)

    # -------- Arithmetic helpers --------
    @staticmethod
    def _safe_divide(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Element-wise divide with zero/NaN safety, returning float32."""
        a = a.astype(np.float32, copy=False)
        b = b.astype(np.float32, copy=False)
        out = np.empty_like(a, dtype=np.float32)
        # Avoid warnings; where b==0 set result to NaN
        np.divide(a, b, out=out, where=(b != 0))
        out[~np.isfinite(out)] = np.nan
        return out

    @staticmethod
    def _binary_op(
        lhs: "FITSImage",
        rhs: Union["FITSImage", Number],
        op: str
    ) -> "FITSImage":
        if isinstance(rhs, FITSImage):
            lhs._require_same_shape(rhs)
            a = lhs.data
            b = rhs.data
        else:
            a = lhs.data
            b = rhs

        if op == "add":
            result = a + b
        elif op == "sub":
            result = a - b
        elif op == "rsub":
            result = b - a  # when scalar/image is on the left
        elif op == "div":
            if isinstance(rhs, FITSImage):
                result = FITSImage._safe_divide(a, b)
            else:
                # scalar division
                result = FITSImage._safe_divide(a, np.asarray(b, dtype=np.float32))
        elif op == "rdiv":
            # scalar / image
            result = FITSImage._safe_divide(np.asarray(rhs, dtype=np.float32), a)
        else:
            raise ValueError(f"Unknown op: {op}")

        # Keep header of lhs by default; you can add provenance keys if desired
        hdr = lhs.header.copy()
        return FITSImage(data=result.astype(np.float32, copy=False), header=hdr, path=None)

    # -------- Operator overloading (new objects) --------
    def __add__(self, other: Union["FITSImage", Number]) -> "FITSImage":
        return self._binary_op(self, other, "add")

    def __radd__(self, other: Number) -> "FITSImage":
        return self._binary_op(self, other, "add")

    def __sub__(self, other: Union["FITSImage", Number]) -> "FITSImage":
        return self._binary_op(self, other, "sub")

    def __rsub__(self, other: Number) -> "FITSImage":
        return self._binary_op(self, other, "rsub")

    def __truediv__(self, other: Union["FITSImage", Number]) -> "FITSImage":
        return self._binary_op(self, other, "div")

    def __rtruediv__(self, other: Number) -> "FITSImage":
        return self._binary_op(self, other, "rdiv")

    # -------- In-place operators (mutate this image) --------
    def __iadd__(self, other: Union["FITSImage", Number]) -> "FITSImage":
        if isinstance(other, FITSImage):
            self._require_same_shape(other)
            np.add(self.data, other.data, out=self.data, casting="unsafe")
        else:
            np.add(self.data, other, out=self.data, casting="unsafe")
        return self

    def __isub__(self, other: Union["FITSImage", Number]) -> "FITSImage":
        if isinstance(other, FITSImage):
            self._require_same_shape(other)
            np.subtract(self.data, other.data, out=self.data, casting="unsafe")
        else:
            np.subtract(self.data, other, out=self.data, casting="unsafe")
        return self

    def __itruediv__(self, other: Union["FITSImage", Number]) -> "FITSImage":
        if isinstance(other, FITSImage):
            self._require_same_shape(other)
            self.data[:] = self._safe_divide(self.data, other.data)
        else:
            self.data[:] = self._safe_divide(self.data, np.asarray(other, dtype=np.float32))
        return self

    # -------- Convenience --------
    def minmax(self) -> Tuple[float, float]:
        """Return (min, max) ignoring NaNs."""
        return float(np.nanmin(self.data)), float(np.nanmax(self.data))

    def stats(self) -> dict:
        """Basic statistics ignoring NaNs."""
        d = self.data
        return {
            "shape": self.shape,
            "dtype": str(d.dtype),
            "nan_count": int(np.isnan(d).sum()) if np.issubdtype(d.dtype, np.floating) else 0,
            "min": float(np.nanmin(d)) if d.size else float("nan"),
            "max": float(np.nanmax(d)) if d.size else float("nan"),
            "mean": float(np.nanmean(d)) if d.size else float("nan"),
            "std": float(np.nanstd(d)) if d.size else float("nan"),
        }

    
    
    
    
    
    
    @staticmethod
    def reduce(
        images: Sequence[Union["FITSImage", np.ndarray]],
        func: Union[str, Callable[[np.ndarray], float]] = "mean",
        *,
        weights: Optional[Union[np.ndarray, Sequence[float]]] = None,
        nan_policy: str = "omit",     # 'omit' or 'propagate'
        dtype: np.dtype = np.float32,
        sigma: float = 3.0,           # for sigma-clip variants
        max_iter: int = 5,            # for sigma-clip variants
        header_policy: str = "first"  # 'first' | 'none' | 'merge' (placeholder)
    ) -> "FITSImage":
        """
        Pixel-wise reduction across multiple images into a single image.

        Parameters
        ----------
        images : sequence of FITSImage or np.ndarray
            All images must share the same shape. NaNs are supported.
        func : str or callable
            Built-ins: 'mean', 'median', 'min', 'max', 'sum',
                       'wmean' (requires weights),
                       'sigma_clip_mean' (uses sigma & max_iter).
            If callable, it must accept a 1D np.ndarray of pixel samples and
            return a scalar.
        weights : array-like or per-image weights
            - If 1D length N: per-image weights.
            - If shape (N, H, W): per-pixel weights.
        nan_policy : 'omit' or 'propagate'
            - 'omit': ignore NaNs when reducing (recommended).
            - 'propagate': if any NaN present in a pixel stack, result is NaN.
        dtype : output dtype (default float32)
        sigma, max_iter : parameters for 'sigma_clip_mean'.
        header_policy : how to choose the output header. Currently:
            - 'first' -> copy first image header
            - 'none'  -> empty header
            ('merge' is a placeholder for future logic)

        Returns
        -------
        FITSImage
        """
        if len(images) == 0:
            raise ValueError("No images provided for reduction.")

        # Normalize inputs to arrays and validate shapes
        arrays = []
        headers = []
        for im in images:
            if isinstance(im, FITSImage):
                arrays.append(im.data)
                headers.append(im.header)
            else:
                arrays.append(np.asarray(im))
                headers.append(None)

        shape0 = arrays[0].shape
        if any(a.shape != shape0 for a in arrays):
            raise ValueError(f"All images must have the same shape; got {[a.shape for a in arrays]}")

        # Stack as (N, H, W) for vectorized reduction
        stack = np.stack(arrays, axis=0).astype(np.float32, copy=False)  # (N, H, W)

        # Handle nan_policy
        if nan_policy not in ("omit", "propagate"):
            raise ValueError("nan_policy must be 'omit' or 'propagate'.")

        # Prepare weights (optional)
        if weights is not None:
            w = np.asarray(weights)
            if w.ndim == 1:
                if w.shape[0] != stack.shape[0]:
                    raise ValueError("Per-image weights length must match number of images.")
                w = w[:, None, None]  # broadcast to (N,1,1)
            elif w.shape != stack.shape:
                raise ValueError(f"Per-pixel weights must have shape {stack.shape}, got {w.shape}")
            # Zero-out weights where values are NaN if 'omit'
            if nan_policy == "omit":
                w = np.where(np.isnan(stack), 0.0, w)
        else:
            w = None

        def reduce_mean(s: np.ndarray) -> np.ndarray:
            if nan_policy == "omit":
                return np.nanmean(s, axis=0, dtype=np.float32)
            return np.mean(s, axis=0, dtype=np.float32)

        def reduce_median(s: np.ndarray) -> np.ndarray:
            if nan_policy == "omit":
                return np.nanmedian(s, axis=0)
            return np.median(s, axis=0)

        def reduce_min(s: np.ndarray) -> np.ndarray:
            if nan_policy == "omit":
                # Replace NaNs by +inf so they don't affect min
                s2 = np.where(np.isnan(s), np.inf, s)
                out = np.min(s2, axis=0)
                out[np.isinf(out)] = np.nan
                return out
            return np.min(s, axis=0)

        def reduce_max(s: np.ndarray) -> np.ndarray:
            if nan_policy == "omit":
                # Replace NaNs by -inf so they don't affect max
                s2 = np.where(np.isnan(s), -np.inf, s)
                out = np.max(s2, axis=0)
                out[np.isinf(out)] = np.nan
                return out
            return np.max(s, axis=0)

        def reduce_sum(s: np.ndarray) -> np.ndarray:
            if nan_policy == "omit":
                return np.nansum(s, axis=0, dtype=np.float32)
            return np.sum(s, axis=0, dtype=np.float32)

        def reduce_wmean(s: np.ndarray, wts: np.ndarray) -> np.ndarray:
            if wts is None:
                raise ValueError("weights are required for 'wmean'.")
            if nan_policy == "omit":
                s_ = np.where(np.isnan(s), 0.0, s)
                num = np.sum(wts * s_, axis=0, dtype=np.float32)
                den = np.sum(wts * (~np.isnan(stack)).astype(np.float32), axis=0, dtype=np.float32)
            else:
                num = np.sum(wts * s, axis=0, dtype=np.float32)
                den = np.sum(wts, axis=0, dtype=np.float32)
            out = np.divide(num, den, out=np.full(shape0, np.nan, np.float32), where=(den != 0))
            return out

        def reduce_sigma_clip_mean(s: np.ndarray) -> np.ndarray:
            mask = np.isnan(s) if nan_policy == "omit" else np.zeros_like(s, dtype=bool)
            # Work on copies so we don't mutate original stack
            valid = ~mask
            cur = s.copy()
            for _ in range(max_iter):
                # mean & std over valid samples
                with np.errstate(invalid="ignore"):
                    mean = np.nanmean(np.where(valid, cur, np.nan), axis=0)
                    std = np.nanstd (np.where(valid, cur, np.nan), axis=0)
                if np.all(~np.isfinite(mean)):
                    break
                # flag outliers
                with np.errstate(invalid="ignore"):
                    dev = np.abs(cur - mean)
                    new_mask = dev > (sigma * std)
                # combine with prior mask
                new_valid = valid & ~new_mask
                if np.array_equal(new_valid, valid):
                    break
                valid = new_valid
            with np.errstate(invalid="ignore"):
                out = np.nanmean(np.where(valid, cur, np.nan), axis=0).astype(np.float32)
            return out

        if isinstance(func, str):
            key = func.lower()
            if key in ("mean", "avg"):
                out = reduce_mean(stack)
            elif key == "median":
                out = reduce_median(stack)
            elif key == "min":
                out = reduce_min(stack)
            elif key == "max":
                out = reduce_max(stack)
            elif key == "sum":
                out = reduce_sum(stack)
            elif key in ("wmean", "weighted_mean"):
                out = reduce_wmean(stack, w)
            elif key in ("sigma_clip_mean", "sigmaclip_mean", "sc_mean"):
                out = reduce_sigma_clip_mean(stack)
            else:
                raise ValueError(f"Unknown reduction func '{func}'.")
        else:
            # Generic callable per-pixel (slower, but flexible)
            # Flatten H,W to one axis and apply per column
            N, H, W = stack.shape
            flat = stack.reshape(N, H * W)
            out_flat = np.empty(H * W, dtype=np.float32)
            for i in range(H * W):
                col = flat[:, i]
                if nan_policy == "omit":
                    col = col[~np.isnan(col)]
                out_flat[i] = np.float32(np.nan if col.size == 0 else func(col))
            out = out_flat.reshape(H, W)

        # Header handling
        if header_policy == "first" and any(h is not None for h in headers):
            header: Header = next(h for h in headers if h is not None).copy()
            # provenance breadcrumbs
            header.add_history(f"Reduced {len(images)} frames using '{func}'.")
        else:
            header = Header()

        return FITSImage(data=out.astype(dtype, copy=False), header=header, path=None)
    
    
    



























def generate_linear_representation(
    images: Sequence[FITSImage],
    header_key: str = "EXPTIME",
    *,
    nan_policy: str = "omit"
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Perform per-pixel linear regression of image data vs. a numeric FITS header value.

    Parameters
    ----------
    images : Sequence[FITSImage]
        List of FITSImage objects (all must share same shape).
    header_key : str
        FITS header key whose numeric value is the independent variable (x).
    nan_policy : str
        'omit' -> ignore NaNs in regression
        'propagate' -> if any NaN in a pixel stack, result is NaN

    Returns
    -------
    slope : np.ndarray
        Per-pixel slope (m) array, same shape as image.
    intercept : np.ndarray
        Per-pixel intercept (b) array, same shape as image.

    Notes
    -----
    This computes least-squares fits of form y = m*x + b
    for each pixel, where:
        - x = header[header_key]
        - y = pixel intensity in each image.
    """

    if len(images) < 2:
        raise ValueError("At least two images are required to fit a line.")

    # Extract x values from headers
    x_vals = []
    for img in images:
        try:
            x = float(img.header[header_key])
        except KeyError:
            raise KeyError(f"Header key '{header_key}' not found in {img.path}")
        except Exception as e:
            raise ValueError(f"Could not convert header {header_key} to float: {e}")
        x_vals.append(x)
    x_vals = np.asarray(x_vals, dtype=np.float32)

    # Stack image data -> shape (N, H, W)
    data_stack = np.stack([im.data for im in images], axis=0).astype(np.float32)

    if any(im.shape != images[0].shape for im in images):
        raise ValueError("All images must have identical shapes.")

    # Compute linear regression coefficients
    # y = m*x + b
    # m = cov(x,y) / var(x)
    # b = mean(y) - m*mean(x)

    x_mean = np.mean(x_vals)
    x_var = np.var(x_vals)
    if x_var == 0:
        raise ValueError("All x values are identical; cannot fit a line.")

    # Mean over stack axis (axis=0)
    y_mean = np.nanmean(data_stack, axis=0) if nan_policy == "omit" else np.mean(data_stack, axis=0)

    # Compute covariance term efficiently
    xm = x_vals[:, None, None] - x_mean
    ym = data_stack - y_mean
    if nan_policy == "omit":
        mask = np.isnan(ym)
        xm_masked = np.where(mask, 0.0, xm)
        ym_masked = np.where(mask, 0.0, ym)
        cov_xy = np.sum(xm_masked * ym_masked, axis=0) / np.sum(~mask, axis=0).clip(min=1)
    else:
        cov_xy = np.mean(xm * ym, axis=0)

    slope = cov_xy / x_var
    intercept = y_mean - slope * x_mean

    return slope.astype(np.float32), intercept.astype(np.float32)


def evaluate_linear_model(
    slope: np.ndarray,
    intercept: np.ndarray,
    x_value: Union[float, int]
) -> np.ndarray:
    """
    Evaluate per-pixel linear model y = m*x + b at a given x_value.

    Parameters
    ----------
    slope : np.ndarray
        Per-pixel slope (m).
    intercept : np.ndarray
        Per-pixel intercept (b).
    x_value : float
        Independent variable to evaluate at.

    Returns
    -------
    result : np.ndarray
        Image array of predicted pixel intensities.
    """
    if slope.shape != intercept.shape:
        raise ValueError(f"Shape mismatch: slope {slope.shape}, intercept {intercept.shape}")
    return (slope * x_value + intercept).astype(np.float32)



def normalize_fits(
    fits_input: Union[FITSImage, str],
    *,
    clip: bool = True,
    dtype: np.dtype = np.float32
) -> np.ndarray:
    """
    Normalize FITS image data to [0, 1] based on its own min/max.

    Parameters
    ----------
    fits_input : FITSImage or str
        Either a FITSImage instance or a path to a FITS file.
    clip : bool
        If True, clips values outside [min, max] before normalization.
    dtype : np.dtype
        Output array dtype (default float32).

    Returns
    -------
    norm_data : np.ndarray
        Normalized image array in [0, 1].
    """
    # Load if given a path
    if isinstance(fits_input, str):
        img = FITSImage.from_file(fits_input)
    elif isinstance(fits_input, FITSImage):
        img = fits_input
    else:
        raise TypeError("fits_input must be a FITSImage or file path string")

    data = np.asarray(img.data, dtype=np.float32)

    # Ignore NaNs in range calculation
    min_val = np.nanmin(data)
    max_val = np.nanmax(data)

    if np.isclose(max_val, min_val, equal_nan=True):
        # Avoid division by zero: return zeros
        return np.zeros_like(data, dtype=dtype)

    # Optionally clip to [min, max]
    if clip:
        data = np.clip(data, min_val, max_val)

    # Normalize to [0, 1]
    norm_data = (data - min_val) / (max_val - min_val)
    return norm_data.astype(dtype, copy=False)
