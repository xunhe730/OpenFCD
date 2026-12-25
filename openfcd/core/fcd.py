"""Fast checkerboard demodulation (FCD), adapted from kasper64/pyfcd (MIT).

The code is vendored so that intermediate quantities (carrier amplitudes and
per-carrier phases) are available for masking and unwrapping.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import numpy as np
from numpy.fft import fftfreq, fftshift
from scipy.fft import fft2, ifft2, ifftshift
from skimage.draw import disk
from skimage.measure import label, regionprops

if TYPE_CHECKING:
    from openfcd.core.types import Carrier  # noqa: F401 — type hints only


def periodic_smooth_decompose(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split an image into periodic and smooth components (Moisan, 2011).

    Opposite edges of the periodic component have no intensity jump, which
    suppresses Gibbs ringing in subsequent Fourier-domain processing.

    Returns ``(periodic, smooth)`` with ``u = periodic + smooth``.

    Reference: Moisan (2011), J. Math. Imaging Vision 39(2), 161-179.
    """
    from numpy.fft import fftfreq as _fftfreq
    from numpy.fft import irfft2, rfft2

    H, W = u.shape
    u64 = np.asarray(u, dtype=np.float64)

    v = np.zeros_like(u64)
    v[0, :] -= u64[-1, :] - u64[0, :]
    v[-1, :] += u64[-1, :] - u64[0, :]
    v[:, 0] -= u64[:, -1] - u64[:, 0]
    v[:, -1] += u64[:, -1] - u64[:, 0]

    V = rfft2(v)
    ky = (2 * np.pi * _fftfreq(H))[:, None]
    kx = 2 * np.pi * np.arange(W // 2 + 1) / W
    denom = 2 * np.cos(ky) + 2 * np.cos(kx) - 4.0
    denom[0, 0] = 1.0
    S = V / denom
    S[0, 0] = 0.0
    smooth = irfft2(S, s=(H, W))
    periodic = u64 - smooth
    dtype = u.dtype if np.issubdtype(u.dtype, np.floating) else np.float64
    return periodic.astype(dtype, copy=False), smooth.astype(dtype, copy=False)


@functools.lru_cache(maxsize=8)
def _kspace_axes(shape: tuple) -> tuple:
    return (
        fftshift(fftfreq(shape[0], 1 / (2.0 * np.pi))),
        fftshift(fftfreq(shape[1], 1 / (2.0 * np.pi))),
    )


def pixel2kspace(shape: tuple, pixel_loc: tuple) -> np.ndarray:
    """Return the wavevector (ky, kx), in rad/px, at a pixel of the fftshifted spectrum."""
    ky_axis, kx_axis = _kspace_axes(shape)
    return np.array([ky_axis[pixel_loc[0]], kx_axis[pixel_loc[1]]])


def _peak_blobs(img: np.ndarray, threshold: float, n: int) -> list:
    blob_img = img > threshold
    blob_img[0] = False
    blob_img[-1] = False
    blob_img[:, 0] = False
    blob_img[:, -1] = False
    regions = regionprops(label(blob_img.astype(np.uint8)))
    coords_with_intensity = []
    for r in regions:
        cs = [(img[tuple(c)], tuple(c)) for c in r.coords]
        coords_with_intensity.append(max(cs, key=lambda x: x[0]))
    coords_with_intensity.sort(key=lambda x: -x[0])
    return [c for _, c in coords_with_intensity[:n]]


def find_peaks(img: np.ndarray) -> tuple:
    """Return the (row, col) locations of two carrier peaks in the fftshifted spectrum.

    The two checkerboard carriers appear as two conjugate peak pairs, with
    roughly perpendicular wavevectors of similar magnitude. Their amplitudes
    can differ (for example with a non-square region of interest), so the
    detection threshold is a low 0.15 of the maximum, and the second peak is
    rejected if it is nearly parallel to the first (``|cos| >= 0.73``).

    Raises
    ------
    RuntimeError
        If no such pair of peaks exists.
    """
    spec = fftshift(np.abs(fft2(img - img.mean())))
    ky_axis, kx_axis = _kspace_axes(spec.shape)
    kgrid = np.meshgrid(ky_axis, kx_axis, indexing="ij")
    kmin = 4 * np.pi / min(spec.shape)
    spec = spec * ((kgrid[0] ** 2 + kgrid[1] ** 2) > kmin**2)
    threshold = 0.15 * spec.max()
    peaks = _peak_blobs(spec, threshold, 8)
    if len(peaks) < 2:
        raise RuntimeError(f"Could not find two carrier peaks (found {len(peaks)}).")
    peak_ks = [pixel2kspace(spec.shape, p) for p in peaks]
    peak_amps = [float(spec[p]) for p in peaks]
    peak_mags = [float(np.linalg.norm(k)) for k in peak_ks]
    clusters: list[list[int]] = []
    for i in np.argsort(peak_amps)[::-1]:
        placed = False
        for cl in clusters:
            ref_mag = peak_mags[cl[0]]
            if 0.90 * ref_mag <= peak_mags[i] <= 1.10 * ref_mag:
                cl.append(int(i))
                placed = True
                break
        if not placed:
            clusters.append([int(i)])
    eligible = [c for c in clusters if len(c) >= 2] or clusters
    best_cluster = max(eligible, key=lambda c: sum(peak_amps[i] for i in c))
    primary_i = max(best_cluster, key=lambda i: peak_amps[i])
    primary = peaks[primary_i]
    k_p = peak_ks[primary_i]
    mag_p = peak_mags[primary_i] + 1e-9
    candidates = []
    for i in best_cluster:
        if i == primary_i:
            continue
        cos_sim = abs(float(np.dot(peak_ks[i], k_p)) / (peak_mags[i] * mag_p))
        if cos_sim < 0.73:
            candidates.append(peaks[i])
    if not candidates:
        raise RuntimeError(
            f"Found {len(peaks)} peaks but none perpendicular to the brightest "
            f"carrier with matching |k|; checkerboard may be misaligned or pattern degenerate."
        )
    perp = min(candidates, key=lambda p: abs(float(np.dot(pixel2kspace(spec.shape, p), k_p))))
    return primary, perp


def _peak_mask(shape: tuple, pos: tuple, r: float) -> np.ndarray:
    m = np.zeros(shape, dtype=bool)
    m[disk(pos, r, shape=shape)] = True
    return m


def calculate_carriers(i_ref: np.ndarray) -> list[Carrier]:
    """Detect the two carriers of a checkerboard reference image."""
    from openfcd.core.types import Carrier as _Carrier

    peaks = find_peaks(i_ref)
    krad = float(np.linalg.norm(np.array(peaks[0]) - np.array(peaks[1])) / 2)
    ref_fft = fft2(i_ref)
    carriers = []
    for peak in peaks:
        m = ifftshift(_peak_mask(i_ref.shape, peak, krad))
        ccsgn = np.conj(ifft2(ref_fft * m))
        carriers.append(
            _Carrier(
                pixel_loc=peak,
                k_loc=pixel2kspace(i_ref.shape, peak),
                krad=krad,
                mask=m,
                ccsgn=ccsgn,
            )
        )
    return carriers


def carrier_amplitude(img: np.ndarray, carriers: list[Carrier]) -> np.ndarray:
    """Return the local carrier amplitude, summed over the carriers.

    The amplitude collapses where an opaque body hides the checkerboard.
    """
    img_fft = fft2(img)
    amp = np.zeros(img.shape, dtype=float)
    for c in carriers:
        amp += np.abs(ifft2(img_fft * c.mask))
    return amp


def fcd_phases(
    i_def: np.ndarray, carriers: list[Carrier], unwrap: bool = False
) -> list[np.ndarray]:
    """Return the demodulated phase field of each carrier, in radians."""
    img_fft = fft2(i_def)
    phis = []
    for c in carriers:
        demod = ifft2(img_fft * c.mask) * c.ccsgn
        phi = -np.angle(demod)
        if unwrap:
            from skimage.restoration import unwrap_phase

            phi = unwrap_phase(phi)
        phis.append(phi)
    return phis


def fcd_displacement(
    i_def: np.ndarray, carriers: list[Carrier], unwrap: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Return the apparent displacement ``(u, v)`` in column and row, in pixels."""
    phis = fcd_phases(i_def, carriers, unwrap=unwrap)
    return displacement_from_phases(phis, carriers)


def displacement_from_phases(
    phis: list[np.ndarray], carriers: list[Carrier]
) -> tuple[np.ndarray, np.ndarray]:
    """Solve the two carrier phases for the displacement ``(u, v)``, in pixels."""
    c0, c1 = carriers
    det = c0.k_loc[1] * c1.k_loc[0] - c0.k_loc[0] * c1.k_loc[1]
    u = (c1.k_loc[0] * phis[0] - c0.k_loc[0] * phis[1]) / det
    v = (c0.k_loc[1] * phis[1] - c1.k_loc[1] * phis[0]) / det
    return u, v


def fftinvgrad(fx: np.ndarray, fy: np.ndarray) -> np.ndarray:
    """Integrate a 2D gradient field in the Fourier domain (Wildeman; pyfcd).

    ``fx`` and ``fy`` are the derivatives with respect to column and row, per
    pixel. The result is defined up to an additive constant.
    """
    fx = fx.copy()
    fy = fy.copy()
    size = fx.shape
    imp_x = -0.5 * np.sum(fx[:, 1:-1], axis=1)
    imp_y = -0.5 * np.sum(fy[1:-1, :], axis=0)
    fx_edge = fx[:, [0, -1]].copy()
    fy_edge = fy[[0, -1], :].copy()
    fx[:, 0] = imp_x
    fx[:, -1] = imp_x
    fy[0, :] = imp_y
    fy[-1, :] = imp_y
    mx, my = fx.mean(), fy.mean()
    ky, kx = np.meshgrid(fftfreq(size[0]), fftfreq(size[1]), indexing="ij")
    k2 = kx**2 + ky**2
    if size[1] % 2 == 0:
        kx[:, size[1] // 2] = 0
    if size[0] % 2 == 0:
        ky[size[0] // 2, :] = 0
    fx_hat = fft2(fx)
    fy_hat = fft2(fy)
    k2[0, 0] = 1
    f_hat = (-1j * kx * fx_hat - 1j * ky * fy_hat) / (2.0 * np.pi * k2)
    f = np.real(ifft2(f_hat))
    y, x = np.meshgrid(range(size[0]), range(size[1]), indexing="ij")
    f = f + mx * x + my * y
    f[:, 0] = (4 * f[:, 1] - f[:, 2] - 2 * fx_edge[:, 0]) / 3
    f[:, -1] = (4 * f[:, -2] - f[:, -3] + 2 * fx_edge[:, 1]) / 3
    f[0, :] = (4 * f[1, :] - f[2, :] - 2 * fy_edge[0, :]) / 3
    f[-1, :] = (4 * f[-2, :] - f[-3, :] + 2 * fy_edge[1, :]) / 3
    return f


def carriers_pixel_per_mm(carriers: list[Carrier], checker_cell_mm: float) -> float:
    """Estimate the image scale in px/mm from the detected carriers.

    A checkerboard with cell side p has carriers of magnitude pi*sqrt(2)/p in
    rad/mm. The scale is that value divided by the mean measured magnitude in
    rad/px.
    """
    import math

    k_phys_per_mm = math.pi * math.sqrt(2) / checker_cell_mm
    k_pix = [float(np.linalg.norm(c.k_loc)) for c in carriers]
    return k_phys_per_mm / float(np.mean(k_pix))
