"""
saxsprocessor.sasview2d  -  make SasView 2D .dat files small enough to open and fit.
(formerly sasview2d_reduce.py; `import saxsprocessor.sasview2d as R` gives the same functions)

Works on the 2D ASCII files written by SAXSProcessor.export_sasview
("Data columns Qx - Qy - I(Qx,Qy)" + "ASCII data", one line per detector pixel),
and is also used inside SAXSProcessor.export_sasview (options binning / roi /
q_range / sectors / stride).

Three reduction tools, applied in this order:

1. binning=n        n x n blocks of detector pixels -> one point.
                    I  = mean of the unmasked pixels in the block,
                    qx, qy = mean of their q values,
                    dI = sqrt(sum of counts) / n_unmasked  (Poisson; at least 1 count),
                    a block with more than `max_masked_fraction` masked pixels is dropped.
2. ROI              roi=(qx_min, qx_max, qy_min, qy_max)   rectangular box, all quadrants
                    q_range=(qmin, qmax)                    ring in |q| = sqrt(qx^2 + qy^2)
3. slicing          sectors=[(chi0, half_width), ...]      azimuthal slices (degrees, chi measured
                                                            from +qx towards +qy); `mirror=True` also keeps
                                                            the opposite sector chi0 + 180 (centrosymmetric pattern)
                    stride=k                                keep every k-th point along both detector axes

Output layouts:
  "sasview" (default): a full rectangle of the (binned) detector grid, 9 columns
        Qx Qy I err(I) Qz SigmaQx SigmaQy fSubS Mask; points that are masked or outside
        the ROI / sectors have Mask = 1 (written as I = 0, err = 1) and are ignored.
        SasView's 2D reader needs a full rectangle: it rebuilds the image as rows x columns,
        and a file with points removed (as after a q cut) fails to open, or opens as 1D.
  "compact" (--compact): only the kept points, 4 columns Qx Qy I err(I). Smallest file,
        reads with np.loadtxt or load_sasmodels() below, but not in the SasView GUI.

Command line (one file or a whole folder of .dat):

    saxsprocessor-reduce2d orange_40_frame059.dat --bin 4 --qrange 0 0.05
    saxsprocessor-reduce2d raw_dat_folder --bin 4 --qrange 0 0.05 --sector 0 30 --out reduced
    saxsprocessor-reduce2d orange_40_frame059.dat --bin 2 --roi -0.05 0.05 -0.03 0.01

Anirban Mandal, LPS Orsay, December 2026
"""
import argparse
import glob
import os
import time

import numpy as np

HEADER3 = "Data columns Qx - Qy - I(Qx,Qy)"
HEADER4 = "Data columns Qx - Qy - I(Qx,Qy) - err(I)"


# --------------------------------------------------------------------------- reading
def read_dat2d(path, shape=None):
    """Read a SasView 2D ASCII file.

    Returns a dict with 2D arrays qx, qy, I (and dI if the file has a 4th column;
    points flagged in a Mask column come back as I = NaN),
    on the detector pixel grid when the grid can be recognised (one file line per pixel,
    row by row, as written by SAXSProcessor), otherwise 1D arrays and grid=False.
    """
    import pandas as pd
    with open(path) as fh:
        skip = 0
        for line in fh:
            try:
                [float(v) for v in line.split()]
                break
            except ValueError:
                skip += 1
    a = pd.read_csv(path, sep=r"\s+", header=None, skiprows=skip, engine="c",
                    dtype=np.float64).to_numpy()
    I = a[:, 2].copy()
    if a.shape[1] >= 9:                       # NIST/SasView layout: column 9 = Mask (1 = excluded)
        I[a[:, 8] != 0] = np.nan
    out = {"qx": a[:, 0], "qy": a[:, 1], "I": I,
           "dI": a[:, 3] if a.shape[1] > 3 else None, "grid": False}
    if shape is False:                        # caller does not want the grid
        return out
    if shape is None:
        shape = _guess_shape(out["qx"], out["qy"])
    if shape is not None and shape[0] * shape[1] == len(a):
        for k in ("qx", "qy", "I", "dI"):
            if out[k] is not None:
                out[k] = out[k].reshape(shape)
        out["grid"] = True
    return out


def _guess_shape(qx, qy):
    """Row length = distance between the jumps where qx goes back to the start of a row
    (rows of pixels written one after the other, qx running fastest)."""
    dqx = np.diff(qx)
    step = np.median(dqx[:1000])
    if step == 0:
        return None
    jumps = np.where(np.sign(dqx) != np.sign(step))[0]
    jumps = jumps[np.abs(dqx[jumps]) > 10 * abs(step)]
    if len(jumps) < 2:
        return None
    ncol = jumps[0] + 1
    if len(qx) % ncol or not np.all(np.diff(jumps) == ncol):
        return None
    return (len(qx) // ncol, ncol)


# --------------------------------------------------------------------------- binning
def bin_pixels(qx, qy, I, n, dI=None, max_masked_fraction=0.5):
    """n x n block binning on the detector grid (2D arrays). NaN = masked pixel.

    Edge rows/columns that do not fill a whole block are dropped.
    Returns qx, qy, I, dI as 2D arrays of shape (ny//n, nx//n).
    """
    if n == 1:
        if dI is None:
            dI = np.sqrt(np.maximum(I, 1.0))
            dI[np.isnan(I)] = np.nan
        return qx, qy, I, dI
    ny, nx = (I.shape[0] // n) * n, (I.shape[1] // n) * n

    def blocks(a):
        return a[:ny, :nx].reshape(ny // n, n, nx // n, n)

    Ib = blocks(I)
    valid = np.isfinite(Ib)
    nvalid = valid.sum(axis=(1, 3))
    s = np.where(valid, Ib, 0.0).sum(axis=(1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        Imean = s / nvalid
        if dI is None:                                   # Poisson on the summed counts
            dImean = np.sqrt(np.maximum(s, 1.0)) / nvalid
        else:                                            # propagate given errors
            dImean = np.sqrt(np.where(valid, blocks(dI) ** 2, 0.0).sum(axis=(1, 3))) / nvalid
        # q of the block = mean over its unmasked pixels (centre of the block if all masked)
        qxb = np.where(valid, blocks(qx), 0.0).sum(axis=(1, 3)) / nvalid
        qyb = np.where(valid, blocks(qy), 0.0).sum(axis=(1, 3)) / nvalid
    allq = nvalid == 0
    qxb[allq] = blocks(qx).mean(axis=(1, 3))[allq]
    qyb[allq] = blocks(qy).mean(axis=(1, 3))[allq]
    bad = nvalid < (1.0 - max_masked_fraction) * n * n
    Imean[bad] = np.nan
    dImean[bad] = np.nan
    return qxb, qyb, Imean, dImean


# --------------------------------------------------------------------------- ROI + slicing
def keep_mask(qx, qy, I, roi=None, q_range=None, sectors=None, mirror=True, drop_masked=True):
    """Boolean array, True for the points kept by the ROI and the sector slicing."""
    keep = np.ones(np.shape(qx), dtype=bool)
    if roi is not None:
        x0, x1, y0, y1 = roi
        keep &= (qx >= x0) & (qx <= x1) & (qy >= y0) & (qy <= y1)
    if q_range is not None:
        qmin, qmax = q_range
        q = np.hypot(qx, qy)
        keep &= (q >= max(qmin, 0.0)) & (q <= qmax)
    if sectors:
        chi = np.degrees(np.arctan2(qy, qx))
        insec = np.zeros(np.shape(qx), dtype=bool)
        for chi0, half in sectors:
            for c in ([chi0, chi0 + 180.0] if mirror else [chi0]):
                insec |= np.abs((chi - c + 180.0) % 360.0 - 180.0) <= half
        keep &= insec
    if drop_masked:
        keep &= np.isfinite(I)
    return keep


def _stride(arrays, stride):
    if stride <= 1:
        return arrays
    sl = (slice(None, None, stride),) * np.ndim(arrays[0])
    return [a[sl] if a is not None else None for a in arrays]


def select(qx, qy, I, dI=None, roi=None, q_range=None, sectors=None, mirror=True,
           stride=1, drop_masked=True):
    """Compact selection: flat qx, qy, I, dI of the kept points only."""
    qx, qy, I, dI = _stride([qx, qy, I, dI], stride)
    if dI is None:
        dI = np.sqrt(np.maximum(I, 1.0))
    keep = keep_mask(qx, qy, I, roi, q_range, sectors, mirror, drop_masked)
    return qx[keep], qy[keep], I[keep], dI[keep]


def select_rectangle(qx, qy, I, dI=None, roi=None, q_range=None, sectors=None, mirror=True,
                     stride=1, drop_masked=True):
    """Same selection as `select`, but keeps the data on a complete rectangle of the
    (binned) detector grid: the smallest box of rows and columns that holds every kept
    point. Points of the box that are not kept (masked, outside the ROI or the sectors)
    are returned with excluded=True. This is what SasView's 2D reader (red2d_reader) needs:
    it rebuilds the image as rows x columns and fails on a file that is not a full rectangle.
    Returns 2D arrays qx, qy, I, dI, excluded."""
    if np.ndim(I) != 2:
        raise ValueError("rectangular output needs the data on the detector grid (2D arrays)")
    qx, qy, I, dI = _stride([qx, qy, I, dI], stride)
    if dI is None:
        dI = np.sqrt(np.maximum(I, 1.0))
    keep = keep_mask(qx, qy, I, roi, q_range, sectors, mirror, drop_masked=True)
    if not keep.any():
        raise ValueError("no point left after ROI / slicing")
    rows, cols = np.where(keep.any(axis=1))[0], np.where(keep.any(axis=0))[0]
    box = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
    return qx[box], qy[box], I[box], dI[box], ~keep[box]


# --------------------------------------------------------------------------- writing
HEADER9 = ("Data columns Qx - Qy - I(Qx,Qy) - err(I) - Qz - SigmaQx - SigmaQy"
           " - fSubS(beam stop shadow) - Mask")


def write_dat2d(path, qx, qy, I, dI=None, excluded=None, fmt="%.6e"):
    """Write SasView 2D ASCII.

    excluded=None : 3 columns (no dI) or 4 columns (Qx Qy I err), one line per point.
    excluded=bool array : 9-column NIST/SasView layout with a Mask column (1 = excluded);
                          excluded points are written with I = 0, err = 1 and are ignored
                          by SasView and by sasmodels.data.load_data.
    """
    qx, qy, I = (np.ravel(a) for a in (qx, qy, I))
    if excluded is not None:
        ex = np.ravel(excluded).astype(bool) | ~np.isfinite(I)
        dI = np.sqrt(np.maximum(I, 1.0)) if dI is None else np.ravel(dI)
        I = np.where(ex, 0.0, I)
        dI = np.where(ex, 1.0, dI)
        z = np.zeros_like(qx)
        data = np.column_stack((qx, qy, I, dI, z, z, z, np.ones_like(qx), ex.astype(float)))
        header = HEADER9
        fmts = [fmt] * 4 + ["%g"] * 5
    elif dI is None:
        data, header, fmts = np.column_stack((qx, qy, I)), HEADER3, fmt
    else:
        data, header, fmts = np.column_stack((qx, qy, I, np.ravel(dI))), HEADER4, fmt
    np.savetxt(path, data, fmt=fmts, header=header + "\nASCII data", comments="")
    return path


# --------------------------------------------------------------------------- one call
def reduce_arrays(qx, qy, I, dI=None, binning=1, roi=None, q_range=None, sectors=None,
                  mirror=True, stride=1, drop_masked=True, max_masked_fraction=0.5,
                  layout="sasview"):
    """Binning (needs 2D grid arrays), then ROI, slicing and stride.

    layout="sasview" : returns qx, qy, I, dI, excluded on a full rectangle (opens in SasView)
    layout="compact" : returns qx, qy, I, dI, None with only the kept points
    """
    if binning > 1:
        if np.ndim(I) != 2:
            raise ValueError("binning needs the data on the detector grid (2D arrays)")
        if dI is not None:
            # errors that are just Poisson of the pixel counts (sqrt(max(I,1)), as written by
            # this module) are recomputed from the summed counts instead of propagated:
            # propagating the floor of 1 count per empty pixel would overestimate them
            f = np.isfinite(I)
            if np.allclose(dI[f], np.sqrt(np.maximum(I[f], 1.0)), rtol=1e-5):
                dI = None
        qx, qy, I, dI = bin_pixels(qx, qy, I, binning, dI=dI,
                                   max_masked_fraction=max_masked_fraction)
    kw = dict(roi=roi, q_range=q_range, sectors=sectors, mirror=mirror, stride=stride)
    if layout == "sasview":
        return select_rectangle(qx, qy, I, dI, **kw)
    if layout == "compact":
        return (*select(qx, qy, I, dI, drop_masked=drop_masked, **kw), None)
    raise ValueError("layout must be 'sasview' or 'compact'")


def reduction_tag(binning=1, roi=None, q_range=None, sectors=None, stride=1):
    parts = []
    if binning > 1:
        parts.append(f"bin{binning}")
    if q_range is not None:
        parts.append(f"q{q_range[1]:g}")
    if roi is not None:
        parts.append("roi")
    if sectors:
        parts.append("sec" + "_".join(f"{c:g}pm{h:g}" for c, h in sectors))
    if stride > 1:
        parts.append(f"st{stride}")
    return "_".join(parts) if parts else "full"


def reduce_file(inp, out=None, binning=1, roi=None, q_range=None, sectors=None, mirror=True,
                stride=1, drop_masked=True, max_masked_fraction=0.5, layout="sasview",
                fmt="%.6e", verbose=True):
    """Read one 2D .dat, reduce it, write it. Returns the output path."""
    t = time.time()
    d = read_dat2d(inp)
    if not d["grid"] and (binning > 1 or layout == "sasview"):
        raise ValueError(f"{inp}: pixel grid not recognised; binning and the SasView layout "
                         "need it (use layout='compact', or export again from SAXSProcessor)")
    n_in = d["I"].size
    qx, qy, I, dI, ex = reduce_arrays(d["qx"], d["qy"], d["I"], d["dI"], binning=binning,
                                      roi=roi, q_range=q_range, sectors=sectors, mirror=mirror,
                                      stride=stride, drop_masked=drop_masked,
                                      max_masked_fraction=max_masked_fraction, layout=layout)
    if out is None or os.path.isdir(out):
        folder = out if out is not None else os.path.dirname(os.path.abspath(inp))
        base = os.path.splitext(os.path.basename(inp))[0]
        tag = reduction_tag(binning, roi, q_range, sectors, stride)
        out = os.path.join(folder, f"{base}_{tag}{'_compact' if layout == 'compact' else ''}.dat")
    write_dat2d(out, qx, qy, I, dI, excluded=ex, fmt=fmt)
    if verbose:
        n_used = I.size if ex is None else int((~ex).sum())
        extra = "" if ex is None else f" (+{int(ex.sum()):,} flagged, mask column)"
        print(f"{os.path.basename(inp)}: {n_in:,} -> {n_used:,} points{extra}, "
              f"{os.path.getsize(inp) / 1e6:.0f} MB -> {os.path.getsize(out) / 1e6:.1f} MB "
              f"({time.time() - t:.1f} s)  -> {os.path.basename(out)}")
    return out


def load_sasmodels(path):
    """Fast replacement for sasmodels.data.load_data for these files (any layout):
    returns a sasmodels Data2D with the excluded / masked points masked."""
    from sasmodels.data import Data2D
    d = read_dat2d(path, shape=False)
    I = np.ravel(d["I"])
    dI = np.sqrt(np.maximum(I, 1.0)) if d["dI"] is None else np.ravel(d["dI"])
    data = Data2D(x=np.ravel(d["qx"]), y=np.ravel(d["qy"]), z=I, dz=dI)
    data.mask = ~np.isfinite(I)          # sasmodels convention: True = excluded
    data.data = np.where(data.mask, 0.0, I)
    data.err_data = np.where(data.mask, 1.0, dI)
    data.filename = os.path.basename(path)
    return data


# --------------------------------------------------------------------------- command line
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", help="a 2D .dat file or a folder of them")
    p.add_argument("--bin", type=int, default=1, help="n x n pixel binning (default 1 = none)")
    p.add_argument("--qrange", type=float, nargs=2, metavar=("QMIN", "QMAX"),
                   help="keep qmin <= |q| <= qmax (1/Angstrom)")
    p.add_argument("--roi", type=float, nargs=4, metavar=("QXMIN", "QXMAX", "QYMIN", "QYMAX"),
                   help="rectangular box in qx, qy")
    p.add_argument("--sector", type=float, nargs=2, action="append", metavar=("CHI0", "HALFWIDTH"),
                   help="azimuthal slice in degrees (repeat for several); the opposite sector is kept too")
    p.add_argument("--no-mirror", action="store_true", help="do not keep the opposite sector")
    p.add_argument("--stride", type=int, default=1, help="keep every k-th point along each axis")
    p.add_argument("--compact", action="store_true",
                   help="write only the kept points, 4 columns (smaller, for np.loadtxt or "
                        "load_sasmodels; does NOT open in the SasView GUI)")
    p.add_argument("--max-masked", type=float, default=0.5,
                   help="drop a bin if more than this fraction of its pixels is masked (default 0.5)")
    p.add_argument("--out", default=None, help="output folder (default: next to the input)")
    a = p.parse_args()
    files = sorted(glob.glob(os.path.join(a.input, "*.dat"))) if os.path.isdir(a.input) else [a.input]
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    for f in files:
        reduce_file(f, a.out, binning=a.bin, roi=a.roi, q_range=a.qrange, sectors=a.sector,
                    mirror=not a.no_mirror, stride=a.stride,
                    max_masked_fraction=a.max_masked,
                    layout="compact" if a.compact else "sasview")


if __name__ == "__main__":
    main()
