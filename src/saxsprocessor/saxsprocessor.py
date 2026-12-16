from .filereaders import h5File_ID02, h5File_SWING, EdfFile
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.signal import savgol_filter
import fabio
import os
import numpy as np
from scipy.optimize import curve_fit


import math

from pathlib import Path

from scipy.interpolate import interp1d, griddata

import pandas as pd

# PyFAI imports
try:
    from pyFAI.integrator.azimuthal import AzimuthalIntegrator
except ModuleNotFoundError:
    from pyFAI.azimuthalIntegrator import AzimuthalIntegrator
import pyFAI.detectors

# sasmodels import (optional, only required for compute_Porod_invariant)
try:
    from sasmodels.core import load_model
    from sasmodels.direct_model import call_kernel
    _SASMODELS_AVAILABLE = True
except ModuleNotFoundError:
    _SASMODELS_AVAILABLE = False


class SAXSProcessor:
    """
    Unified SAXS data processor compatible with multiple beamlines.
    Handles azimuthal and radial profile extraction, caving, and visualization.
    """
    
    def __init__(self,
                 file: str,
                 reference_file: str = None,
                 empty_file: str = None,
                 I_0=1,
                 k =1,
                 autosubstract: bool = True,
                 intensity_calibration_coeff: float = 1.0,
                 instrument='ID02',
                 frame = 'mean',
                 binning: int = 1,
                 mask=None,
                 mapping = False,
                 frame_ref = 'mean',
                 invert_mask: bool = False):
        """
        Initialize SAXS data processor.
        
        Parameters:
        -----------
        file : str
            Path to data file
        reference_file : str
            Path to reference data file for background subtraction
        empty_file : SWING only str
            Path to empty beam data file for transmission correction (no sample - SWING diodes normalization)
        I_0: LGC only float =1
            Incident flux on LGC instrument (transmission correction)
        k : float = 1
            Multiplier factor for reference substraction
        autosubstract: bool = True
            Automatic determination of k factor for reference subtraction
        intensity_calibration_coeff : float = 1.0
            Multiplicative factor applied to `self.data` (after reference
            subtraction) to convert it to absolute intensity units. Left at
            1.0 by default (uncalibrated data). Determined once on a
            reference dataset (e.g. a pure solvent) via `calibrate_intensity`,
            then reused here for subsequent sample datasets.
        instrument : str
            'ID02', 'SWING', or 'LGC'
        frame : int or 'mean'
            index of frame to consider or data average if 'mean'
        frame_ref : int, 'mean' or None
            SWING only: frame of the reference file to subtract. None (default)
            uses the same frame as the sample (point-by-point subtraction);
            an int selects that frame (e.g. 0 for a single-frame solvent
            reference); 'mean' averages the reference frames.
        binning : int
            Additional software downsampling factor (on top of any hardware
            binning already recorded in the file metadata). Each output
            pixel averages a (binning x binning) block of raw pixels; the
            mask is downsampled with an OR rule (one masked input pixel
            masks the whole output pixel). pixel_size_x/z, x_center/z_center
            and num_pixel_x/z are updated accordingly, so Q-grids computed
            afterwards (compute_q_grids, mapping) are automatically
            consistent with the binned data.
        mask : str or array
            Mask, 1 = masked pixel: a pyFAI EDF file (.edf), a SWING mask (.txt, ';'
            separated, 1 = good pixel, converted here), a .npy file or a 2D array.
        invert_mask : bool
            Swap masked and unmasked pixels after reading (for masks saved the other way).
        
        mapping : bool
            If True, compute Q-space mapping (Q_parallel, Q_perpendicular)
        """
        self.filepath = file
        self.path = os.path.dirname(file)
        
        # Load data using appropriate reader
        if instrument == 'ID02':
            self.file = h5File_ID02(file)
            self.reffile = h5File_ID02(reference_file) if reference_file else None
        elif instrument == 'LGC':
            self.file = EdfFile(file,I_0=I_0)
            self.reffile = EdfFile(reference_file,I_0=I_0) if reference_file else None
        elif instrument == 'SWING':
            self.file = h5File_SWING(file, frame = frame, empty_file = empty_file)
            if reference_file:
                ref_frame = frame if frame_ref is None else frame_ref
                try:
                    self.reffile = h5File_SWING(reference_file, frame = ref_frame, empty_file=empty_file)
                except IndexError as e:
                    raise ValueError(
                        f"Reference file has no frame #{ref_frame} (sample frame = {frame}). "
                        "Set frame_ref explicitly (e.g. frame_ref=0 or frame_ref='mean')."
                    ) from e
            else:
                self.reffile = None
                        
        else:
            raise ValueError(f"Unknown instrument: {instrument}")

        self.instrument = instrument
        self.file_number = self.file.file_number
        self.binning = binning
        self.data = self.file.data.astype(float)   # float: raw EIGER frames are uint32
               
        # Extract metadata
        self.nb_frames = self.file.nb_frames
        self.num_pixel_x = self.file.num_pixel_x
        self.num_pixel_z = self.file.num_pixel_z
        self.pixel_size_x = self.file.pixel_size_x
        self.pixel_size_z = self.file.pixel_size_z
        self.wl = self.file.wl
        self.x_center = self.file.x_center
        self.z_center = self.file.z_center
        self.D = self.file.D
        self.bin_x = self.file.bin_x
        self.bin_y = self.file.bin_y
        self.samplename = self.file.samplename.replace(' ', '_')
        self.B = self.file.B
        try:
            self.x=self.file.x
            self.z=self.file.z
        except:
            print('No motor positions provided. Update filereaders.py if required')
            pass
       
        # Apply binning
        if self.bin_x!=1 or self.bin_y!=1:
            #print(f'Initial pixel size: {self.pixel_size_x}x{self.pixel_size_z}')
            self.pixel_size_x *= self.bin_x
            self.pixel_size_z *= self.bin_y
            #print(f'Due to binning, pixel size was modified to {self.pixel_size_x}x{self.pixel_size_z}')
        # Load and apply mask
        print(f"Data shape after filereader readout: {self.data.shape}")
        print(f"Number of frames: {self.nb_frames}, Number of pixels (x, z): ({self.num_pixel_x}, {self.num_pixel_z})")
        if mask is not None:
            self.mask = mask
            self.maskdata = self._read_mask(mask, self.data.shape[-2:])
            if invert_mask:
                self.maskdata = 1 - self.maskdata
        else:
            self.mask = None
            self.maskdata = np.zeros(self.data.shape[-2:])
        # Average frames if needed
        if frame == 'mean':
            self.frame = 0
        else:   
            self.frame = frame
        if len(self.data.shape) == 3:
            if frame == 'mean':
                print('SAXSProcessor uses data average')
                self.data = np.mean(self.data, axis=0)
                
            else:
                print(f'Extraction of frame #{frame}/{self.data.shape[0]}')
                self.data = self.data[frame]
                

        # Counting-statistics variance of each pixel, carried through binning, transmission,
        # reference subtraction and calibration (used for the error column of export_sasview).
        n_avg = getattr(self.file, 'n_averaged', 1)
        self.variance = np.maximum(self.data.astype(float), 1.0) / n_avg

        # Apply software (post-acquisition) binning, on top of any hardware
        # binning already folded into bin_x/bin_y above. Downsamples data,
        # mask, pixel size and beam center together, so that pixel_size_x/z,
        # x_center/z_center, num_pixel_x/z stay consistent with self.data and
        # self.maskdata for every downstream computation (pyFAI integrator,
        # Q-grids, mapping, caving...).
        if self.binning != 1:
            self.data, self.maskdata, self.x_center, self.z_center = self._apply_binning(
                self.data, self.maskdata, self.binning, self.x_center, self.z_center
            )
            self.variance = self._rebin_mean(self.variance, self.binning) / self.binning**2
            self.pixel_size_x *= self.binning
            self.pixel_size_z *= self.binning
            self.num_pixel_x, self.num_pixel_z = self.data.shape

        # build pyFAI azimuthal integrator
        detector = pyFAI.detectors.Detector(pixel1=self.pixel_size_x, pixel2=self.pixel_size_z)
        poni1 = self.pixel_size_z*self.z_center
        poni2 = self.pixel_size_x*self.x_center
        self.ai = AzimuthalIntegrator(poni1 = poni1, poni2= poni2, dist=self.D, detector=detector, wavelength=self.wl)
        
        # Substract reference if provided
        if self.reffile is not None:
            ref_data = self.reffile.data
            # transmission corrections: sample and reference are each normalised by their own transmission
            t_sample = getattr(self.file, 'transmission', None)
            t_ref = getattr(self.reffile, 'transmission', None)
            if all(t is not None and np.isfinite(t) and t > 0 for t in (t_sample, t_ref)):
                self.data = self.data / t_sample
                self.variance = self.variance / t_sample**2
                ref_data = ref_data / t_ref
            else:
                print(f'No valid transmission correction performed (sample: {t_sample}, reference: {t_ref})')
            if len(ref_data.shape) == 3:
                ref_data = np.mean(ref_data, axis=0)
            ref_var = np.maximum(ref_data, 0) / getattr(self.reffile, 'n_averaged', 1)
            if self.binning != 1:
                ref_data = self._rebin_mean(ref_data, self.binning)
                ref_var = self._rebin_mean(ref_var, self.binning) / self.binning**2
            if autosubstract:
                k = self.determine_k(self.data, ref_data)
            self.data = self.data - k * ref_data
            self.variance = self.variance + k**2 * ref_var

        # Calibrate intensity using provided coefficient
        self.data *= intensity_calibration_coeff
        self.variance *= intensity_calibration_coeff**2
        
        # Store mapping parameter
        self.mapping = mapping
        
        # Compute Q grids if mapping is enabled
        if self.mapping:
            print('Computing Q components...')
            # Compute Q_parallel and Q_perpendicular
            self.q_parr = np.zeros(self.data.shape, dtype='float')
            self.q_perp = np.zeros(self.data.shape, dtype='float')
            self.qx = np.zeros(self.data.shape, dtype='float')
            self.qy = np.zeros(self.data.shape, dtype='float')
            self.qz = np.zeros(self.data.shape, dtype='float')
            self.norm_Q = np.zeros(self.data.shape, dtype='float')
            self.thetaB = np.zeros(self.data.shape, dtype='float')
            self.beta = np.zeros(self.data.shape, dtype='float')
            self.phi = np.zeros(self.data.shape, dtype='float')
            
            phi_error = False
            for i in range(self.num_pixel_z):
                delta_i = (i - self.x_center) * self.pixel_size_x
                for j in range(self.num_pixel_x):
                    delta_j = (j - self.z_center) * self.pixel_size_z
                    denom = (self.D ** 2 + delta_i ** 2 + delta_j ** 2) ** (1/2)
                    a = 2 * np.pi / self.wl
                    self.q_parr[j, i] = a * delta_i / denom  # qx
                    self.q_perp[j, i] = (a / denom) * (delta_j ** 2 + (self.D - denom) ** 2) ** (1/2)
                    self.qy[j, i] = (a / denom) * (self.D - denom)
                    self.qz[j, i] = (a / denom) * delta_j
                    self.norm_Q[j, i] = np.sqrt(self.q_parr[j, i] ** 2 + self.q_perp[j, i] ** 2)
                    if self.norm_Q[j, i] != 0:
                        self.thetaB[j, i] = np.arcsin(self.q_parr[j, i] / self.norm_Q[j, i]) * 180 / np.pi  # in degrees
                        self.beta[j, i] = np.arccos(self.q_parr[j, i] / self.norm_Q[j, i]) * 180 / np.pi  # in degrees
                    # build phi_array
                    try:
                        if j != self.x_center:
                            self.phi[j, i] = 90 - (np.arctan((i - self.z_center) / (j - self.x_center)) * (180 / np.pi))
                    except:
                        phi_error = True
                        pass
            
            if phi_error:
                print("Some phi values could not be computed (divide by zero)")
                print("Azimuthal profiles should be plotted against beta only")
            
            self.qx = self.q_parr
            print('Q-space mapping completed.')
        
        


    @staticmethod
    def _read_mask(mask, shape):
        """Mask as a 0/1 array (1 = masked) from an EDF file, a SWING .txt mask
        (';' separated, 1 = good pixel), a .npy file or an array."""
        if isinstance(mask, np.ndarray):
            m = np.asarray(mask, dtype=float)
        else:
            ext = str(mask).rsplit('.', 1)[-1].lower()
            if ext == 'edf':
                m = fabio.open(mask).data.astype(float)
            elif ext == 'txt':
                m = 1 - np.loadtxt(mask, delimiter=';')      # SWING convention: 1 = good pixel
            elif ext == 'npy':
                m = np.load(mask).astype(float)
            else:
                raise ValueError('Mask must be an .edf, a SWING .txt, a .npy file or an array')
        if m.size == shape[0] * shape[1] and m.shape != tuple(shape):
            m = m.reshape(shape)
        if m.shape != tuple(shape):
            raise ValueError(f"Mask {m.shape} does not match the image {tuple(shape)} "
                             "(check the binning of the mask and of the data)")
        return (m != 0).astype(float)

    @staticmethod
    def _crop_to_blocks(array, binning):
        """Crop trailing rows/cols so shape is an exact multiple of `binning`."""
        nx, nz = array.shape
        nx_new, nz_new = nx // binning, nz // binning
        if nx_new == 0 or nz_new == 0:
            raise ValueError(
                f"binning={binning} is too large for detector size ({nx}x{nz})"
            )
        nx_crop, nz_crop = nx_new * binning, nz_new * binning
        if (nx_crop, nz_crop) != (nx, nz):
            print(
                f"Detector size ({nx}x{nz}) is not a multiple of binning={binning}; "
                f"cropping trailing pixels to ({nx_crop}x{nz_crop}) before rebinning."
            )
        return array[:nx_crop, :nz_crop], nx_new, nz_new

    @classmethod
    def _rebin_mean(cls, data, binning):
        """Block-average a 2D array by `binning` (used for intensity data)."""
        cropped, nx_new, nz_new = cls._crop_to_blocks(data, binning)
        blocks = cropped.reshape(nx_new, binning, nz_new, binning)
        return blocks.mean(axis=(1, 3))

    @classmethod
    def _rebin_mask(cls, maskdata, binning):
        """
        Block-OR a 2D mask by `binning`: a single masked input pixel is
        enough to mark the whole output pixel as masked (maskdata == 1), so
        binning can never "dilute" a bad pixel into a seemingly valid
        intensity.
        """
        cropped, nx_new, nz_new = cls._crop_to_blocks(maskdata, binning)
        blocks = cropped.reshape(nx_new, binning, nz_new, binning)
        return (blocks != 0).any(axis=(1, 3)).astype(maskdata.dtype)

    @classmethod
    def _apply_binning(cls, data, maskdata, binning, x_center, z_center):
        """
        Downsample a 2D detector image and its mask by an integer factor.

        Returns
        -------
        data_binned, maskdata_binned, x_center_binned, z_center_binned
        """
        if binning < 1 or int(binning) != binning:
            raise ValueError(f"binning must be a positive integer, got {binning}")
        binning = int(binning)

        data_binned = cls._rebin_mean(data, binning)
        maskdata_binned = cls._rebin_mask(maskdata, binning)

        # Keep the beam center at the same physical position: a binned pixel
        # i' averages original pixels [i'*b, i'*b + b - 1], centered on
        # i'*b + (b-1)/2, so x_center must shift by that half-block offset
        # before being rescaled by the binning factor.
        x_center_binned = (x_center - (binning - 1) / 2) / binning
        z_center_binned = (z_center - (binning - 1) / 2) / binning

        return data_binned, maskdata_binned, x_center_binned, z_center_binned

    def update_ai(self, x_center = None, z_center = None, D = None):
        """
        Update the pyFAI azimuthal integrator with new parameters.
        
        Parameters:
        -----------
        x_center : float
            New x center (in pixels)
        z_center : float
            New z center (in pixels)
        D : float
            New sample-detector distance (in meters)
        """
        if x_center is not None:
            self.x_center = x_center
        if z_center is not None:
            self.z_center = z_center
        if D is not None:
            self.D = D
        
        poni1 = self.pixel_size_z * self.z_center
        poni2 = self.pixel_size_x * self.x_center
        
        detector = pyFAI.detectors.Detector(pixel1=self.pixel_size_x, pixel2=self.pixel_size_z)
        
        self.ai = AzimuthalIntegrator(poni1=poni1, poni2=poni2, dist=self.D, detector=detector, wavelength=self.wl)
    
    def determine_k(self, data, ref_data):
        """
        Determine optimal k factor for reference subtraction.
        
        Parameters:
        -----------
        data : array
            Sample data
        ref_data : array
            Reference data
            
        Returns:
        --------
        k_opt : float
            Optimal k factor
        """
                
        q, I = self.ai.integrate1d(
            data, 
            1000,
            unit="q_A^-1",
            mask=self.maskdata, 
            normalization_factor=1,
            method="csr"
        )
        q_ref, I_ref = self.ai.integrate1d(
            ref_data, 
            1000,
            unit="q_A^-1",
            mask=self.maskdata, 
            normalization_factor=1,
            method="csr"
        )
        qmax = 0.75 * q.max()
        masq = (q >= qmax)
        k_opt = np.mean(I[masq] / I_ref[masq])
        print('Optimized k factor for reference subtraction:', k_opt)
        return k_opt
    
    def apply_caving(self, max_iter=10):
        """
        Replace masked pixels with symmetric values relative to beam center.

        Vectorised with numpy (same result as the former double loop over all pixels,
        which took minutes per image for a 2167 x 2070 detector). The symmetry
        x -> 2 z_center - x, z -> 2 x_center - z is its own inverse, so one pass fills
        every pixel whose symmetric pixel is valid; max_iter is kept for compatibility.
        The mask as read is kept in `_original_maskdata`; export_sasview uses it, so
        filled pixels are not exported unless export_sasview(caving=True).

        Parameters:
        -----------
        max_iter : int
            Maximum number of iterations
        """
        if not hasattr(self, '_original_maskdata'):
            self._original_maskdata = self.maskdata.copy()
        self.maskdata = self._original_maskdata.copy()
        self.data = np.where(self.maskdata == 1.0, np.nan, self.data)
        nx, nz = self.data.shape
        x = np.arange(nx)[:, None]
        z = np.arange(nz)[None, :]
        xsym = np.trunc(2 * self.z_center - x).astype(int) * np.ones((1, nz), dtype=int)
        zsym = np.trunc(2 * self.x_center - z).astype(int) * np.ones((nx, 1), dtype=int)

        for it in range(max_iter):
            inside = (xsym >= 0) & (xsym < nx) & (zsym >= 0) & (zsym < nz)
            target = np.isnan(self.data) & inside
            source = np.zeros_like(target)
            source[target] = ~np.isnan(self.data[xsym[target], zsym[target]])
            fill = target & source
            if not fill.any():
                break
            self.data[fill] = self.data[xsym[fill], zsym[fill]]
            if hasattr(self, 'variance'):
                self.variance[fill] = self.variance[xsym[fill], zsym[fill]]
            self.maskdata[fill] = 0

    def compute_q_grids(self):
        """Compute Qx, Qy, Qz grids for the detector."""
        qx = np.zeros((self.num_pixel_x, self.num_pixel_z), dtype=float)
        qy = np.zeros((self.num_pixel_x, self.num_pixel_z), dtype=float)
        qz = np.zeros((self.num_pixel_x, self.num_pixel_z), dtype=float)
        
        for i in range(self.num_pixel_z):
            delta_i = (i - self.x_center) * self.pixel_size_x
            for j in range(self.num_pixel_x):
                delta_j = (j - self.z_center) * self.pixel_size_z
                denom = np.sqrt(self.D**2 + delta_i**2 + delta_j**2)
                a = 2 * np.pi / self.wl
                qx[j, i] = (a * delta_i / denom) * 1e-10
                qy[j, i] = (a / denom) * (self.D - denom) * 1e-10
                qz[j, i] = (a * delta_j / denom) * 1e-10
                
        return qx, qy, qz

    
    def export_sasview(self, output_dir=None, q_range=None, binning=1, roi=None, sectors=None,
                       mirror=True, stride=1, layout="sasview", max_masked_fraction=0.5,
                       quadrant=False, caving=False, fmt="%.6e"):
        """
        Export the 2D image to a SasView 2D ASCII file that opens in the SasView GUI and with
        sasmodels.data.load_data.

        Default layout "sasview": a full rectangle of the detector grid (SasView's 2D reader
        rebuilds the image as rows x columns and silently falls back to 1D when points are
        missing), 9 columns Qx Qy I err(I) Qz SigmaQx SigmaQy fSubS Mask. Masked pixels and
        points outside the ROI get Mask = 1 and are ignored by SasView and sasmodels.
        err(I) comes from the counting statistics (self.variance), carried through binning,
        transmission, reference subtraction and calibration.

        Parameters
        ----------
        output_dir : str or None
            Default `<self.path>/sasview_exports/`.
        q_range : (qmin, qmax) or None
            Keep qmin <= |q| <= qmax, in ALL directions (a ring). Before (<= 0.2.3) only the
            quadrant qx >= 0, qz >= 0 up to qmax was kept; `quadrant=True` restores that.
        binning : int
            Extra n x n binning for this export only, on top of the `binning` given to
            SAXSProcessor. I = mean of the unmasked pixels of a block, err propagated,
            a block more than `max_masked_fraction` masked is dropped. Leave 1 when the
            constructor binning is used.
        roi : (qx_min, qx_max, qz_min, qz_max) or None
            Rectangular box.
        sectors : [(chi0, half_width), ...] or None
            Azimuthal slices in degrees (chi from +qx towards +qz); `mirror=True` also keeps
            chi0 + 180.
        stride : int
            Keep every k-th point along each detector axis.
        layout : "sasview" or "compact"
            "compact" writes only the kept points (4 columns Qx Qy I err): smallest file,
            reads with sasview2d.load_sasmodels or np.loadtxt, NOT in the SasView GUI.
        caving : bool
            False (default): only measured pixels are exported, even after a plot or a
            profile has filled the masked pixels by symmetry (apply_caving). True: fill
            them by symmetry and export them too (the behaviour of the LPS copy of Dec 2026).

        Returns
        -------
        str : path of the written file `<samplename>_<number>_frame<k>[_tags].dat`
        """
        from .sasview2d import reduce_arrays, reduction_tag, write_dat2d

        output_dir = output_dir if output_dir is not None else os.path.join(self.path, 'sasview_exports')
        os.makedirs(output_dir, exist_ok=True)

        if caving:
            self.apply_caving()
            mask_used = self.maskdata
        else:   # the mask as read, whatever plots or profiles filled in the meantime
            mask_used = getattr(self, '_original_maskdata', self.maskdata)
        qx, qy, qz = self.compute_q_grids()
        intensity = self.data.astype(float).copy()
        intensity[mask_used == 1] = np.nan
        dI = np.sqrt(np.maximum(getattr(self, 'variance', np.maximum(np.abs(intensity), 1.0)), 0.0))

        if quadrant and q_range is not None:          # behaviour of version <= 0.2.3
            qmax = q_range[1]
            out = ~((qx >= 0) & (qx <= qmax) & (qz >= 0) & (qz <= qmax))
            intensity[out] = np.nan
            q_range = None

        tag = reduction_tag(binning, roi, q_range, sectors, stride)
        name = f"{self.samplename}_{self.file_number}_frame{self.frame:03d}"
        if tag != "full":
            name += "_" + tag
        if layout == "compact":
            name += "_compact"
        outputfilename = os.path.join(output_dir, name + ".dat")

        qx_o, qz_o, I_o, dI_o, excluded = reduce_arrays(
            qx, qz, intensity, dI, binning=binning, roi=roi, q_range=q_range,
            sectors=sectors, mirror=mirror, stride=stride, layout=layout,
            max_masked_fraction=max_masked_fraction)
        write_dat2d(outputfilename, qx_o, qz_o, I_o, dI_o, excluded=excluded, fmt=fmt)

        n_used = I_o.size if excluded is None else int((~excluded).sum())
        print(f"Export to SASView 2D format in : {outputfilename}  ({n_used:,} points used, "
              f"{os.path.getsize(outputfilename) / 1e6:.1f} MB)")
        return outputfilename

    def plot2d_vsq(self, 
            q_range=[0, 0.2],
            cmap='jet',
            log=True,
            grid_size=1000,
            vmin=-4, vmax=0,
            normalize=True,
            q_circles=None,
            q_circles_labels=True,
            output_dir=None,
            rotate90=False):
        """
        Plot 2D SAXS pattern in reciprocal space.
        If mapping=True, plots in (Q//, Q⊥) space, otherwise in (Qx, Qz) space.
        
        Parameters:
        -----------
        q_range : list
            [qmin, qmax] range to display (Å⁻¹)
        cmap : str
            Colormap name
        log : bool
            Use logarithmic scale
        grid_size : int
            Interpolation grid size (only used if mapping=False)
        vmin, vmax : float
            Color scale limits (log scale exponents if log=True)
        normalize : bool
            Normalize intensity
        q_circles : list
            Q values for reference circles
        output_dir : str
            Output directory for figure
        rotate90 : bool
            Rotate image 90° (only used if mapping=False)
        """
        
        # Apply caving if mask provided
        if self.mask is not None:          # any mask: .edf, SWING .txt, .npy or array
            self.apply_caving()
        
        # Use mapping if available
        if self.mapping:
            # Plot using q_parr and q_perp (same as WAXSProcessor.plot2D)
            # Apply mask (set masked pixels to NaN for visualization)
            data = self.data.astype(float).copy()
            if hasattr(self, 'maskdata'):
                data[self.maskdata == 1] = np.nan
            
            # Normalize data (0–1) then clip for LogNorm
            data = data / np.nanmax(data)
            data = np.clip(data, 1e-12, None)
            
            # Handle vmin/vmax given as log10 values
            if vmin is None:
                vmin_val = data.min()
            else:
                vmin_val = 10 ** vmin
            
            if vmax is None:
                vmax_val = data.max()
            else:
                vmax_val = 10 ** vmax
            
            # Make sure values are valid
            if vmin_val <= 0:
                vmin_val = 1e-12
            if vmax_val <= vmin_val:
                vmax_val = data.max()
            
            norm = LogNorm(vmin=vmin_val, vmax=vmax_val) if log else None
            
            # Prepare figure
            fig, ax = plt.subplots(figsize=(7, 6), dpi=200)
            
            # q-space mesh (convert from m⁻¹ to Å⁻¹)
            q_parr_scaled = 1e-10 * self.q_parr
            q_perp_scaled = 1e-10 * self.q_perp
            
            # Create edges for pcolormesh
            q_parr_edges = np.zeros((q_parr_scaled.shape[0] + 1, q_parr_scaled.shape[1] + 1))
            q_perp_edges = np.zeros((q_perp_scaled.shape[0] + 1, q_perp_scaled.shape[1] + 1))
            
            q_parr_edges[:-1, :-1] = q_parr_scaled
            q_parr_edges[:-1, -1] = q_parr_scaled[:, -1]
            q_parr_edges[-1, :-1] = q_parr_scaled[-1, :]
            q_parr_edges[-1, -1] = q_parr_scaled[-1, -1]
            
            q_perp_edges[:-1, :-1] = q_perp_scaled
            q_perp_edges[:-1, -1] = q_perp_scaled[:, -1]
            q_perp_edges[-1, :-1] = q_perp_scaled[-1, :]
            q_perp_edges[-1, -1] = q_perp_scaled[-1, -1]
            
            # Plot
            mesh = ax.pcolormesh(q_parr_edges, q_perp_edges, data, 
                                shading='flat', cmap=cmap, norm=norm)
            
            cbar = fig.colorbar(mesh, ax=ax)
            cbar.set_label('Intensity (log scale)' if log else 'Intensity', fontsize=14)
            
            ax.set_xlabel(r'$q_{\parallel}$ (Å$^{-1}$)', fontsize=14)
            ax.set_ylabel(r'$q_{\perp}$ (Å$^{-1}$)', fontsize=14)
            ax.set_title(f'Img{self.file_number:05d}_{self.samplename}_{self.B}mT')
            ax.set_aspect('equal')
            
            # Set axis limits to q_range if specified
            if q_range is not None:
                qmax = q_range[1]
                ax.set_xlim(-qmax, qmax)
                ax.set_ylim(q_range[0], qmax)
            
            # Add q-circles if requested
            if q_circles is not None:
                theta = np.linspace(0, np.pi, 200)
                colors = ['white', 'red', 'blue', 'green', 'yellow']
                for n, q in enumerate(q_circles):
                    qx_circle = q * np.cos(theta)
                    qy_circle = q * np.sin(theta)
                    ax.plot(qx_circle, qy_circle, color=colors[n % len(colors)],
                           linestyle='dashed', linewidth=1.5, label=f'q={q:.3f}')
                ax.legend()
            
            plt.tight_layout()
            
            if output_dir is not None:
                os.makedirs(output_dir, exist_ok=True)
                figname = os.path.join(output_dir, 
                                      f'Img{self.file_number:05d}_{self.samplename}_{self.B}mT_qspace.png')
                plt.savefig(figname, dpi=200)
            
            plt.show()
            return
        
        
        else:
            # Original method for non-mapping case
            qx, qy, qz = self.compute_q_grids()
            qnorm = np.sqrt(qx**2 + qy**2 + qz**2)
            
            if q_range is not None:
                qmin, qmax = q_range
                mask = (qx >= -qmax) & (qx <= qmax) & (qz >= -qmax) & (qz <= qmax)
                qx_masked, qz_masked, intensity = qx[mask], qz[mask], self.data[mask]
            else:
                qx_masked, qz_masked, intensity = qx.flatten(), qz.flatten(), self.data.flatten()

            if normalize:
                intensity = intensity / np.nanmax(intensity)

            if len(qx_masked) < 4:
                plt.figure(figsize=(6, 6))
                sc = plt.scatter(qx_masked, qz_masked, c=intensity, cmap=cmap, vmin=vmin, vmax=vmax)
                plt.xlabel("$Q_x$ (Å⁻¹)")
                plt.ylabel("$Q_z$ (Å⁻¹)")
                plt.colorbar(sc, label="Normalized Intensity" if normalize else "Intensity")
                plt.gca().set_aspect('equal')
                plt.show()
                return

            qx_lin = np.linspace(qx_masked.min(), qx_masked.max(), grid_size)
            qz_lin = np.linspace(qz_masked.min(), qz_masked.max(), grid_size)
            QX, QZ = np.meshgrid(qx_lin, qz_lin)
            Z = griddata((qx_masked, qz_masked), intensity, (QX, QZ), method='linear')
            
            if rotate90:
                Z = np.rot90(Z, k=-1)
                QZ, QX = np.rot90(QX, k=-1), np.rot90(QZ, k=-1)

            fig = plt.figure(dpi=150)
            ax = plt.gca()
            
            norm = LogNorm(vmin=10**vmin, vmax=10**vmax) if log else None
            mesh = plt.pcolormesh(QX, -QZ, Z, shading='auto', cmap=cmap, norm=norm)
            plt.xlabel(r"$Q_x$ (Å$^{-1}$)", fontsize=12)
            plt.ylabel(r"$Q_z$ (Å$^{-1}$)", fontsize=12)
            cbar = plt.colorbar(mesh, shrink=0.5, aspect=20)
            cbar.set_label("Normalized Intensity" if normalize else "Intensity", fontsize=12)
            cbar.ax.tick_params(labelsize=12)
            plt.gca().set_aspect('equal')
        
            # Ajout du format_coord pour afficher q, d et θ dans la barre de statut
            def format_coord(x, y):
                r = np.sqrt(x**2 + y**2)
                theta = np.degrees(np.arctan2(y, x))
                if r > 0:
                    d = 2.0 * np.pi / (10.0 * r)
                    return f"q={r:.4f} Å⁻¹, d={d:.4f} nm, chi={theta:.1f}°"
                else:
                    return f"q={r:.4f} Å⁻¹, chi={theta:.1f}°"
            
            ax.format_coord = format_coord
            
            if q_circles is not None:
                colors = ['black', 'purple', 'pink', 'palegreen']
                xmin, xmax = sorted(ax.get_xlim())
                ymin, ymax = sorted(ax.get_ylim())

                for i, q_val in enumerate(q_circles):
                    theta = np.linspace(0, 2*np.pi, 2000)
                    x_circle = q_val * np.cos(theta)
                    y_circle = -q_val * np.sin(theta)

                    mask = (x_circle >= xmin) & (x_circle <= xmax) & (y_circle >= ymin) & (y_circle <= ymax)

                    if not np.any(mask):
                        continue

                    ax.plot(x_circle[mask], y_circle[mask],
                        linestyle='dashed', color=colors[i % len(colors)], linewidth=2)

                    x_text = -q_val
                    y_text = q_val * (-0.8)**i
                    if x_text < xmin or x_text > xmax:
                        x_text = -x_text
                    if y_text < ymin or y_text > ymax:
                        y_text = -y_text

                    y_offset = 0.002
                    if q_circles_labels:
                        ax.text(x_text, y_text + y_offset, f"{q_val:.3f}",
                            color=colors[i % len(colors)], fontsize=10,
                            ha='center', va='bottom',
                            bbox=dict(facecolor='white', alpha=1, edgecolor='none', pad=1),
                            clip_on=True)
                    
            plt.tight_layout()
        
        

        # Sauvegarde de l'image
        if output_dir is None:
            output_dir = self.path + '/saxs_images/'
        else:
            output_dir += '/saxs_images/'
        os.makedirs(output_dir, exist_ok=True)

        figname = os.path.join(output_dir, f'{self.samplename}_Img_{self.file_number}')
        if q_circles is not None:
            figname += '_with_q-circles'
        figname += '.png'

        fig.savefig(figname, dpi=200, bbox_inches='tight')
        print(f'✅ SAXS image saved: {figname}')
        # Affichage dans le notebook
        plt.show()
        
        

        # Sauvegarde de l'image
        if output_dir is None:
            output_dir = self.path + '/saxs_images/'
        else:
            output_dir += '/saxs_images/'
        os.makedirs(output_dir, exist_ok=True)

        figname = os.path.join(output_dir, f'{self.samplename}_Img_{self.file_number}')
        if q_circles is not None:
            figname += '_with_q-circles'
        figname += '.png'

        fig.savefig(figname, dpi=200, bbox_inches='tight')
        print(f'✅ SAXS image saved: {figname}')
        # Affichage dans le notebook
        plt.show()
        
    
    
    

    def extract_azimuthal_profile(self, qvalue, threshold = 0.0001, save=True,output_dir=None,apply_mirror=False):
        """
        Extract the azimuthal intensity profile at a given Q value.
        
        If mapping=True, extracts intensity as a function of beta angle.
        If mapping=False, uses pyFAI radial integration.

        Parameters
        ----------
        qvalue : float
            Target Q value for the azimuthal integration (Å⁻¹).
        threshold : float, optional
            Relative half-width of the radial integration window around `qvalue`
            (default: 1e-4).
        save : bool, optional
            If True, save the azimuthal profile to a text file (default: True).
        output_dir : str or None, optional
            Base directory where the profile will be saved. If None, the profile
            is saved in `<self.path>/azimuthal_profiles/`.
        apply_mirror : bool, optional
            Apply mirroring to the profile (only for mapping=False)

        Returns
        -------
        angle : ndarray
            Azimuthal angles (beta if mapping=True, chi if mapping=False) in degrees.
        I : ndarray
            Intensity values.
        """
        # Apply caving if mask provided
        if self.mask is not None:          # any mask: .edf, SWING .txt, .npy or array
            self.apply_caving()
        
        # Use mapping-based extraction if available
        if self.mapping:
            # Extract pixels at constant Q using beta angle (similar to WAXSProcessor)
            # Convert qvalue from Å⁻¹ to m⁻¹
            qvalue_m = qvalue * 1e10
            
            # Find pixels within threshold of qvalue
            q_min = qvalue_m * (1 - threshold)
            q_max = qvalue_m * (1 + threshold)
            
            # Use norm_Q to find pixels at constant Q
            mask = (self.norm_Q >= q_min) & (self.norm_Q <= q_max)
            
            # Exclude masked pixels if mask is available
            if hasattr(self, 'maskdata'):
                mask = mask & (self.maskdata != 1)
            
            beta = []
            data = []
            
            # Extract beta and intensity for pixels at constant Q
            for i in range(self.data.shape[0]):
                for j in range(self.data.shape[1]):
                    if mask[i, j]:
                        beta.append(self.beta[i, j])
                        data.append(self.data[i, j])
            
            # Sort by beta angle
            if len(beta) > 0:
                results = list(zip(beta, data))
                results = sorted(results)
                # Remove zero intensity (detector gaps)
                results = [(b, d) for b, d in results if d != 0]
                
                if results:
                    beta, data = zip(*results)
                    beta = np.array(beta)
                    data = np.array(data)
                else:
                    beta = np.array([])
                    data = np.array([])
            else:
                beta = np.array([])
                data = np.array([])
            
            # Save profile
            if save and len(beta) > 0:
                if output_dir is None:
                    output_dir = os.path.join(self.path, 'azimuthal_profiles')
                else:
                    output_dir = os.path.join(output_dir, 'azimuthal_profiles')
                
                os.makedirs(output_dir, exist_ok=True)
                
                try:
                    output = os.path.join(output_dir, 
                                f'{self.samplename}_{self.B}mT_q={qvalue:.3f}_beta_Img{self.file_number:05d}_x={float(self.x):.2f}_z={float(self.z):.2f}.dat')
                except:
                    output = os.path.join(output_dir, 
                                f'{self.samplename}_{self.B}mT_q={qvalue:.3f}_beta_Img{self.file_number:05d}.dat')
                
                np.savetxt(output, np.column_stack([beta, data]), 
                          header='beta(degrees) Intensity', comments='')
            
            return beta, data
        
        # Original pyFAI-based method
        chi, I = self.ai.integrate_radial(
            self.data, 
            540,
            mask=self.maskdata, 
            radial_range=(qvalue * (1 - threshold), qvalue * (1 + threshold)), 
            radial_unit="q_A^-1",
            method=("no", "histogram", "cython")
        )
        if apply_mirror:
            chi, I = self.mirror_profile(chi, I, center=180)
        
        if save:
            if output_dir is None:
                output_dir = os.path.join(self.path, 'azimuthal_profiles')
            else:
                output_dir += '/azimuthal_profiles/'
                           
            os.makedirs(output_dir, exist_ok=True) 
            try:
                output = os.path.join(output_dir, 
                                 f'{self.samplename}_{self.B}mT_q={float(qvalue):.3f}_Img{self.file_number:05d}_x={float(self.x):.2f}_z={float(self.z):.2f}.dat')
            except:
                output = os.path.join(output_dir, 
                                 f'{self.samplename}_{self.B}mT_q={float(qvalue):.3f}_Img{self.file_number:05d}.dat')
            np.savetxt(output, np.column_stack([chi, I]))
            
        return chi, I
    
    @staticmethod
    def mirror_profile(theta_exp, I_exp):
        """
        Fill the gaps of the azimuthal profile using the 180° rotation symmetry.
        A peak seen at θ generates a peak at θ + 180° (e.g. -89° -> 91°).
        Only missing data is duplicated, not the whole profile.
        """
        theta_exp = np.asarray(theta_exp, dtype=float)
        I_exp = np.asarray(I_exp, dtype=float)

        # Map angles to [-180, 180[
        theta_norm = ((theta_exp + 180) % 360) - 180

        # 0.1° grid (3600 points, no -180/180 duplicate)
        n = 3600
        theta_grid = np.linspace(-180, 180, n, endpoint=False)
        I_grid = np.full(n, np.nan)

        # Place experimental data (keep the highest value)
        for t, I in zip(theta_norm, I_exp):
            idx = int(np.argmin(np.abs(theta_grid - t)))
            if np.isnan(I_grid[idx]) or I > I_grid[idx]:
                I_grid[idx] = I

        # 180° rotation = shift by n/2 indices
        I_rot = np.roll(I_grid, n // 2)

        # Fill only the holes with the rotated value
        holes = np.isnan(I_grid)
        I_grid[holes] = I_rot[holes]

        mask_valid = ~np.isnan(I_grid)
        return theta_grid[mask_valid], I_grid[mask_valid]

    def extract_radial_profile(self, azimuth: float = 90, width: float = 10, save=True, output_dir=None):
        """
        Extract radial profile in angular sector.
        
        Parameters:
        -----------
        azimuth : float
            Central azimuthal angle (°)
        width : float
            Angular sector full width (°)
        save : bool
            Save profile to file
        outputdir : str or None
            Directory to save profile
            
        Returns:
        --------
        q : array
            Q values (Å⁻¹)
        I : array
            Intensity values
        """
        azimuth_rad = math.radians(azimuth)
        azimuth_rad = azimuth_rad % (2 * math.pi)
        if azimuth_rad > math.pi:
            azimuth_rad -= 2 * math.pi
        if azimuth_rad < -math.pi:
            azimuth_rad += 2 * math.pi
        azimuth = math.degrees(azimuth_rad)
                
        min_az = max(azimuth - width/2, -180)
        max_az = min(azimuth + width/2, 180)
        
        q, I = self.ai.integrate1d(
            self.data, 
            1000,
            azimuth_range=(min_az, max_az),
            mask=self.maskdata, 
            unit="q_A^-1", 
            normalization_factor=1,
            method="csr"
        )
        
        if save:
            if output_dir is None:
                output_dir = os.path.join(self.path, 'radial_profiles')
            else:
                output_dir += '/radial_profiles/'
            os.makedirs(output_dir, exist_ok=True)
            try:
                output = os.path.join(output_dir,
                                 f'{self.samplename}_{self.B}mT_azimuth={int(azimuth)}_width={width}_Img{self.file_number:05d}_x={self.x:.2f}_z={self.z:.2f}.dat')
            except:
                output = os.path.join(output_dir,
                                 f'{self.samplename}_{self.B}mT_azimuth={int(azimuth)}_width={width}_Img{self.file_number:05d}.dat')
            np.savetxt(output, np.column_stack([q, I]))
            
        return q, I

    def compute_Porod_invariant(self,
                                 azimuth=0,
                                 width=360,
                                 save_profile=False,
                                 q_fit_range=None,
                                 p0=None,
                                 fixed=None,
                                 bounds=None,
                                 q_min_extrap=1e-5,
                                 q_max_extrap=2.0,
                                 n_points=20000,
                                 plot=True,
                                 save=True,
                                 output_dir=None):
        """
        Fit the radial SAXS profile with a Guinier-Porod model (sasmodels)
        and compute the Porod invariant from the fitted model.

        The radial profile is obtained directly from
        `extract_radial_profile` (full ring by default, i.e.
        azimuth=0, width=360), using the reference-corrected `self.data`.
        The data are fitted with the sasmodels 'guinier_porod' model
        (parameters: scale, rg, s, porod_exp, background), and the fitted
        model is then evaluated over an extrapolated q-range and numerically
        integrated to obtain the Porod invariant:

            Q = integral_0^inf [I_fit(q) - background] * q**2 dq

        The constant `background` term is subtracted before integration
        since it is an incoherent contribution (not part of the coherent
        scattering signal) and would otherwise make the integral diverge
        over an extended q-range.

        Parameters
        ----------
        azimuth : float, optional
            Central azimuthal angle (°) passed to `extract_radial_profile`
            (default: 0).
        width : float, optional
            Angular sector full width (°) passed to `extract_radial_profile`.
            Default is 360 (full ring, isotropic radial profile).
        save_profile : bool, optional
            If True, also save the raw radial profile extracted via
            `extract_radial_profile` (default: False).
        q_fit_range : tuple(float, float) or None, optional
            (qmin, qmax) restricting the data used for the fit. If None,
            all finite, strictly positive points are used.
        p0 : dict or None, optional
            Initial guesses for a subset of {'scale', 'rg', 's',
            'porod_exp', 'background'}. Missing entries are estimated
            automatically; in particular, if 'rg' is not given, several
            candidate seeds spanning the measured q-range are tried and
            the best fit (lowest chi²) is kept, since Guinier-Porod fits
            are prone to local minima.
        fixed : dict or None, optional
            Parameters held fixed at the given value during the fit, e.g.
            {'porod_exp': 4.0} to impose Porod's law for a sharp interface.
        bounds : dict or None, optional
            Per-parameter (min, max) bounds overriding the defaults.
        q_min_extrap, q_max_extrap : float, optional
            Bounds (Å⁻¹) of the q-range over which the fitted model is
            evaluated and integrated to compute the invariant.
        n_points : int, optional
            Number of log-spaced points used to sample the fitted model
            over [q_min_extrap, q_max_extrap].
        plot : bool, optional
            Plot the experimental data, the fit and the extrapolation.
        save : bool, optional
            Save the fit parameters and invariant value to a text file.
        output_dir : str or None, optional
            Output directory. If None, defaults to
            `<self.path>/porod_invariant/`.

        Returns
        -------
        invariant : float
            Porod invariant Q (units follow those of q and I).
        popt : dict
            Fitted Guinier-Porod parameters
            {'scale', 'rg', 's', 'porod_exp', 'background'}.
        """
        if not _SASMODELS_AVAILABLE:
            raise ImportError(
                "sasmodels is required to compute the Porod invariant "
                "(pip install sasmodels)."
            )

        q, I = self.extract_radial_profile(
            azimuth=azimuth, width=width, save=save_profile, output_dir=output_dir
        )
        q = np.asarray(q, dtype=float)
        I = np.asarray(I, dtype=float)

        valid = np.isfinite(q) & np.isfinite(I) & (q > 0) & (I > 0)
        q_fit, I_fit = q[valid], I[valid]

        if q_fit_range is not None:
            qmin, qmax = q_fit_range
            sel = (q_fit >= qmin) & (q_fit <= qmax)
            q_fit, I_fit = q_fit[sel], I_fit[sel]

        order = np.argsort(q_fit)
        q_fit, I_fit = q_fit[order], I_fit[order]

        if len(q_fit) < 5:
            raise ValueError("Not enough valid data points to fit the Guinier-Porod model.")

        model = load_model('guinier_porod')
        kernel = model.make_kernel([q_fit])

        param_names = ['scale', 'rg', 's', 'porod_exp', 'background']
        fixed = dict(fixed) if fixed else {}
        free_names = [name for name in param_names if name not in fixed]

        # Automatic initial guesses
        scale0 = I_fit[0]
        background0 = max(np.percentile(I_fit, 1), 0.0)

        default_p0 = dict(scale=scale0, rg=None, s=1.0, porod_exp=4.0, background=background0)
        if p0:
            default_p0.update(p0)
        default_p0.update(fixed)

        default_bounds = dict(
            scale=(0.0, np.inf),
            rg=(1e-3, np.inf),
            s=(0.0, 2.0),
            porod_exp=(1.0, 4.0),
            background=(0.0, np.inf),
        )
        if bounds:
            default_bounds.update(bounds)

        lower_vec = [default_bounds[name][0] for name in free_names]
        upper_vec = [default_bounds[name][1] for name in free_names]

        def model_Iq(_q, *params):
            pars = dict(zip(free_names, params))
            pars.update(fixed)
            return call_kernel(kernel, {name: pars[name] for name in param_names})

        def run_fit(rg_guess):
            trial_p0 = dict(default_p0)
            if trial_p0['rg'] is None:
                trial_p0['rg'] = rg_guess
            p0_vec = [trial_p0[name] for name in free_names]
            popt_vec, pcov = curve_fit(
                model_Iq, q_fit, I_fit, p0=p0_vec,
                bounds=(lower_vec, upper_vec), maxfev=20000, x_scale='jac'
            )
            resid = (model_Iq(q_fit, *popt_vec) - I_fit) / I_fit
            return popt_vec, pcov, np.sum(resid ** 2)

        if 'rg' in free_names and (not p0 or 'rg' not in p0):
            # Multi-start on the initial Rg guess: Guinier-Porod fits are
            # prone to local minima, so several candidate seeds spanning
            # the measured q-range are tried and the best (lowest chi²) is
            # kept, instead of relying on a single fragile estimate.
            rg_candidates = [1.0 / q_fit[int(len(q_fit) * p / 100)] for p in (10, 25, 50, 75, 90)]
        else:
            rg_candidates = [default_p0['rg'] if default_p0['rg'] is not None else 50.0]

        best = None
        for rg_guess in rg_candidates:
            try:
                popt_vec, pcov, chi2 = run_fit(rg_guess)
            except RuntimeError:
                continue
            if best is None or chi2 < best[2]:
                best = (popt_vec, pcov, chi2)

        if best is None:
            raise RuntimeError("Guinier-Porod fit failed to converge for all initial guesses tried.")

        popt_vec, pcov, _ = best
        popt = dict(zip(free_names, popt_vec))
        popt.update(fixed)

        print("Guinier-Porod fit results:")
        for name in param_names:
            print(f"  {name} = {popt[name]:.6g}")

        # Evaluate the fitted model over the extrapolated q-range and integrate
        q_grid = np.logspace(np.log10(q_min_extrap), np.log10(q_max_extrap), n_points)
        kernel_grid = model.make_kernel([q_grid])
        I_grid = call_kernel(kernel_grid, popt)
        I_grid_corrected = I_grid - popt['background']

        invariant = np.trapz(I_grid_corrected * q_grid ** 2, q_grid)
        print(f"Porod invariant Q = {invariant:.6g}")

        I_fit_model = call_kernel(kernel, popt)

        if output_dir is None:
            output_dir = os.path.join(self.path, 'porod_invariant')
        if save:
            os.makedirs(output_dir, exist_ok=True)
            outputfile = os.path.join(
                output_dir, f'{self.samplename}_{self.file_number}_porod_invariant.dat'
            )
            with open(outputfile, 'w') as f:
                f.write("# Guinier-Porod fit parameters\n")
                for name in param_names:
                    f.write(f"# {name} = {popt[name]:.6g}\n")
                f.write(f"# Porod invariant Q = {invariant:.6g}\n")
                f.write("q(A^-1) I_exp I_model\n")
                np.savetxt(f, np.column_stack([q_fit, I_fit, I_fit_model]))
            print(f"Porod invariant results saved to: {outputfile}")

        if plot:
            fig, ax = plt.subplots(figsize=(6, 5), dpi=150)
            ax.loglog(q_fit, I_fit, 'o', ms=3, color='gray', label='Experimental data')
            ax.loglog(q_fit, I_fit_model, '-', color='red', label='Guinier-Porod fit')
            ax.loglog(q_grid, I_grid, '--', color='blue', alpha=0.5, label='Extrapolation')
            ax.set_xlabel(r"$q$ (Å$^{-1}$)")
            ax.set_ylabel("Intensity")
            ax.legend()
            ax.set_title(f"{self.samplename} — Porod invariant Q = {invariant:.4g}")
            plt.tight_layout()
            if save:
                figname = os.path.join(
                    output_dir, f'{self.samplename}_{self.file_number}_porod_invariant.png'
                )
                fig.savefig(figname, dpi=200)
            plt.show()

        return invariant, popt




    def find_main_orientation(self, qvalue=0.01, threshold=0.05):
        """
        Estimate the dominant axial orientation by fitting a periodic
        von Mises profile to the azimuthal intensity distribution.

        Returns the orientation in [-90, 90).
        """
        print('Estimating main orientation based on refined azimuthal profile at q = {:.3f} Å⁻¹...'.format(qvalue))
        chi, I = self.extract_azimuthal_profile(
            qvalue=qvalue, threshold=threshold
        )

        chi = np.asarray(chi, dtype=float)
        I = np.asarray(I, dtype=float)

        valid = np.isfinite(chi) & np.isfinite(I)
        chi, I = chi[valid], I[valid]

        if len(I) < 5:
            return np.nan

        order = np.argsort(chi)
        chi, I = chi[order], I[order]

        # Initial estimate: maximum of the measured profile
        i_max = np.argmax(I)
        angle0 = chi[i_max]

        # Fit both peaks simultaneously using 180-degree periodicity
        def model(angle, baseline, amplitude, kappa, center):
            rad = np.deg2rad(2 * (angle - center))
            return baseline + amplitude * np.exp(
                kappa * (np.cos(rad) - 1)
            )

        baseline0 = np.percentile(I, 10)
        amplitude0 = max(I.max() - baseline0, 1e-12)

        try:
            popt, _ = curve_fit(
                model,
                chi,
                I,
                p0=[baseline0, amplitude0, 2.0, angle0],
                bounds=(
                    [-np.inf, 0, 1e-4, angle0 - 90],
                    [np.inf, np.inf, 100, angle0 + 90]
                ),
                maxfev=10000
            )

            angle = popt[3]
            return float((angle + 90) % 180 - 90)

        except (RuntimeError, ValueError):
            return np.nan



    def calibrate_intensity(self, theoretical_SLD=6.52e-6, q_fit_range=[0.01,0.1]):
        """
        Determine the absolute intensity calibration coefficient from a
        reference solvent dataset (e.g. water, hexane...).

        This method should be run once on a SAXSProcessor instance built
        from a pure-solvent reference measurement. Since such a solvent has
        no coherent large-scale structure, its radial intensity profile is
        essentially flat (q-independent) over the measured q-range, and its
        mean value can be compared to the solvent's known scattering length
        density to derive a calibration factor. The returned coefficient is
        not applied to this instance; it is meant to be passed as
        `intensity_calibration_coeff` when instantiating `SAXSProcessor`
        for subsequent sample datasets.

        Parameters
        ----------
        theoretical_SLD : float, optional
            Known scattering length density of the reference solvent used
            as the calibration standard (default: 6.52e-6, hexane; 9.47e-6, water), .
        q_fit_range : list or tuple of float, optional
            [qmin, qmax] (Å⁻¹) over which the measured intensity is
            averaged (default: [0.01, 0.1]).

        Returns
        -------
        calibration_coefficient : float
            Ratio `theoretical_SLD / mean(I(q))` over `q_fit_range`, to be
            used as `intensity_calibration_coeff` for later datasets.
        """
        q, I = self.extract_radial_profile(
                    azimuth=0, width=360, save=False)
        q = np.asarray(q, dtype=float)
        I = np.asarray(I, dtype=float)

        valid = np.isfinite(q) & np.isfinite(I) & (q > 0) & (I > 0)
        q_fit, I_fit = q[valid], I[valid]

        # Vaerage data in the specified q_fit_range
        qmin, qmax = q_fit_range
        sel = (q_fit >= qmin) & (q_fit <= qmax)
        I_fit_range = I_fit[sel]
        Iexperimental = np.mean(I_fit_range)

        calibration_coefficient = theoretical_SLD / Iexperimental

        return calibration_coefficient