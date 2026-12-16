"""
Module pour le fitting 2D avec SASView/Bumps
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad

import sasmodels
import sasmodels.core
import sasmodels.data
import sasmodels.bumps_model
from sasmodels.data import plot_theory
import sasmodels.weights
import os as _os
# Maier-Saupe orientation distributions, if the files are next to the notebook (or in this package)
for _folder in (_os.getcwd(), _os.path.dirname(__file__)):
    for _name in ('maier_saupe.py', 'maier_saupe_eq.py'):
        if _os.path.exists(_os.path.join(_folder, _name)):
            sasmodels.weights.load_weights(_os.path.join(_folder, _name))

import bumps
import bumps.fitters
import bumps.fitproblem

# define matplotlib default values for better visualization
plt.rc('font', size=14) # default fontsize
plt.rc('axes', titlesize=16)
plt.rc('axes', labelsize=16)
plt.rc('xtick', labelsize=14)
plt.rc('ytick', labelsize=14)
plt.rc('legend', fontsize=14)
plt.rc('legend', title_fontsize=14)
plt.rc('figure', titlesize=18)
plt.rc("figure", figsize=(5,5))
plt.rc("lines", linewidth=3)
plt.rc('image', cmap='jet')



def roi_mask(qx, qy, roi_params=None):
    """Boolean array, True for the points KEPT by the region of interest.

    roi_params : dict, None or False
        False                -> no ROI (every point kept)
        None                 -> the default of version 0.2.3:
                                {'qmax_x': 0.08, 'qmax_y': 0.03, 'q_center': 0.01}
        dict, any of (as in the SasView mask editor):
          'qmax_x', 'qmax_y'  |qx| < qmax_x and |qy| < qmax_y           (old keys, kept)
          'q_center'          remove the disc |q| < q_center (beam stop)  (old key, kept)
          'q_range'           (qmin, qmax): ring qmin <= |q| <= qmax
          'box'               (qx_min, qx_max, qy_min, qy_max): keep this rectangle
          'sectors'           [(chi0, half_width), ...] in degrees, chi from +qx towards +qy;
                              with 'mirror': True (default) chi0 + 180 is kept too
          'exclude_boxes'     [(qx_min, qx_max, qy_min, qy_max), ...] rectangles removed
                              (beam-stop arm, detector gap, a streak)
    """
    keep = np.ones(np.shape(qx), dtype=bool)
    if roi_params is False:
        return keep
    if roi_params is None:
        roi_params = {'qmax_x': 0.08, 'qmax_y': 0.03, 'q_center': 0.01}
    q = np.hypot(qx, qy)
    if 'qmax_x' in roi_params:
        keep &= np.abs(qx) < roi_params['qmax_x']
    if 'qmax_y' in roi_params:
        keep &= np.abs(qy) < roi_params['qmax_y']
    if 'q_center' in roi_params:
        keep &= q > roi_params['q_center']
    if roi_params.get('q_range') is not None:
        qmin, qmax = roi_params['q_range']
        keep &= (q >= qmin) & (q <= qmax)
    if roi_params.get('box') is not None:
        x0, x1, y0, y1 = roi_params['box']
        keep &= (qx >= x0) & (qx <= x1) & (qy >= y0) & (qy <= y1)
    if roi_params.get('sectors'):
        chi = np.degrees(np.arctan2(qy, qx))
        insec = np.zeros(np.shape(qx), dtype=bool)
        for chi0, half in roi_params['sectors']:
            for c in ([chi0, chi0 + 180.0] if roi_params.get('mirror', True) else [chi0]):
                insec |= np.abs((chi - c + 180.0) % 360.0 - 180.0) <= half
        keep &= insec
    for x0, x1, y0, y1 in roi_params.get('exclude_boxes', []):
        keep &= ~((qx >= x0) & (qx <= x1) & (qy >= y0) & (qy <= y1))
    return keep


def set_dispersion(params, pd_n=None, pd_nsigma=None, pd_type=None):
    """Fill in <par>_pd_n / _pd_nsigma / _pd_type for every <par>_pd given in `params`,
    unless they are already set there. Returns a new dict.

    pd_n, pd_nsigma, pd_type : a single value for all polydisperse parameters, or a dict
    {'theta': 15, 'radius': 35, ...} per parameter. sasmodels defaults are 35 points and
    3 sigma; orientation spreads (theta, phi, psi) in a 2D fit cost n_theta x n_phi x ...
    evaluations per point, so 10-15 points each is usually enough to fit and 35 to check.
    """
    out = dict(params)
    for key in list(params):
        if not key.endswith('_pd'):
            continue
        par = key[:-3]
        for suffix, value in (('_pd_n', pd_n), ('_pd_nsigma', pd_nsigma), ('_pd_type', pd_type)):
            v = value.get(par) if isinstance(value, dict) else value
            if v is not None and (par + suffix) not in params:
                out[par + suffix] = v
    return out


def fit_2d_data(
    filename,
    model_name,
    params,
    roi_params=None,
    fit_ranges=None,
    slicing=10,
    error_coeff=0.05,
    I_min=0.0001,
    fit_method='lm',
    fit_steps=20,
    ftol=1.5e-08,
    xtol=1.5e-08,
    verbose=True,
    plot_results=True,
    mask=None,
    pd_n=None,
    pd_nsigma=None,
    pd_type=None,
    cutoff=1e-5,
):
    """
    2D fit with SASView / Bumps.

    Points are never removed from the data: like in SasView, every point that is not used
    is masked (data.mask = True), so the file keeps its detector grid, the plots show the
    whole image, and the Mask column of files written by export_sasview is respected.

    Parameters
    ----------
    filename : str or sasmodels Data2D
        2D data file (.dat, any layout written by export_sasview) or data already loaded
    model_name : str or sasmodels kernel
        SASView model name (e.g. 'elliptical_cylinder') or a model loaded with load_model
    params : dict
        Model parameters (may include *_pd, *_pd_n, *_pd_nsigma, *_pd_type)
    roi_params : dict, None or False
        Region of interest, see roi_mask(). None keeps the default of version 0.2.3,
        False uses the whole image.
    fit_ranges : dict
        {'param_name': (min, max)}: parameters to fit
    slicing : int
        Keep every k-th used point (k=1 keeps all)
    error_coeff : float or None
        dI = error_coeff * I (default 5 %, as before). None uses the error column of the
        file (counting statistics from export_sasview).
    I_min : float
        Points with I <= I_min are not used
    mask : bool array, optional
        Extra points to exclude (True = excluded), same shape as the data
    pd_n, pd_nsigma, pd_type : int / float / str, or dict per parameter
        Number of points, width in sigma and distribution of every polydisperse parameter
        (see set_dispersion). Lower pd_n makes 2D fits with orientation spreads much faster.
    cutoff : float
        sasmodels polydispersity cutoff (use 0 for the discrete size distributions)
    fit_method, fit_steps, ftol, xtol, verbose, plot_results : as before

    Returns
    -------
    dict with 'model', 'experiment', 'problem', 'results', 'data_reduced', 'kernel'
    """
    # 1. Load data
    if isinstance(filename, str):
        if verbose:
            print(f"Loading data from {filename}...")
        data2d = sasmodels.data.load_data(filename)
    else:
        data2d = filename
    if not hasattr(data2d, 'qx_data'):
        raise ValueError(f"{filename} was read as 1D data: SasView needs a full rectangle of the "
                         "detector grid; export it again with export_sasview(layout='sasview')")

    I_all = np.asarray(data2d.data, dtype=float)
    qx_all = np.asarray(data2d.qx_data, dtype=float)
    qy_all = np.asarray(data2d.qy_data, dtype=float)
    file_mask = np.asarray(getattr(data2d, 'mask', None) if getattr(data2d, 'mask', None) is not None
                           else np.zeros(I_all.shape, bool), dtype=bool)

    # 2. Points used: not masked in the file, inside the ROI, I > I_min, finite
    use = ~file_mask & roi_mask(qx_all, qy_all, roi_params) & np.isfinite(I_all) & (I_all > I_min)
    if mask is not None:
        use &= ~np.asarray(mask, dtype=bool)
    n_roi = int(use.sum())
    if slicing > 1:                       # every k-th used point
        idx = np.flatnonzero(use)
        use[:] = False
        use[idx[::slicing]] = True

    if error_coeff is None:
        err = np.asarray(data2d.err_data, dtype=float)
        if np.allclose(err[use], 1.0):
            print("WARNING: the file has no real error column (all 1); using sqrt(I)")
            err = np.sqrt(np.maximum(I_all, 1.0))
    else:
        err = error_coeff * np.abs(I_all)
    err = np.where(err > 0, err, 1.0)

    data_reduced_ROI = sasmodels.data.Data2D(x=qx_all, y=qy_all, z=I_all, dz=err)
    data_reduced_ROI.mask = ~use
    if verbose:
        print(f"Points: {I_all.size:,} in the data, {n_roi:,} in the ROI and not masked, "
              f"{int(use.sum()):,} used for the fit (slicing {slicing})")

    # 3. Model
    if verbose:
        print(f"Loading model: {model_name}")
    kernel = sasmodels.core.load_model(model_name) if isinstance(model_name, str) else model_name
    params = set_dispersion(params, pd_n=pd_n, pd_nsigma=pd_nsigma, pd_type=pd_type)
    model = sasmodels.bumps_model.Model(model=kernel, **params)

    if fit_ranges is not None:
        if verbose:
            print("Applying fitting ranges...")
        for param_name, (min_val, max_val) in fit_ranges.items():
            if hasattr(model, param_name):
                getattr(model, param_name).range(min_val, max_val)
                if verbose:
                    print(f"  {param_name}: [{min_val}, {max_val}]")
            else:
                print(f"  WARNING: {param_name} is not a parameter of {model_name}")

    experiment = sasmodels.bumps_model.Experiment(data=data_reduced_ROI, model=model, cutoff=cutoff)

    if plot_results:
        plt.figure(figsize=(10, 5))
        plot_theory(data_reduced_ROI, experiment.theory(), view="log", limits=[0.1, 100])
        plt.title("Initial model (before fit)")
        plt.show()

    if verbose:
        print(f"\nStarting fit (method: {fit_method}, steps: {fit_steps})...")
    problem = bumps.fitproblem.FitProblem(experiment)
    results = bumps.fitters.fit(problem, method=fit_method, steps=fit_steps,
                                ftol=ftol, xtol=xtol, verbose=verbose)

    if plot_results:
        plt.figure(figsize=(10, 5))
        experiment.plot()
        plt.title("Fit result")
        plt.show()

    if verbose:
        print("\n=== Fit summary ===")
        print(problem.summarize())
        print(f"\nChi² = {problem.chisq():.4f}")

    return {
        'model': model,
        'experiment': experiment,
        'problem': problem,
        'results': results,
        'data_reduced': data_reduced_ROI,
        'kernel': kernel
    }


def get_fitted_parameters(fit_result):
    """
    Extrait les paramètres fittés d'un résultat de fit.
    
    Paramètres
    ----------
    fit_result : dict
        Dictionnaire retourné par fit_2d_data()
    
    Retour
    ------
    dict
        Dictionnaire des paramètres fittés avec leurs valeurs
    """
    model = fit_result['model']
    problem = fit_result['problem']
    
    fitted_params = {}
    labels = problem.labels()
    values = fit_result['results'].x
    errors = fit_result['results'].dx
    
    for i, label in enumerate(labels):
        fitted_params[label] = {
            'value': values[i],
            'error': errors[i] if errors is not None else None
        }
    
    return fitted_params


def print_fitted_parameters(fit_result):
    """
    Affiche les paramètres fittés de manière formatée.
    
    Paramètres
    ----------
    fit_result : dict
        Dictionnaire retourné par fit_2d_data()
    """
    fitted_params = get_fitted_parameters(fit_result)
    
    print("\n=== Fitted parameters ===")
    for param_name, param_info in fitted_params.items():
        if param_info['error'] is not None:
            print(f"{param_name:20s} = {param_info['value']:10.4f} ± {param_info['error']:10.4f}")
        else:
            print(f"{param_name:20s} = {param_info['value']:10.4f}")


def calculate_nematic_order_parameter(distribution_type, pd_value, x0=90):
    """
    Calculate the nematic order parameter S for different angular distributions.
    
    The nematic order parameter is defined as:
    S = <P2(cos(theta))> where P2 is the second Legendre polynomial
    P2(x) = 0.5 * (3*x^2 - 1)
    
    Parameters
    ----------
    distribution_type : str
        Type of angular distribution:
        - 'gaussian': Gaussian distribution
        - 'maier_saupe': Maier-Saupe distribution
    pd_value : float
        Polydispersity parameter:
        - For 'gaussian': sigma in degrees (width of the distribution)
        - For 'maier_saupe': m parameter (strength of alignment)
    x0 : float, optional
        Central angle in degrees (default: 90)
        For orientation along the director axis
    
    Returns
    -------
    float
        Nematic order parameter S (between -0.5 and 1)
        S = 1: perfect alignment
        S = 0: isotropic (random orientation)
        S = -0.5: perpendicular alignment
    
    Examples
    --------
    >>> # Gaussian with sigma = 15 degrees
    >>> S = calculate_nematic_order_parameter('gaussian', 15)
    >>> print(f"S = {S:.4f}")
    
    >>> # Maier-Saupe with m = 10
    >>> S = calculate_nematic_order_parameter('maier_saupe', 10)
    >>> print(f"S = {S:.4f}")
    """
    
    # Legendre polynomial P2
    def P2(theta):
        return 0.5 * (3 * np.cos(theta)**2 - 1)
    
    if distribution_type.lower() == 'gaussian':
        # Convert sigma from degrees to radians
        sigma_rad = np.deg2rad(pd_value)
        x0_rad = np.deg2rad(x0)
        
        # Gaussian distribution
        def gaussian_dist(theta, sigma):
            return np.exp(-(theta)**2 / (2 * sigma**2))
        
        # Numerator: <P2> weighted by distribution
        def numerator_integrand(theta):
            return P2(theta) * gaussian_dist(theta, sigma_rad) * np.sin(theta)
        
        # Denominator: normalization
        def denominator_integrand(theta):
            return gaussian_dist(theta, sigma_rad) * np.sin(theta)
        
        numerator, _ = quad(numerator_integrand, 0, np.pi, epsabs=1e-10, epsrel=1e-10)
        denominator, _ = quad(denominator_integrand, 0, np.pi, epsabs=1e-10, epsrel=1e-10)
        
        return numerator / denominator
    
    elif distribution_type.lower() in ['maier_saupe', 'maier-saupe', 'maiersaupe']:
        # m is the Maier-Saupe parameter (strength)
        m = pd_value
        x0_rad = np.deg2rad(x0)
        
        # Maier-Saupe distribution: exp(m * cos^2(theta))
        def maier_saupe_dist(theta, m, x0):
            return np.exp(m * np.cos(theta - x0)**2)
        
        # Numerator
        def numerator_integrand(theta):
            return P2(theta - x0_rad) * maier_saupe_dist(theta, m, x0_rad) * np.sin(theta)
        
        # Denominator
        def denominator_integrand(theta):
            return maier_saupe_dist(theta, m, x0_rad) * np.sin(theta)
        
        numerator, _ = quad(numerator_integrand, 0, np.pi, epsabs=1e-10, epsrel=1e-10)
        denominator, _ = quad(denominator_integrand, 0, np.pi, epsabs=1e-10, epsrel=1e-10)
        
        return numerator / denominator
    
    else:
        raise ValueError(f"Unknown distribution type: {distribution_type}. "
                        f"Supported types: 'gaussian', 'maier_saupe'")


def calculate_nematic_order_from_fit(fit_result, angle_param='theta', distribution_type=None):
    """
    Calculate nematic order parameter from fit results.
    
    Parameters
    ----------
    fit_result : dict
        Dictionary returned by fit_2d_data()
    angle_param : str, optional
        Name of the angular parameter ('theta' or 'phi', default: 'theta')
    distribution_type : str, optional
        Type of distribution ('gaussian' or 'maier_saupe').
        If None, it will be detected from the model parameters.
    
    Returns
    -------
    dict
        Dictionary containing:
        - 'S': nematic order parameter
        - 'distribution_type': type of distribution used
        - 'pd_value': polydispersity parameter value
        - 'angle_value': central angle value
    
    Examples
    --------
    >>> result = fit_2d_data(...)
    >>> nematic_info = calculate_nematic_order_from_fit(result, angle_param='theta')
    >>> print(f"S_theta = {nematic_info['S']:.4f}")
    """
    model = fit_result['model']
    
    # Get the polydispersity type and value
    pd_type_attr = f"{angle_param}_pd_type"
    pd_value_attr = f"{angle_param}_pd"
    angle_attr = angle_param
    
    if not hasattr(model, pd_type_attr):
        raise ValueError(f"Model does not have parameter: {pd_type_attr}")
    
    # Helper function to get value from model parameter
    def get_param_value(obj):
        """Get value from parameter object or return directly if it's already a value"""
        if hasattr(obj, 'value'):
            return obj.value
        else:
            return obj
    
    # Auto-detect distribution type if not provided
    if distribution_type is None:
        distribution_type = get_param_value(getattr(model, pd_type_attr))
    
    pd_value = get_param_value(getattr(model, pd_value_attr))
    angle_value = get_param_value(getattr(model, angle_attr))
    
    # Calculate S
    S = calculate_nematic_order_parameter(distribution_type, pd_value, x0=angle_value)
    
    return {
        'S': S,
        'distribution_type': distribution_type,
        'pd_value': pd_value,
        'angle_value': angle_value,
        'angle_param': angle_param
    }


def print_nematic_order(fit_result, angle_params=['theta', 'phi']):
    """
    Print nematic order parameters for specified angles.
    
    Parameters
    ----------
    fit_result : dict
        Dictionary returned by fit_2d_data()
    angle_params : list of str, optional
        List of angle parameters to analyze (default: ['theta', 'phi'])
    
    Examples
    --------
    >>> result = fit_2d_data(...)
    >>> print_nematic_order(result)
    """
    print("\n=== Nematic Order Parameters ===")
    
    for angle_param in angle_params:
        try:
            nematic_info = calculate_nematic_order_from_fit(fit_result, angle_param=angle_param)
            
            print(f"\n{angle_param.upper()}:")
            print(f"  Distribution type: {nematic_info['distribution_type']}")
            print(f"  Central angle:     {nematic_info['angle_value']:.2f}°")
            print(f"  PD parameter:      {nematic_info['pd_value']:.4f}")
            print(f"  Order parameter S: {nematic_info['S']:.5f}")
            
        except (AttributeError, ValueError) as e:
            print(f"\n{angle_param.upper()}: Could not calculate (no polydispersity or {e})")


if __name__ == "__main__":
    # Exemple d'utilisation
    print("Module sasview_fit2d chargé avec succès!")
    print("\nExemple d'utilisation:")
    print("""
    from sasview_fit2d import fit_2d_data
    
    # Définir les paramètres du modèle
    params = {
        "phi": 90, "theta": 90, "psi": 0,
        "theta_pd_type": 'gaussian',
        "theta_pd": 15,
        "theta_pd_n": 100,
        "theta_pd_nsigma": 3,
        "phi_pd_type": 'gaussian',
        "phi_pd": 15,
        "phi_pd_n": 100,
        "phi_pd_nsigma": 3,
        "axis_ratio": 1,
        "radius_minor": 141,
        "radius_minor_pd_type": 'gaussian',
        "radius_minor_pd": 0.06,
        "radius_minor_pd_n": 8,
        "radius_minor_pd_nsigma": 4,
        "length": 10000,
        "background": 1,
        "scale": 0.02
    }
    
    # Définir les plages de fit
    fit_ranges = {
        'scale': (0.005, 0.1),
        'background': (0.01, 10),
        'theta_pd': (12, 16),
        'phi_pd': (12, 16)
    }
    
    # Définir la ROI
    roi_params = {
        'qmax_x': 0.08,
        'qmax_y': 0.03,
        'q_center': 0.01
    }
    
    # Lancer le fit
    result = fit_2d_data(
        filename="./E-field-isotropic/280V_240.dat",
        model_name="elliptical_cylinder",
        params=params,
        roi_params=roi_params,
        fit_ranges=fit_ranges,
        slicing=10
    )
    """)
