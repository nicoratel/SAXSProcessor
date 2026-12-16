"""Export every image of SWING NeXus/HDF5 files to SASView 2D .dat files.

Usage (in a terminal, once the package is installed with `pip install -e .`):

    saxsprocessor-export-frames DATAFILE MASKFILE [--frames all|mean|0,5,10] [--bin 4] [--qmax 0.05]
                            [--qmin 0] [--roi QXMIN QXMAX QYMIN QYMAX] [--sector CHI0 HALFWIDTH]
                            [--stride K] [--compact] [--out FOLDER]

    DATAFILE  one .nxs/.h5 file, or a folder (all .nxs and .h5 files in it are exported)
    MASKFILE  the SWING mask (.txt, ';' separated, same binning as the data)
              or a mask already converted to .edf

Examples:
    saxsprocessor-export-frames "images/Structural color/bizien_00040_2026-03-19_14-34-28.nxs" images/mask_bizien_6kev_6m_bin1_march26.txt
    saxsprocessor-export-frames "images/Structural color" images/mask_bizien_6kev_6m_bin1_march26.txt --frames 0,10,20
    saxsprocessor-export-frames images/Nematic images/mask_hamon_6m_ex_apr25.txt --frames mean

    # recommended for 2D fitting (about 150 000 points, ~12 MB per file, opens in SasView):
    saxsprocessor-export-frames "images/Structural color/bizien_00040_2026-03-19_14-34-28.nxs" images/mask_bizien_6kev_6m_bin1_march26.txt --frames 59 --bin 4 --qmax 0.05

Reduction options (see saxsprocessor/sasview2d.py):
    --bin n          n x n pixel binning
    --qmax, --qmin   keep qmin <= |q| <= qmax, all directions
    --roi            rectangular box in qx, qy
    --sector         azimuthal slice (degrees from +qx towards +qy), opposite side kept too; repeatable
    --stride k       keep every k-th point along each axis
    --compact        only the kept points, 4 columns (not for the SasView GUI)
"""
import argparse
import glob
import os
import time
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

from .filereaders import h5File_SWING
from .saxsprocessor import SAXSProcessor


def file_number(path):
    return h5File_SWING._extract_number(type("F", (), {"file": path})())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datafile", help=".nxs/.h5 file, or a folder of such files")
    parser.add_argument("maskfile", help="SWING mask (.txt) or converted mask (.edf)")
    parser.add_argument("--frames", default="all",
                        help="'all' (default): every image; 'mean': average of the images; or a list such as 0,5,10")
    parser.add_argument("--bin", type=int, default=1, help="n x n pixel binning (default 1 = none)")
    parser.add_argument("--qmax", type=float, default=None, help="keep |q| <= qmax (1/Angstrom)")
    parser.add_argument("--qmin", type=float, default=0.0, help="keep |q| >= qmin (with --qmax)")
    parser.add_argument("--roi", type=float, nargs=4, metavar=("QXMIN", "QXMAX", "QYMIN", "QYMAX"),
                        help="rectangular box in qx, qy")
    parser.add_argument("--sector", type=float, nargs=2, action="append", metavar=("CHI0", "HALFWIDTH"),
                        help="azimuthal slice in degrees; the opposite sector is kept too")
    parser.add_argument("--stride", type=int, default=1, help="keep every k-th point along each axis")
    parser.add_argument("--compact", action="store_true",
                        help="write only the kept points, 4 columns (does not open in the SasView GUI)")
    parser.add_argument("--out", default=None, help="output folder (default: <data folder>/sasview_exports)")
    args = parser.parse_args()

    if os.path.isdir(args.datafile):
        files = glob.glob(os.path.join(args.datafile, "*.nxs")) + glob.glob(os.path.join(args.datafile, "*.h5"))
        files = sorted(files, key=file_number)
    else:
        files = [args.datafile]
    if not files:
        raise SystemExit(f"No .nxs or .h5 file found in {args.datafile}")

    mask = args.maskfile          # .edf, SWING .txt or .npy: SAXSProcessor reads all three

    q_range = (args.qmin, args.qmax) if args.qmax is not None else None
    options = dict(q_range=q_range, binning=args.bin, roi=args.roi, sectors=args.sector,
                   stride=args.stride, layout="compact" if args.compact else "sasview")

    for path in files:
        n_frames = h5File_SWING(path, frame=0).nb_frames_stored
        if args.frames == "all":
            frames = list(range(n_frames))
        elif args.frames == "mean":
            frames = ["mean"]
        else:
            frames = [int(k) for k in args.frames.split(",")]
        print(f"\n{os.path.basename(path)}: {n_frames} image(s), exporting {len(frames)}")
        for k in frames:
            t = time.time()
            proc = SAXSProcessor(path, instrument="SWING", mask=mask, frame=k)
            out = proc.export_sasview(output_dir=args.out, **options)
            print(f"   frame {k}: {time.time() - t:.1f} s -> {out}")


if __name__ == "__main__":
    main()
