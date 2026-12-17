"""
Polynomial Coefficient Generator for Flatfield Correction
Generates polynomial coefficients from camera RAW or TIFF white board reference images

For RTI in Cultural Heritage: Capture white board at object position for each LED to model 
combined lens vignetting + LED illumination patterns (hotspots, falloff, colour variations)

Supports polynomial degrees 3-9 (default 5) to match lighting complexity.

Author: Xavier Aure Calvet
Version: 1.2.1
"""

import os
import argparse
import numpy as np
import cv2
import rawpy
import tifffile
import pickle  # For saving polynomial coefficients
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

# Output primaries for RAW decoding. Linearity comes from gamma=(1, 1); the
# colour space is a separate choice. Up to v1.2.0 this was ColorSpace.raw
# (the camera's native RGB, no colour matrix), so "sRGB" TIFF/JPEG outputs
# were really camera RGB with an sRGB curve, visibly desaturated, and
# per-channel flats were fitted in camera space. Use linear sRGB, the same
# space normal_and_albedo_generation.py decodes to.
COLORSPACE_ENUM = getattr(rawpy, "ColorSpace", None)
LINEAR_OUTPUT_COLORSPACE = getattr(COLORSPACE_ENUM, "sRGB", None) if COLORSPACE_ENUM is not None else None
COEFFICIENT_COLOUR_SPACE = 'linear sRGB'

# Supported input extensions: camera RAW (any format LibRaw/rawpy decodes)
# plus 8/16-bit TIFF. Keep this list in sync with flatfield_main.py.
RAW_EXTENSIONS = (
    '.arw', '.srf', '.sr2',           # Sony
    '.nef', '.nrw',                   # Nikon
    '.cr2', '.cr3', '.crw',           # Canon
    '.raf',                           # Fujifilm
    '.rw2',                           # Panasonic
    '.orf',                           # Olympus / OM System
    '.pef',                           # Pentax
    '.dng',                           # Adobe / Leica / phones
    '.iiq',                           # Phase One
    '.3fr', '.fff',                   # Hasselblad
    '.raw', '.rwl',                   # Leica
    '.mrw',                           # Minolta
    '.x3f',                           # Sigma
)
TIFF_EXTENSIONS = ('.tif', '.tiff')
INPUT_EXTENSIONS = RAW_EXTENSIONS + TIFF_EXTENSIONS


def parse_arguments():
    parser = argparse.ArgumentParser(
        description='Generate polynomial coefficients from camera RAW or TIFF white board flatfield images.',
        epilog='Example: python calculate_polynomial_coefficients.py --per-channel'
    )
    parser.add_argument('--per-channel', action='store_true', 
                       help='Fit separate polynomials for R, G, B channels (more accurate for color-dependent effects)')
    parser.add_argument('--degree', type=int, default=5, choices=[3, 5, 7, 9],
                       help='Polynomial degree (default: 5). Use 7 or 9 for sharp LED hotspots')
    parser.add_argument('--flat-dir', type=str, default='RTI_flats',
                       help='Directory containing white board RAW/TIFF images (default: RTI_flats)')
    parser.add_argument('--output-dir', type=str, default='flat_coeffs',
                       help='Output directory for coefficient files (default: flat_coeffs)')
    parser.add_argument('--fit-subsample', type=int, default=4,
                       help='Fit the polynomial on every Nth pixel in x and y (default: 4). '
                            '1 = use all pixels, which needs ~5 GB RAM at degree 5 on a 61 MP '
                            'image. The fitted surface is smooth, so subsampling does not '
                            'measurably change the coefficients.')
    parser.add_argument('--tiff-input-gamma', type=str, choices=['srgb', 'linear'], default='srgb',
                       help='Gamma encoding of 16-bit TIFF inputs (default: srgb). Flatfield '
                            'math requires linear light: "srgb" undoes the standard sRGB '
                            'encoding applied by most raw converters; use "linear" only if '
                            'your TIFFs were exported with linear gamma. Ignored for RAW '
                            'files (raw decoding is always linear).')
    return parser.parse_args()


def srgb_to_linear(srgb):
    """Inverse of the IEC 61966-2-1 sRGB transfer function. Input/output in [0, 1]."""
    return np.where(
        srgb <= 0.04045,
        srgb / 12.92,
        np.power((np.clip(srgb, 0.04045, None) + 0.055) / 1.055, 2.4)
    )


def load_flat_image_linear(path, tiff_input_gamma='srgb'):
    """
    Load a white board reference image as linear-light values.

    RAW files are decoded with rawpy/LibRaw (linear by construction). 16-bit TIFFs
    are read with tifffile and linearized according to tiff_input_gamma,
    because dividing by a gamma-encoded flat would mis-correct the images.
    """
    if path.lower().endswith(TIFF_EXTENSIONS):
        image = tifffile.imread(path)
        if image.ndim == 3 and image.shape[2] == 4:
            image = image[:, :, :3]  # drop alpha
        if image.ndim not in (2, 3):
            raise ValueError(f"Unsupported TIFF shape: {image.shape}")
        if image.dtype == np.uint8:
            image = image.astype(np.float32) * (65535.0 / 255.0)
        elif image.dtype == np.uint16:
            image = image.astype(np.float32)
        else:
            raise ValueError(f"Unsupported TIFF dtype: {image.dtype} (use 8- or 16-bit)")
        if tiff_input_gamma == 'srgb':
            image = srgb_to_linear(image / 65535.0) * 65535.0
        return np.clip(image, 0, 65535).astype(np.uint16)

    with rawpy.imread(path) as raw:
        post_kwargs = dict(
            use_camera_wb=True,
            half_size=False,
            no_auto_bright=True,
            output_bps=16,
            gamma=(1, 1)
        )
        if LINEAR_OUTPUT_COLORSPACE is not None:
            post_kwargs['output_color'] = LINEAR_OUTPUT_COLORSPACE
        return raw.postprocess(**post_kwargs)


def _fit_surface(channel_data, degree, subsample=1):
    """
    Fit a 2D polynomial surface to one image channel.

    Coordinates are normalized to [-1, 1] using the FULL image dimensions,
    so the saved coefficients are independent of the subsampling step and
    can be evaluated on the full-resolution grid at correction time.

    Returns (coef, intercept).
    """
    h, w = channel_data.shape
    step = max(1, int(subsample))

    denom_x = max(w - 1, 1)
    denom_y = max(h - 1, 1)
    yy, xx = np.mgrid[0:h:step, 0:w:step]
    x = (xx.astype(np.float32) / denom_x) * 2 - 1
    y = (yy.astype(np.float32) / denom_y) * 2 - 1
    features = np.stack([x.ravel(), y.ravel()], axis=1)
    targets = channel_data[::step, ::step].astype(np.float32).ravel()

    poly = PolynomialFeatures(degree=degree)
    poly_features = poly.fit_transform(features).astype(np.float32, copy=False)

    model = LinearRegression()
    model.fit(poly_features, targets)
    return model.coef_.astype(np.float32), float(model.intercept_)

def fit_polynomial_to_flat_and_save(flat, flat_file_name, save_dir, degree=5, per_channel=False,
                                    fit_subsample=4):
    """
    Fit a polynomial surface to a white board flatfield image and save coefficients.
    
    The polynomial models the combined optical + illumination pattern as:
    brightness_pattern = c₀ + c₁x + c₂y + c₃x² + c₄xy + c₅y² + ... 
    
    This captures:
    - Lens vignetting (optical artifacts)
    - LED illumination falloff (inverse square law)
    - LED hotspot patterns specific to each position
    - Color-dependent effects (if per_channel=True)
    
    Args:
        flat: Flatfield image (2D grayscale or 3D RGB numpy array)
        flat_file_name: Base filename for saving coefficients
        save_dir: Directory to save coefficient files
        degree: Polynomial degree (default: 5, producing 21 terms)
        per_channel: If True, fit R, G, B separately; if False, use grayscale
    """
    # Capture the polynomial exponent mapping once so evaluation can avoid rebuilding PolynomialFeatures
    dummy_poly = PolynomialFeatures(degree=degree)
    dummy_poly.fit(np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32))
    powers = dummy_poly.powers_.astype(np.int16, copy=False)

    if per_channel and len(flat.shape) == 3:
        # Fit separate polynomials for each RGB channel
        print(f"  Fitting separate polynomials for R, G, B channels (degree {degree})")
        coeffs_list = []
        
        for channel_idx, channel_name in enumerate(['R', 'G', 'B']):
            channel_data = flat[:, :, channel_idx].astype(np.float32)
            coef, intercept = _fit_surface(channel_data, degree, subsample=fit_subsample)

            coeffs_list.append({
                'coef': coef,
                'intercept': intercept,
                'shape': channel_data.shape,
                'channel': channel_name
            })
        
        # Save all channel coefficients
        coeffs_path = os.path.join(save_dir, flat_file_name + '_coeffs_rgb.pkl')
        with open(coeffs_path, 'wb') as f:
            pickle.dump({
                'per_channel': True,
                'degree': degree,
                'channels': coeffs_list,
                'powers': powers,
                'coordinate_normalization': '[-1, 1]',
                'colour_space': COEFFICIENT_COLOUR_SPACE
            }, f)
        
    else:
        # Convert to grayscale if RGB
        if len(flat.shape) == 3:
            flat = cv2.cvtColor(flat, cv2.COLOR_RGB2GRAY)
            print(f"  Fitting grayscale polynomial (degree {degree})")
        
        flat = flat.astype(np.float32)
        coef, intercept = _fit_surface(flat, degree, subsample=fit_subsample)

        # Save the model coefficients
        coeffs_path = os.path.join(save_dir, flat_file_name + '_coeffs.pkl')
        with open(coeffs_path, 'wb') as f:
            pickle.dump({
                'per_channel': False,
                'degree': degree,
                'coef': coef,
                'intercept': intercept,
                'shape': flat.shape,
                'powers': powers,
                'coordinate_normalization': '[-1, 1]',
                'colour_space': COEFFICIENT_COLOUR_SPACE
            }, f)
    
    print(f"  Coefficients saved: {coeffs_path}")

def process_and_save_flat_files(flat_dir, save_dir, degree=5, per_channel=False, fit_subsample=4,
                                tiff_input_gamma='srgb'):
    """
    Process all white board RAW/TIFF files in flat_dir and generate polynomial coefficients.
    
    Each white board image should correspond to one LED position in your RTI setup.
    
    Args:
        flat_dir: Directory containing white board flatfield RAW/TIFF images
        save_dir: Directory to save coefficient files
        degree: Polynomial degree (default: 5)
        per_channel: If True, fit R, G, B separately for color accuracy
    """
    # Find all camera RAW and TIFF files
    flat_files = sorted(f for f in os.listdir(flat_dir)
                        if f.lower().endswith(INPUT_EXTENSIONS))

    if not flat_files:
        print(f"ERROR: No RAW or TIFF files found in '{flat_dir}'")
        print(f"Supported inputs: camera RAW ({len(RAW_EXTENSIONS)} formats via LibRaw) and 8/16-bit TIFFs.")
        return
    
    num_coeffs = int((degree+1)*(degree+2)/2)
    print(f"Found {len(flat_files)} white board images to process")
    print(f"Polynomial degree: {degree} (generates {num_coeffs} coefficients)")
    print(f"Processing mode: {'Per-channel (R, G, B separate)' if per_channel else 'Grayscale (single correction)'}")
    if per_channel:
        print(f"  → Total coefficients per image: {num_coeffs * 3} ({num_coeffs} × 3 channels)")
    print("-" * 60)
    
    for flat_file in flat_files:
        try:
            print(f"Processing: {flat_file}")
            flat = load_flat_image_linear(os.path.join(flat_dir, flat_file),
                                          tiff_input_gamma=tiff_input_gamma)
            # splitext (not [:-4]) so both .tif and .tiff strip correctly
            base_name = os.path.splitext(flat_file)[0]
            fit_polynomial_to_flat_and_save(flat, base_name, save_dir, degree=degree,
                                            per_channel=per_channel, fit_subsample=fit_subsample)
        except Exception as e:
            print(f"  ERROR processing {flat_file}: {e}")
            continue
    
    print("-" * 60)
    print(f"Processing complete. Coefficients saved in: {save_dir}")

# Main execution
if __name__ == "__main__":
    args = parse_arguments()
    
    flat_dir = args.flat_dir
    coeffs_save_dir = args.output_dir
    
    # Check if input directory exists
    if not os.path.exists(flat_dir):
        print(f"ERROR: Flatfield directory '{flat_dir}' does not exist!")
        print(f"Please create it and add your white board RAW or TIFF images.")
        exit(1)
    
    # Create output directory
    os.makedirs(coeffs_save_dir, exist_ok=True)
    
    print("=" * 60)
    print("Polynomial Coefficient Generator for Flatfield Correction")
    print("=" * 60)
    print(f"Input directory:  {flat_dir}")
    print(f"Output directory: {coeffs_save_dir}")
    print("=" * 60)
    
    process_and_save_flat_files(flat_dir, coeffs_save_dir, degree=args.degree,
                                per_channel=args.per_channel, fit_subsample=args.fit_subsample,
                                tiff_input_gamma=args.tiff_input_gamma)
    
    print("\nNOTE: When processing images, use the matching mode:")
    if args.per_channel:
        print("  python flatfield_main.py --per-channel --coeffs-path ./flat_coeffs ...")
    else:
        print("  python flatfield_main.py --coeffs-path ./flat_coeffs ...")
