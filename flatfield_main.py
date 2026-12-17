"""
Flatfield Correction Tool for Camera RAW and TIFF Images
Applies polynomial-based flatfield correction for RTI image sets in cultural heritage documentation

Corrects for combined lens vignetting + LED illumination patterns by applying
position-specific corrections derived from white board reference captures.

Author: Xavier Aure Calvet
Version: 1.2.1
License: GPL-3.0
"""

import os
import numpy as np
import cv2
import rawpy
import tifffile
import pickle
import argparse
import re
from concurrent.futures import ProcessPoolExecutor
import concurrent.futures

__version__ = "1.2.0"

def parse_arguments():
    parser = argparse.ArgumentParser(
    description='Process camera RAW or TIFF images with flatfield correction and generate outputs.',
    epilog='Example: python flatfield_main.py --per-channel --coeffs-path ./flat_coeffs --parent-folder ./RTI_images'
    )
    parser.add_argument('--all', action='store_true', help='Generate all outputs (TIFF, JPG, and median)')
    parser.add_argument('--tiff', action='store_true', help='Generate TIFF outputs')
    parser.add_argument('--jpg', action='store_true', help='Generate JPG outputs')
    parser.add_argument('--median', action='store_true', help='Generate median image')
    parser.add_argument('--median-range', type=str, help='Range of images to use for median (e.g., "01-04" or "01-08")')
    parser.add_argument('--median-format', type=str, choices=['tiff', 'png', 'jpg'], default='tiff',
                        help='File format for median output (default: tiff)')
    parser.add_argument('--median-bit-depth', type=int, choices=[8, 16],
                        help='Override bit depth for median output (default: match --bit-depth)')
    parser.add_argument('--bit-depth', type=int, choices=[8, 16], default=16, help='Bit depth for output images (8 or 16, default: 16)')
    parser.add_argument('--num-cores', type=int, default=10, help='Number of CPU cores for parallel processing (default: 10)')
    parser.add_argument('--per-channel', action='store_true', 
                       help='Use per-channel RGB correction (must match coefficient generation mode)')
    parser.add_argument('--coeffs-path', type=str, required=True, help='Path to the folder containing coefficient files')
    parser.add_argument('--parent-folder', type=str, required=True, help='Path to the parent folder containing all image set folders (RTI_01, RTI_02, etc.)')
    parser.add_argument('--linear-tiff', action='store_true',
                       help='Save TIFFs in linear gamma (for further processing). Default is sRGB-encoded for viewing.')
    parser.add_argument('--tiff-input-gamma', type=str, choices=['srgb', 'linear'], default='srgb',
                       help='Gamma encoding of 16-bit TIFF INPUT images (default: srgb). '
                            'Flatfield correction is a division and is only valid in linear '
                            'light: "srgb" undoes the standard sRGB encoding applied by most '
                            'raw converters before correcting; use "linear" only if your '
                            'TIFFs were exported with linear gamma. Ignored for RAW files. '
                            'Must match the setting used when generating coefficients from '
                            'TIFF white boards.')
    args = parser.parse_args()
    
    # If no specific output is selected, default to all
    if not (args.all or args.tiff or args.jpg or args.median):
        args.all = True

    if args.median_bit_depth is None:
        args.median_bit_depth = args.bit_depth
        
    return args

def setup_directories(args, folder_name):
    """Setup input and output directories based on folder structure"""
    parent_folder = args.parent_folder
    
    # Setup paths
    img_dir = os.path.join(parent_folder, folder_name)
    coeffs_dir = args.coeffs_path
    
    # Determine bit depth suffix
    bit_suffix = f"_{args.bit_depth}bit"
    
    # Set up output directories
    output_dir_tiff = os.path.join(parent_folder, f"{folder_name}_flatfield_tiffs{bit_suffix}")
    # JPG output is always 8-bit
    output_dir_jpg = os.path.join(parent_folder, f"{folder_name}_flatfield_jpgs_8bit")
    
    median_bit_suffix = f"_{args.median_bit_depth}bit"
    median_dir_label = {
        'tiff': 'tiffs',
        'png': 'pngs',
        'jpg': 'jpgs'
    }[args.median_format]
    median_extension = {
        'tiff': '.tif',
        'png': '.png',
        'jpg': '.jpg'
    }[args.median_format]

    # Median directory is shared across all folders
    median_output_dir = os.path.join(parent_folder, f"median_images_{median_dir_label}{median_bit_suffix}")
    
    # Extract and zero-pad folder number for consistent median naming
    folder_num = extract_image_number(folder_name)
    if folder_num:
        # Zero-pad to 2 digits (e.g., RTI_1 → RTI_01)
        # count=1: only replace the first number group, so a folder like
        # "RTI_2024_scan_1" doesn't get every number rewritten
        median_base = re.sub(r'\d+', folder_num.zfill(2), folder_name, count=1)
    else:
        median_base = folder_name
    output_median_file = f"{median_base}{median_extension}"
    
    # Create dictionary of paths
    paths = {
        'img_dir': img_dir,
        'coeffs_dir': coeffs_dir,
        'output_dir_tiff': output_dir_tiff,
        'output_dir_jpg': output_dir_jpg,
        'median_output_dir': median_output_dir,
        'output_median_file': output_median_file,
        'num_cores': args.num_cores,
        'tiff_input_gamma': args.tiff_input_gamma
    }
    
    # Only create directories for the outputs that will be generated
    if args.all or args.tiff:
        os.makedirs(paths['output_dir_tiff'], exist_ok=True)
    if args.all or args.jpg:
        os.makedirs(paths['output_dir_jpg'], exist_ok=True)
    if args.all or args.median:
        os.makedirs(paths['median_output_dir'], exist_ok=True)
    
    return paths

# ---------------------------
# Fixed Parameters
# ---------------------------
# Optional cropping to match other processing workflows (e.g., RawTherapee exports)
# Set to your camera's native resolution (e.g., 9504×6336 for a Sony A7RV) to disable cropping
target_width = 7956
target_height = 5312
shift_x = 0
shift_y = 0
center_crop = True

# Supported input extensions: camera RAW (any format LibRaw/rawpy decodes)
# plus 8/16-bit TIFF. The flatfield correction itself is a per-pixel division,
# so nothing here is brand-specific; use_camera_wb reads the white balance
# from whichever file is supplied.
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

# Output primaries for RAW decoding. Linearity comes from gamma=(1, 1); the
# colour space is a separate choice. Up to v1.2.0 this was ColorSpace.raw
# (the camera's native RGB, no colour matrix), so "sRGB" TIFF/JPEG outputs
# were really camera RGB with an sRGB curve, visibly desaturated, and
# per-channel flats were fitted in camera space. Use linear sRGB, the same
# space normal_and_albedo_generation.py decodes to.
COLORSPACE_ENUM = getattr(rawpy, "ColorSpace", None)
LINEAR_OUTPUT_COLORSPACE = getattr(COLORSPACE_ENUM, "sRGB", None) if COLORSPACE_ENUM is not None else None
COEFFICIENT_COLOUR_SPACE = 'linear sRGB'
COORDINATE_NORMALIZATION_DEFAULT = '[-1, 1]'
COORDINATE_NORMALIZATION_PIXEL = 'pixel'


# ---------------------------
# Gamma / Color Space Functions
# ---------------------------
def linear_to_srgb(linear):
    """
    Convert linear RGB values to sRGB using the official IEC 61966-2-1 transfer function.
    
    Args:
        linear: numpy array with values in [0, 1] range (linear light)
    
    Returns:
        sRGB-encoded array in [0, 1] range
    """
    # Official sRGB transfer function (IEC 61966-2-1)
    return np.where(
        linear <= 0.0031308,
        12.92 * linear,
        1.055 * np.power(np.clip(linear, 0.0031308, None), 1.0/2.4) - 0.055
    )


def srgb_to_linear(srgb):
    """
    Inverse of the IEC 61966-2-1 sRGB transfer function.

    Args:
        srgb: numpy array with values in [0, 1] range (sRGB-encoded)

    Returns:
        Linear-light array in [0, 1] range
    """
    return np.where(
        srgb <= 0.04045,
        srgb / 12.92,
        np.power((np.clip(srgb, 0.04045, None) + 0.055) / 1.055, 2.4)
    )


def load_input_image_linear(path, tiff_input_gamma='srgb'):
    """
    Load an input image (camera RAW or TIFF) as linear-light uint16 RGB.

    RAW files are decoded with rawpy/LibRaw, which outputs linear light directly.
    TIFFs are read with tifffile and linearized according to tiff_input_gamma,
    because the flatfield division is only mathematically valid in linear light.
    """
    if path.lower().endswith(TIFF_EXTENSIONS):
        image = tifffile.imread(path)
        if image.ndim == 3 and image.shape[2] == 4:
            image = image[:, :, :3]  # drop alpha
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"TIFF input must be RGB, got shape {image.shape}")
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
        # NOTE: gamma=(1, 1) outputs LINEAR light values - this is correct for
        # flatfield correction math. Gamma encoding is applied at save time.
        post_kwargs = dict(
            use_camera_wb=True,
            half_size=False,
            no_auto_bright=True,
            output_bps=16,
            gamma=(1, 1)  # Linear output for correct flatfield math
        )
        if LINEAR_OUTPUT_COLORSPACE is not None:
            post_kwargs['output_color'] = LINEAR_OUTPUT_COLORSPACE
        return raw.postprocess(**post_kwargs)


def apply_srgb_gamma_16bit(image_16bit):
    """
    Apply sRGB gamma encoding to a 16-bit linear image.
    
    Args:
        image_16bit: uint16 numpy array (0-65535, linear)
    
    Returns:
        uint16 numpy array (0-65535, sRGB-encoded)
    """
    # Normalize to [0, 1]
    linear = image_16bit.astype(np.float32) / 65535.0
    
    # Apply sRGB transfer function
    srgb = linear_to_srgb(linear)
    
    # Scale back to 16-bit
    return np.clip(srgb * 65535.0, 0, 65535).astype(np.uint16)


def apply_srgb_gamma_8bit(image_16bit):
    """
    Apply sRGB gamma encoding and convert 16-bit linear to 8-bit sRGB.
    
    Args:
        image_16bit: uint16 numpy array (0-65535, linear)
    
    Returns:
        uint8 numpy array (0-255, sRGB-encoded)
    """
    # Normalize to [0, 1]
    linear = image_16bit.astype(np.float32) / 65535.0
    
    # Apply sRGB transfer function
    srgb = linear_to_srgb(linear)
    
    # Scale to 8-bit
    return np.clip(srgb * 255.0, 0, 255).astype(np.uint8)


def _generate_2d_powers(degree: int) -> np.ndarray:
    """Replicate scikit-learn's PolynomialFeatures power ordering for 2D inputs."""
    powers = []
    for total_degree in range(degree + 1):
        for i in range(total_degree, -1, -1):
            powers.append((i, total_degree - i))
    return np.asarray(powers, dtype=np.int16)


def _infer_degree_from_terms(num_terms: int) -> int:
    """Infer polynomial degree from number of 2D terms."""
    for degree in range(0, 16):
        if (degree + 1) * (degree + 2) // 2 == num_terms:
            return degree
    raise ValueError(f"Unable to infer polynomial degree for {num_terms} terms")


def _prepare_coordinate_grids(shape, normalization):
    """Return coordinate grids matching the normalization used during fitting."""
    h, w = shape
    yy, xx = np.indices((h, w), dtype=np.float32)
    if normalization == COORDINATE_NORMALIZATION_DEFAULT:
        denom_x = max(w - 1, 1)
        denom_y = max(h - 1, 1)
        xx = (xx / denom_x) * 2 - 1
        yy = (yy / denom_y) * 2 - 1
    return xx, yy


def _evaluate_poly_2d(coef, intercept, powers, coord_grids):
    """Evaluate a fitted polynomial surface without materialising a design matrix."""
    x, y = coord_grids
    coef = np.asarray(coef, dtype=np.float32).ravel()
    powers = np.asarray(powers, dtype=np.int16)

    max_i = int(powers[:, 0].max()) if powers.size else 0
    max_j = int(powers[:, 1].max()) if powers.size else 0

    x_pows = [np.ones_like(x, dtype=np.float32)]
    for _ in range(1, max_i + 1):
        x_pows.append(x_pows[-1] * x)

    y_pows = [np.ones_like(y, dtype=np.float32)]
    for _ in range(1, max_j + 1):
        y_pows.append(y_pows[-1] * y)

    surface = np.full_like(x, fill_value=float(intercept), dtype=np.float32)
    for c, (i, j) in zip(coef, powers):
        surface += c * x_pows[int(i)] * y_pows[int(j)]
    return surface

def flat_field_correction(image, fitted_flat):
    """
    Apply flatfield correction by dividing image by normalized flatfield pattern.
    
    Corrects for combined lens vignetting + LED illumination falloff captured
    in white board reference images.
    
    Args:
        image: Input image to correct
        fitted_flat: Fitted polynomial surface (brightness pattern from white board)
    
    Returns:
        Corrected image with uniform illumination
    """
    flat_mean = np.mean(fitted_flat)
    if not np.isfinite(flat_mean) or flat_mean <= 0:
        raise ValueError("Fitted flatfield surface has a non-positive mean; check coefficient files")
    normalized_flat = fitted_flat / flat_mean

    # High-degree polynomials can undershoot to zero or negative values near
    # the image corners. Clamp to a small positive floor so division never
    # flips sign or explodes (a plain epsilon does not guard against
    # negative flat values).
    FLAT_FLOOR = 0.01  # 1% of mean brightness
    low_pixels = np.sum(normalized_flat < FLAT_FLOOR)
    if low_pixels > 0:
        print(f"  WARNING: {low_pixels} flatfield pixels below {FLAT_FLOOR:.2f}x mean brightness; "
              f"clamped to avoid sign flips / extreme boosting")
    normalized_flat = np.maximum(normalized_flat, FLAT_FLOOR)

    image_float = image.astype(np.float32)
    if image_float.ndim == 3 and normalized_flat.ndim == 2:
        # Grayscale flat applied to an RGB image: broadcast across channels
        # (cv2.divide would raise a shape error here)
        normalized_flat = normalized_flat[:, :, None]
    corr_image = image_float / normalized_flat
    
    # Check for clipping and warn if significant
    max_val = np.max(corr_image)
    if max_val > 65535:
        clipped_pixels = np.sum(corr_image > 65535)
        total_pixels = corr_image.size
        clip_pct = (clipped_pixels / total_pixels) * 100
        # Only warn if more than 0.01% of pixels clip (avoids noise from isolated hot pixels)
        if clip_pct > 0.01:
            print(f"  WARNING: {clip_pct:.2f}% of pixels exceed 16-bit range (max={max_val:.0f}), clipping to 65535")
    
    corr_image = np.clip(corr_image, 0, 65535).astype(image.dtype)
    return corr_image

def save_jpeg_image(image, output_path):
    """
    Save image as standard 8-bit sRGB JPEG.
    
    Applies proper sRGB gamma encoding to convert from linear light values
    to the sRGB color space expected by JPEG viewers.
    
    Args:
        image: uint16 numpy array (0-65535, linear light)
        output_path: Output file path
    
    Returns:
        Final output path used
    """
    # Apply sRGB gamma encoding and convert to 8-bit
    srgb_8bit = apply_srgb_gamma_8bit(image)
    
    if not output_path.lower().endswith('.jpg'):
        output_path = os.path.splitext(output_path)[0] + '.jpg'
    
    cv2.imwrite(output_path, cv2.cvtColor(srgb_8bit, cv2.COLOR_RGB2BGR), 
                [cv2.IMWRITE_JPEG_QUALITY, 100])
    return output_path


def save_png_image(image, output_path, bit_depth=16, linear=False):
    """
    Save image as PNG at the requested bit depth (8 or 16).
    
    Args:
        image: uint16 numpy array (0-65535, linear light)
        output_path: Output file path
        bit_depth: 8 or 16
        linear: If True, save linear values; if False, apply sRGB gamma
    
    Returns:
        Final output path used
    """
    if not output_path.lower().endswith('.png'):
        output_path = os.path.splitext(output_path)[0] + '.png'

    if bit_depth == 8:
        if linear:
            # Linear 8-bit (unusual, but supported)
            scaled_image = cv2.convertScaleAbs(image, alpha=(255.0 / 65535.0))
        else:
            # sRGB-encoded 8-bit (standard)
            scaled_image = apply_srgb_gamma_8bit(image)
        png_ready = cv2.cvtColor(scaled_image, cv2.COLOR_RGB2BGR)
    else:
        if linear:
            # Linear 16-bit
            png_ready = cv2.cvtColor(image.astype(np.uint16), cv2.COLOR_RGB2BGR)
        else:
            # sRGB-encoded 16-bit
            srgb_16bit = apply_srgb_gamma_16bit(image)
            png_ready = cv2.cvtColor(srgb_16bit, cv2.COLOR_RGB2BGR)

    cv2.imwrite(output_path, png_ready, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    return output_path

def save_tiff_image(image, output_path, bit_depth=16, linear=False):
    """
    Save image as TIFF with specified bit depth.
    
    Args:
        image: uint16 numpy array (0-65535, linear light)
        output_path: Output file path
        bit_depth: 8 or 16
        linear: If True, save linear values (for processing pipelines);
                if False, apply sRGB gamma (for viewing)
    """
    if bit_depth == 8:
        if linear:
            # Linear 8-bit (unusual, but supported)
            scaled_image = cv2.convertScaleAbs(image, alpha=(255.0/65535.0))
        else:
            # sRGB-encoded 8-bit
            scaled_image = apply_srgb_gamma_8bit(image)
        tifffile.imwrite(output_path, scaled_image)
    else:
        if linear:
            # Linear 16-bit (for further processing)
            tifffile.imwrite(output_path, image)
        else:
            # sRGB-encoded 16-bit (for viewing)
            srgb_16bit = apply_srgb_gamma_16bit(image)
            tifffile.imwrite(output_path, srgb_16bit)

_LEGACY_FLAT_WARNED = False
_CAMERA_SPACE_FLAT_WARNED = False

# rawpy/LibRaw's DEFAULT output curve, gamma=(2.222, 4.5): BT.709 with LibRaw's
# continuity constants. Legacy coefficient files were fitted on images encoded
# with it. Checked against a gamma=(1, 1) decode of the same RAW: ratio 0.9998.
_RAWPY_DEFAULT_GAMMA_POWER = 1.0 / 2.222
_RAWPY_DEFAULT_GAMMA_SLOPE = 4.5
_RAWPY_DEFAULT_GAMMA_BREAK = 0.018053968510
_RAWPY_DEFAULT_GAMMA_OFFSET = 0.099296826809


def _decode_rawpy_default_gamma(encoded):
    """Invert rawpy's default output curve; input/output scaled to [0, 1]."""
    encoded = np.asarray(encoded, dtype=np.float32)
    threshold = _RAWPY_DEFAULT_GAMMA_BREAK * _RAWPY_DEFAULT_GAMMA_SLOPE
    upper = np.maximum(encoded, threshold)
    power_part = ((upper + _RAWPY_DEFAULT_GAMMA_OFFSET)
                  / (1.0 + _RAWPY_DEFAULT_GAMMA_OFFSET)) ** (1.0 / _RAWPY_DEFAULT_GAMMA_POWER)
    return np.where(encoded < threshold, encoded / _RAWPY_DEFAULT_GAMMA_SLOPE,
                    power_part).astype(np.float32)


def load_polynomial_and_apply(image, coeffs_path, per_channel=False):
    """Load polynomial coefficients and apply flatfield correction without huge matrices."""

    def _warn_shape_mismatch(expected_shape, actual_shape, label):
        if expected_shape and tuple(expected_shape) != tuple(actual_shape):
            print(f"  WARNING: {label} shape mismatch. Fitted on {expected_shape}, applying to {actual_shape}.")

    with open(coeffs_path, 'rb') as f:
        coeffs_data = pickle.load(f)

    if isinstance(coeffs_data, dict) and 'per_channel' in coeffs_data:
        stored_per_channel = coeffs_data['per_channel']
        degree = coeffs_data.get('degree')
        stored_powers = coeffs_data.get('powers')
        if stored_powers is None:
            if degree is None:
                example = coeffs_data['channels'][0] if stored_per_channel else coeffs_data
                degree = _infer_degree_from_terms(len(example['coef']))
            stored_powers = _generate_2d_powers(degree)

        powers = np.asarray(stored_powers, dtype=np.int16)
        coord_norm = coeffs_data.get('coordinate_normalization', COORDINATE_NORMALIZATION_DEFAULT)

        if stored_per_channel != per_channel:
            print("WARNING: Coefficient mode mismatch!")
            print(f"  Coefficients are: {'per-channel' if stored_per_channel else 'grayscale'}")
            print(f"  Script expects: {'per-channel' if per_channel else 'grayscale'}")
            print("  Using coefficient mode from file to ensure compatibility.")
            per_channel = stored_per_channel

        if per_channel and 'colour_space' not in coeffs_data:
            global _CAMERA_SPACE_FLAT_WARNED
            if not _CAMERA_SPACE_FLAT_WARNED:
                print("  WARNING: these per-channel coefficients were fitted in the camera's raw "
                      "colour space (calculate_polynomial_coefficients.py up to v1.2.0), but images "
                      "are now decoded to linear sRGB. Colours will be slightly mis-corrected; "
                      "refit them with the current version (grayscale fits are unaffected).")
                _CAMERA_SPACE_FLAT_WARNED = True

        if per_channel:
            if image.ndim == 3:
                coords = _prepare_coordinate_grids(image.shape[:2], coord_norm)
                corrected = np.zeros_like(image, dtype=np.float32)
                for channel_idx, channel_info in enumerate(coeffs_data['channels']):
                    channel_image = image[:, :, channel_idx]
                    _warn_shape_mismatch(channel_info.get('shape'), channel_image.shape, f"Channel {channel_info.get('channel', channel_idx)}")
                    fitted_flat = _evaluate_poly_2d(channel_info['coef'], channel_info['intercept'], powers, coords)
                    corrected[:, :, channel_idx] = flat_field_correction(channel_image, fitted_flat)
                return corrected

            # Single channel fallback with per-channel coefficients
            channel_info = coeffs_data['channels'][0]
            coords = _prepare_coordinate_grids(image.shape[:2], coord_norm)
            _warn_shape_mismatch(channel_info.get('shape'), image.shape[:2], "Channel 0")
            fitted_flat = _evaluate_poly_2d(channel_info['coef'], channel_info['intercept'], powers, coords)
            return flat_field_correction(image, fitted_flat)

        # Grayscale coefficients
        coef = coeffs_data['coef']
        intercept = coeffs_data['intercept']
        coords = _prepare_coordinate_grids(image.shape[:2], coord_norm)
        _warn_shape_mismatch(coeffs_data.get('shape'), image.shape[:2], "Grayscale")
        fitted_flat = _evaluate_poly_2d(coef, intercept, powers, coords)
        return flat_field_correction(image, fitted_flat)

    # Old tuple format fallback: (coef, intercept, shape). Only the pre-release
    # (2023-24) coefficient script wrote it, and it fitted
    #   - with ``x, y = np.indices(shape)``, i.e. x = ROW and y = COLUMN, in
    #     pixel units; and
    #   - on rawpy's default gamma-ENCODED output (no gamma=(1, 1)), 16-bit.
    # Until v1.2.1 these files were evaluated with x = column on linear images:
    # transposed and far too gentle (on a white board they left 7-24 %
    # unevenness where no correction left 10-18 %). Evaluate them as they were
    # fitted and decode back to linear light.
    global _LEGACY_FLAT_WARNED
    if not _LEGACY_FLAT_WARNED:
        print("  NOTE: legacy (tuple) coefficient files: evaluated with x = row and decoded "
              "from rawpy's default gamma, as they were fitted. Refitting with the current "
              "calculate_polynomial_coefficients.py is better.")
        _LEGACY_FLAT_WARNED = True
    coef, intercept, shape = coeffs_data
    coef = np.asarray(coef, dtype=np.float32)
    degree = _infer_degree_from_terms(len(coef))
    powers = _generate_2d_powers(degree)
    column_grid, row_grid = _prepare_coordinate_grids(image.shape[:2], COORDINATE_NORMALIZATION_PIXEL)
    _warn_shape_mismatch(shape, image.shape[:2], "Legacy grayscale")
    fitted_flat_encoded = _evaluate_poly_2d(coef, intercept, powers, (row_grid, column_grid))
    fitted_flat = _decode_rawpy_default_gamma(fitted_flat_encoded / 65535.0)
    return flat_field_correction(image, fitted_flat)

def crop_image(image, target_width, target_height, start_x=0, start_y=0, center_crop=False, shift_x=0, shift_y=0):
    """Crop image to specified dimensions with optional center cropping and shift"""
    if center_crop:
        center_x = image.shape[1] // 2
        center_y = image.shape[0] // 2
        start_x = max(center_x - target_width // 2 + shift_x, 0)
        start_y = max(center_y - target_height // 2 + shift_y, 0)
    else:
        start_x = max(start_x + shift_x, 0)
        start_y = max(start_y + shift_y, 0)
    end_x = start_x + target_width
    end_y = start_y + target_height
    
    # Make sure we don't go out of bounds
    if end_x > image.shape[1]:
        end_x = image.shape[1]
        start_x = max(0, end_x - target_width)
    if end_y > image.shape[0]:
        end_y = image.shape[0]
        start_y = max(0, end_y - target_height)
        
    return image[start_y:end_y, start_x:end_x]

def extract_image_number(filename):
    """Extract the numerical part from a filename."""
    match = re.search(r'(\d+)', filename)
    if match:
        return match.group(1)
    return None

def process_all_images(img_files, paths, median_range=None, per_channel=False):
    """
    Process all necessary raw images with flatfield correction
    Returns a dictionary mapping image filenames to corrected images
    """
    processed_images = {}
    
    # Keep original files for processing
    files_to_process = sorted(img_files)

    # Filter files by range if specified for median only
    median_files = files_to_process
    if median_range:
        try:
            # Parse the range (e.g., "01-04")
            start_num, end_num = median_range.split('-')
            # Compare numerically, not as strings: string comparison wrongly
            # excludes "004" from "01-04" and includes "01234" in it.
            start_int = int(start_num)
            end_int = int(end_num)

            # Filter files based on their numerical part
            filtered_files = []
            for file in img_files:
                num = extract_image_number(file)
                if num and start_int <= int(num) <= end_int:
                    filtered_files.append(file)
            
            if not filtered_files:
                print(f"No files found in range {median_range} for median. Using all files.")
            else:
                print(f"Using {len(filtered_files)} files in range {median_range} for median")
                median_files = filtered_files  # Only update median_files, not all files
        except ValueError:
            print(f"Invalid range format: {median_range}. Using all files for median.")
    
    # Save both full and filtered lists in the returned dictionary
    print(f"Processing {len(files_to_process)} images with flatfield correction...")
    print(f"Correction mode: {'Per-channel (R, G, B separate)' if per_channel else 'Grayscale (single correction)'}")
    
    # Get num_cores from paths
    num_cores = paths.get('num_cores', 10)
    
    # Process each raw file with flatfield correction
    with ProcessPoolExecutor(max_workers=num_cores) as executor:
        future_to_file = {executor.submit(process_single_raw_image, img_file, paths, per_channel): img_file for img_file in files_to_process}
        
        for future in concurrent.futures.as_completed(future_to_file):
            img_file = future_to_file[future]
            try:
                result = future.result()
                if result is not None:
                    processed_images[img_file] = result
            except Exception as e:
                print(f"Error processing image {img_file}: {e}")
    
    print(f"Successfully processed {len(processed_images)} images")
    return processed_images, median_files

def save_processed_images(processed_images, paths, generate_tiff=True, generate_jpg=True, bit_depth=16, linear_tiff=False):
    """Save processed images as TIFF and/or JPG based on options"""
    if not (generate_tiff or generate_jpg):
        return
        
    for img_file, image in processed_images.items():
        # Save as TIFF if requested
        if generate_tiff:
            tiff_output_path = os.path.join(paths['output_dir_tiff'],
                                            os.path.splitext(os.path.basename(img_file))[0] + '.tif')
            save_tiff_image(image, tiff_output_path, bit_depth, linear=linear_tiff)
            print(f"TIFF file saved: {tiff_output_path}")
            
        # Save as JPG if requested (always 8-bit sRGB)
        if generate_jpg:
            base_output_path = os.path.join(paths['output_dir_jpg'],
                                            os.path.splitext(os.path.basename(img_file))[0] + '.jpg')
            saved_path = save_jpeg_image(image, base_output_path)
            print(f"JPG file saved: {saved_path}")

def compute_and_save_median(filtered_processed_images, paths, median_format='tiff', bit_depth=16, linear=False):
    """
    Compute and save median image from the filtered subset of processed images
    """
    if not filtered_processed_images:
        print("No images to process for median calculation.")
        return
        
    print(f"Computing median from {len(filtered_processed_images)} processed images...")
    images_list = list(filtered_processed_images.values())
    img_stack = np.stack(images_list, axis=0)
    median_image = np.median(img_stack, axis=0).astype(np.uint16)

    if median_format == 'jpg' and bit_depth != 8:
        print("WARNING: JPEG median output supports only 8-bit. Overriding requested bit depth to 8.")
        bit_depth = 8
    
    median_output_path = os.path.join(paths['median_output_dir'], paths['output_median_file'])

    if median_format == 'tiff':
        save_tiff_image(median_image, median_output_path, bit_depth, linear=linear)
        saved_path = median_output_path
    elif median_format == 'png':
        saved_path = save_png_image(median_image, median_output_path, bit_depth=bit_depth, linear=linear)
    else:
        saved_path = save_jpeg_image(median_image, median_output_path)

    print(f"Median image saved: {saved_path}")
    return median_image

def process_single_raw_image(img_file, paths, per_channel=False):
    """Process a single raw image and return the corrected image"""
    # Determine coefficient filename based on numeric token match
    base_name = os.path.splitext(os.path.basename(img_file))[0]
    image_num = extract_image_number(base_name)

    coeffs_path = None
    if image_num:
        # Match by numeric VALUE, not substring: a loose ".*1.*" pattern would
        # also match coefficient files numbered 10, 11, 21, 100, ... and
        # silently apply the wrong LED's correction.
        target_num = int(image_num)

        for entry in sorted(os.listdir(paths['coeffs_dir'])):
            entry_lower = entry.lower()
            if not entry_lower.endswith('.pkl'):
                continue
            entry_num = extract_image_number(entry)
            if entry_num is None or int(entry_num) != target_num:
                continue
            candidate_path = os.path.join(paths['coeffs_dir'], entry)
            if entry_lower.endswith('_coeffs_rgb.pkl'):
                coeffs_path = candidate_path
                per_channel = True
                break
            if coeffs_path is None and entry_lower.endswith('_coeffs.pkl'):
                coeffs_path = candidate_path

    if coeffs_path and os.path.exists(coeffs_path):
        print(f"Processing {img_file} with {coeffs_path}")

        # Load the image as linear light (rawpy for RAW, tifffile for TIFF)
        image = load_input_image_linear(
            os.path.join(paths['img_dir'], img_file),
            tiff_input_gamma=paths.get('tiff_input_gamma', 'srgb')
        )
        image_float = image.astype(np.float32)

        if per_channel:
            # Apply per-channel correction (R, G, B separately)
            corrected_image = load_polynomial_and_apply(image_float, coeffs_path, per_channel=True)
        else:
            # Apply grayscale correction to each channel
            for i in range(3):  # Assuming image is RGB
                image_float[:, :, i] = load_polynomial_and_apply(image_float[:, :, i], coeffs_path, per_channel=False)
            corrected_image = image_float

        # After correction, clip the image values to ensure they are within valid range
        # Image remains in LINEAR space - gamma encoding happens at save time
        corrected_image = np.clip(corrected_image, 0, 65535).astype(np.uint16)

        # Crop the corrected image based on the specified parameters
        cropped_image = crop_image(corrected_image, target_width, target_height, center_crop=center_crop, shift_x=shift_x, shift_y=shift_y)

        return cropped_image
    else:
        print(f"No coefficients found for {img_file}, skipping.")
        return None

def print_config(args, paths):
    """Print configuration summary"""
    print(f"Configuration:")
    print(f"Input directory: {paths['img_dir']}")
    print(f"Coefficients directory: {paths['coeffs_dir']}")
    print(f"Correction mode: {'Per-channel (R, G, B)' if args.per_channel else 'Grayscale'}")
    print(f"TIFF input gamma: {args.tiff_input_gamma} (RAW inputs are always linear)")
    
    if args.all or args.tiff:
        print(f"Output TIFF directory: {paths['output_dir_tiff']}")
        print(f"TIFF gamma: {'Linear (for processing)' if args.linear_tiff else 'sRGB (for viewing)'}")
    if args.all or args.jpg:
        print(f"Output JPG directory: {paths['output_dir_jpg']}")
    
    print(f"Target width x height: {target_width} x {target_height}")
    print(f"Shift (X, Y): ({shift_x}, {shift_y})")
    print(f"Center crop: {center_crop}")
    
    if args.all or args.median:
        print(f"Median output directory: {paths['median_output_dir']}")
        print(f"Median output file: {paths['output_median_file']}")
        print(f"Median output format: {args.median_format.upper()} ({args.median_bit_depth}-bit)")
        if args.median_range:
            print(f"Median image range: {args.median_range}")
    
    print(f"Bit depth: {args.bit_depth}-bit")
    print(f"Number of cores: {args.num_cores}")
    print(f"Selected outputs: " + 
          ("All" if args.all else ", ".join(
              filter(None, [
                  "TIFF" if args.tiff else None,
                  "JPG" if args.jpg else None,
                  "Median" if args.median else None
              ])
          )))

# Main execution
if __name__ == "__main__":
    args = parse_arguments()
    
    # Determine what to generate
    generate_tiff = args.all or args.tiff
    generate_jpg = args.all or args.jpg
    generate_median = args.all or args.median
    
    if args.median_format == 'jpg' and args.median_bit_depth != 8:
        print("WARNING: Median JPEG output supports only 8-bit. Overriding median bit depth to 8.")
        args.median_bit_depth = 8

    # Get all folders from the parent directory
    parent_folder = args.parent_folder
    if not os.path.isdir(parent_folder):
        print(f"ERROR: Parent folder '{parent_folder}' does not exist or is not a directory.")
        exit(1)
    
    # Find all subfolders with input images (camera RAW or TIFF)
    image_folders = []
    for folder_name in sorted(os.listdir(parent_folder)):
        # Skip output folders generated by this tool - important now that
        # TIFFs are accepted as input, otherwise re-runs would pick up the
        # previously corrected TIFF outputs as new inputs
        if '_flatfield_' in folder_name or folder_name.startswith('median_images'):
            continue
        folder_path = os.path.join(parent_folder, folder_name)
        if os.path.isdir(folder_path):
            input_files = sorted(f for f in os.listdir(folder_path)
                                 if f.lower().endswith(INPUT_EXTENSIONS))
            if input_files:
                image_folders.append(folder_name)

    if not image_folders:
        print(f"ERROR: No folders with RAW or TIFF images found in '{parent_folder}'.")
        print(f"Supported inputs: camera RAW ({len(RAW_EXTENSIONS)} formats via LibRaw) and 8/16-bit TIFFs.")
        exit(1)
    
    print("=" * 80)
    print(f"Flatfield Correction Tool v{__version__}")
    print("=" * 80)
    print(f"Found {len(image_folders)} image set folders: {', '.join(image_folders)}")
    print("=" * 80)
    
    # Process each folder
    for folder_index, folder_name in enumerate(image_folders):
        print(f"\nProcessing folder {folder_index+1}/{len(image_folders)}: {folder_name}")
        
        # Setup directories for this folder
        paths = setup_directories(args, folder_name)
        
        # Print configuration for this folder
        print_config(args, paths)
        
        # Get all input files (camera RAW or TIFF) in this folder
        raw_files = sorted(f for f in os.listdir(paths['img_dir'])
                           if f.lower().endswith(INPUT_EXTENSIONS))
        if not raw_files:
            print(f"Warning: No RAW or TIFF files found in {folder_name}, skipping.")
            continue

        print(f"Found {len(raw_files)} input images to process.")
        
        # Process all necessary images first
        processed_images, median_files = process_all_images(raw_files, paths, args.median_range, args.per_channel)
        
        # Generate requested outputs from processed images
        if generate_tiff or generate_jpg:
            save_processed_images(processed_images, paths, generate_tiff, generate_jpg, args.bit_depth, args.linear_tiff)
        
        if generate_median:
            compute_and_save_median(
                {file: processed_images[file] for file in median_files if file in processed_images},
                paths,
                args.median_format,
                args.median_bit_depth,
                linear=args.linear_tiff
            )
            
    print("\n" + "=" * 80)
    print("All folders processed successfully.")
    print("=" * 80)
