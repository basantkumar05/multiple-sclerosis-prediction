import cv2
import numpy as np
import os
from scipy import ndimage
from skimage import filters, morphology, measure, segmentation
from skimage.morphology import disk, convex_hull_image

# ─────────────────────────────────────────────────────────────
# INPUT / OUTPUT PATHS
# ─────────────────────────────────────────────────────────────

BASE_INPUT = r"C:\Users\basan\Desktop\project_ms\slice\BMRI_Axial_Slices"

BASE_OUTPUT = r"C:\Users\basan\Desktop\project_ms\BMRI_Skull_Stripped"

os.makedirs(BASE_OUTPUT, exist_ok=True)

# ─────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────

def normalise(img):

    img = img.astype(np.float32)

    lo, hi = img.min(), img.max()

    return (img - lo) / (hi - lo + 1e-8)


def largest_connected_component(binary):

    labeled = measure.label(binary, connectivity=2)

    if labeled.max() == 0:
        return binary

    counts = np.bincount(labeled.ravel())

    counts[0] = 0

    return (labeled == counts.argmax()).astype(bool)


def remove_background(binary):

    h, w = binary.shape

    padded = np.pad(binary, 1, constant_values=0).astype(np.uint8)

    flood_mask = np.zeros((h + 4, w + 4), dtype=np.uint8)

    cv2.floodFill(padded, flood_mask, (0, 0), 1)

    background = flood_mask[2:-2, 2:-2] > 0

    return ~background & binary

# ─────────────────────────────────────────────────────────────
# SKULL STRIPPING FUNCTION
# ─────────────────────────────────────────────────────────────

def skull_strip(image_u8):

    gray_norm = normalise(image_u8)

    # --------------------------------------------------------
    # DENOISING
    # --------------------------------------------------------

    denoised = cv2.bilateralFilter(
        image_u8,
        d=9,
        sigmaColor=40,
        sigmaSpace=40
    )

    # --------------------------------------------------------
    # CLAHE
    # --------------------------------------------------------

    clahe = cv2.createCLAHE(
        clipLimit=2.8,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(denoised)

    # --------------------------------------------------------
    # THRESHOLDING
    # --------------------------------------------------------

    tri_val = filters.threshold_triangle(
        enhanced.astype(np.float32)
    )

    tri_bin = (enhanced > tri_val).astype(np.uint8) * 255

    _, otsu_bin = cv2.threshold(
        enhanced,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    binary = cv2.bitwise_or(tri_bin, otsu_bin)

    # --------------------------------------------------------
    # MORPHOLOGY
    # --------------------------------------------------------

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (9, 9)
    )

    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=3
    )

    binary = ndimage.binary_fill_holes(
        binary.astype(bool)
    )

    binary = morphology.opening(binary, disk(3))

    binary = remove_background(binary)

    binary = ndimage.binary_fill_holes(binary)

    binary = largest_connected_component(binary)

    # --------------------------------------------------------
    # SKULL PEELING
    # --------------------------------------------------------

    peeled = binary.copy()

    for _ in range(4):

        eroded = morphology.erosion(
            peeled,
            disk(4)
        )

        if eroded.sum() < 1000:
            break

        pixels = gray_norm[eroded]

        lo_cut = np.percentile(pixels, 25)

        hi_cut = np.percentile(pixels, 99.5)

        region = (
            eroded &
            (gray_norm > lo_cut) &
            (gray_norm < hi_cut)
        )

        region = ndimage.binary_fill_holes(region)

        region = largest_connected_component(region)

        if region.sum() > peeled.sum() * 0.5:
            peeled = region

    # --------------------------------------------------------
    # CONVEX HULL
    # --------------------------------------------------------

    try:

        hull = convex_hull_image(peeled)

        global_thresh = filters.threshold_otsu(gray_norm)

        tissue = gray_norm > (global_thresh * 0.4)

        refined = hull & ndimage.binary_fill_holes(tissue)

        refined = largest_connected_component(refined)

    except Exception:

        refined = peeled

    # --------------------------------------------------------
    # WATERSHED
    # --------------------------------------------------------

    gradient = filters.sobel(gray_norm)

    markers = np.zeros_like(
        gray_norm,
        dtype=np.int32
    )

    markers[
        morphology.erosion(refined, disk(8))
    ] = 2

    markers[
        ~morphology.dilation(refined, disk(6))
    ] = 1

    ws = segmentation.watershed(
        gradient,
        markers
    )

    final_mask = ndimage.binary_fill_holes(ws == 2)

    # --------------------------------------------------------
    # FINAL CLEANUP
    # --------------------------------------------------------

    final_mask = morphology.closing(
        final_mask,
        disk(4)
    )

    final_mask = morphology.opening(
        final_mask,
        disk(2)
    )

    final_mask = ndimage.binary_fill_holes(final_mask)

    final_mask = largest_connected_component(final_mask)

    # --------------------------------------------------------
    # APPLY MASK
    # --------------------------------------------------------

    mask_u8 = (final_mask * 255).astype(np.uint8)

    skull_stripped = cv2.bitwise_and(
        image_u8,
        image_u8,
        mask=mask_u8
    )

    return skull_stripped

# ─────────────────────────────────────────────────────────────
# PROCESS ALL PATIENT FOLDERS
# ─────────────────────────────────────────────────────────────

for patient_folder in os.listdir(BASE_INPUT):

    patient_path = os.path.join(
        BASE_INPUT,
        patient_folder
    )

    # Skip non-folder
    if not os.path.isdir(patient_path):
        continue

    # --------------------------------------------------------
    # IMAGE FOLDER ONLY
    # --------------------------------------------------------

    image_root = os.path.join(
        patient_path,
        "image"
    )

    # Ignore lesion folder completely
    if not os.path.exists(image_root):
        continue

    print("\n" + "=" * 70)
    print(f"PROCESSING: {patient_folder}")
    print("=" * 70)

    # --------------------------------------------------------
    # GET ALL MODALITY FOLDERS
    # --------------------------------------------------------

    modality_folders = sorted([

        os.path.join(image_root, folder)

        for folder in os.listdir(image_root)

        if os.path.isdir(
            os.path.join(image_root, folder)
        )
    ])

    print(f"Found {len(modality_folders)} modality folders")

    # --------------------------------------------------------
    # PROCESS EACH MODALITY
    # --------------------------------------------------------

    for modality_folder in modality_folders:

        modality_name = os.path.basename(modality_folder)

        print(f"\n➡ Processing: {modality_name}")

        # ----------------------------------------------------
        # CREATE OUTPUT FOLDER
        # ----------------------------------------------------

        output_folder = os.path.join(
            BASE_OUTPUT,
            patient_folder,
            "image",
            modality_name
        )

        os.makedirs(output_folder, exist_ok=True)

        # ----------------------------------------------------
        # GET ALL IMAGE SLICES
        # ----------------------------------------------------

        image_files = sorted([

            f for f in os.listdir(modality_folder)

            if f.lower().endswith(
                (
                    ".png",
                    ".jpg",
                    ".jpeg",
                    ".bmp",
                    ".tif",
                    ".tiff"
                )
            )
        ])

        print(f"   Found {len(image_files)} slices")

        # ----------------------------------------------------
        # PROCESS EACH SLICE
        # ----------------------------------------------------

        for idx, filename in enumerate(image_files):

            image_path = os.path.join(
                modality_folder,
                filename
            )

            image = cv2.imread(
                image_path,
                cv2.IMREAD_GRAYSCALE
            )

            if image is None:
                print(f"❌ Could not read {filename}")
                continue

            # ------------------------------------------------
            # SKULL STRIP
            # ------------------------------------------------

            result = skull_strip(image)

            # ------------------------------------------------
            # SAVE OUTPUT
            # ------------------------------------------------

            output_path = os.path.join(
                output_folder,
                f"stripped_{filename}"
            )

            cv2.imwrite(output_path, result)

            if (idx + 1) % 10 == 0:
                print(f"   Processed {idx + 1} slices")

        print(f"✔ Saved in:")
        print(output_folder)

print("\n" + "=" * 70)
print("✅ ALL SKULL STRIPPING COMPLETED")
print("=" * 70)