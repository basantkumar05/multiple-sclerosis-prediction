# ============================================================
# AXIAL SLICING WITH SEPARATE MODALITY FOLDERS
# ============================================================

# Install:
# pip install nibabel opencv-python numpy tqdm

import os
import cv2
import numpy as np
import nibabel as nib
from tqdm import tqdm

# ============================================================
# INPUT DATASET
# ============================================================

DATASET_PATH = r"C:\Users\basan\Desktop\project_ms\slice\BMRI Lesion Datasets"

# ============================================================
# OUTPUT FOLDER
# ============================================================

OUTPUT_PATH = r"C:\Users\basan\Desktop\BMRI_Axial_Slices"

os.makedirs(OUTPUT_PATH, exist_ok=True)

# ============================================================
# NORMALIZATION FUNCTION
# ============================================================

def normalize_image(img):

    img = img.astype(np.float32)

    img = (img - np.min(img)) / (np.max(img) - np.min(img) + 1e-8)

    img = (img * 255).astype(np.uint8)

    return img

# ============================================================
# PROCESS ALL PATIENTS
# ============================================================

patients = os.listdir(DATASET_PATH)

for patient in patients:

    patient_path = os.path.join(DATASET_PATH, patient)

    if not os.path.isdir(patient_path):
        continue

    print(f"\n===================================")
    print(f"Processing {patient}")
    print(f"===================================")

    # --------------------------------------------------------
    # INPUT FOLDERS
    # --------------------------------------------------------

    image_folder = os.path.join(patient_path, "image")
    lesion_folder = os.path.join(patient_path, "lesion")

    # --------------------------------------------------------
    # OUTPUT PATIENT FOLDER
    # --------------------------------------------------------

    output_patient = os.path.join(OUTPUT_PATH, patient)

    os.makedirs(output_patient, exist_ok=True)

    # ========================================================
    # PROCESS MRI IMAGES
    # ========================================================

    for file in os.listdir(image_folder):

        if not (file.endswith(".nii") or file.endswith(".nii.gz")):
            continue

        file_path = os.path.join(image_folder, file)

        print(f"\nReading MRI: {file}")

        # Remove extension
        base_name = file.replace(".nii.gz", "").replace(".nii", "")

        # Example:
        # 1-T1
        # 1-T2
        # 1-Flair

        # ----------------------------------------------------
        # CREATE OUTPUT FOLDER
        # ----------------------------------------------------

        modality_folder = os.path.join(
            output_patient,
            "image",
            f"{base_name}_slice"
        )

        os.makedirs(modality_folder, exist_ok=True)

        # ----------------------------------------------------
        # LOAD NIFTI
        # ----------------------------------------------------

        nii = nib.load(file_path)

        data = nii.get_fdata()

        # ----------------------------------------------------
        # AXIAL SLICING
        # ----------------------------------------------------

        for i in tqdm(range(data.shape[2])):

            slice_img = data[:, :, i]

            # Normalize image
            slice_img = normalize_image(slice_img)

            # Save slice
            save_name = f"slice_{i:03d}.png"

            save_path = os.path.join(modality_folder, save_name)

            cv2.imwrite(save_path, slice_img)

    # ========================================================
    # PROCESS LESION MASKS
    # ========================================================

    for file in os.listdir(lesion_folder):

        if not (file.endswith(".nii") or file.endswith(".nii.gz")):
            continue

        file_path = os.path.join(lesion_folder, file)

        print(f"\nReading Lesion: {file}")

        base_name = file.replace(".nii.gz", "").replace(".nii", "")

        # ----------------------------------------------------
        # CREATE OUTPUT FOLDER
        # ----------------------------------------------------

        lesion_out_folder = os.path.join(
            output_patient,
            "lesion",
            f"{base_name}_slice"
        )

        os.makedirs(lesion_out_folder, exist_ok=True)

        # ----------------------------------------------------
        # LOAD NIFTI
        # ----------------------------------------------------

        nii = nib.load(file_path)

        data = nii.get_fdata()

        # ----------------------------------------------------
        # AXIAL SLICING
        # ----------------------------------------------------

        for i in tqdm(range(data.shape[2])):

            slice_mask = data[:, :, i]

            # Binary mask
            slice_mask = (slice_mask > 0).astype(np.uint8) * 255

            # Save slice
            save_name = f"slice_{i:03d}.png"

            save_path = os.path.join(lesion_out_folder, save_name)

            cv2.imwrite(save_path, slice_mask)

print("\n======================================")
print("ALL AXIAL SLICES SAVED SUCCESSFULLY")
print("======================================")