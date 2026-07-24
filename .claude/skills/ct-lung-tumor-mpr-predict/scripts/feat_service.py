"""
Feature extraction service for ct-lung-tumor-mpr-predict.

Self-contained pipeline for lung CT tumor radiomics feature extraction.
Pipeline: intensity windowing -> resampling -> radiomics feature extraction.
"""

import SimpleITK as sitk
import numpy as np
from pathlib import Path
from radiomics.featureextractor import RadiomicsFeatureExtractor
from typing import Dict, Optional

_SKILL_DIR = Path(__file__).parent.parent
CFG_DIR = _SKILL_DIR / "configs"


class CTRadiomicsService:
    """Feature extraction service used by ct-lung-tumor-mpr-predict.

    Pipeline: intensity windowing [-100, 200] HU -> resample to [1,1,1] mm -> radiomics.

    Usage::

        service = CTRadiomicsService()
        image = sitk.ReadImage("path/to/ct_image.nii.gz")
        mask = sitk.ReadImage("path/to/segmentation.nii.gz")
        features = service.process(image, mask)
        # features -> {"Radiomics@original_firstorder_Mean": ..., ...}
    """

    # Soft-tissue window: [-100, 200] HU -> [-100, 200]
    WINDOW_MINIMUM = -100
    WINDOW_MAXIMUM = 200
    OUTPUT_MINIMUM = -100.0
    OUTPUT_MAXIMUM = 200.0

    # Target spacing for resampling (mm)
    OUT_SPACING = [1.0, 1.0, 1.0]

    def __init__(self, radiomics_config=None):
        radiomics_cfg_path = str(radiomics_config or (CFG_DIR / "CT.yaml"))
        self.extractor = RadiomicsFeatureExtractor(radiomics_cfg_path)

    def apply_windowing(self, image: sitk.Image) -> sitk.Image:
        """Apply intensity windowing (soft-tissue window: [-100, 200] HU)."""
        return sitk.IntensityWindowing(
            image,
            windowMinimum=self.WINDOW_MINIMUM,
            windowMaximum=self.WINDOW_MAXIMUM,
            outputMinimum=self.OUTPUT_MINIMUM,
            outputMaximum=self.OUTPUT_MAXIMUM,
        )

    def apply_resampling(self, image: sitk.Image, is_mask: bool = False) -> sitk.Image:
        """Resample to target spacing, LPS direction, and zero origin."""
        out_spacing = self.OUT_SPACING
        original_size = image.GetSize()
        original_spacing = image.GetSpacing()

        same_spacing = all(
            original_spacing[i] == out_spacing[i] for i in range(len(original_spacing))
        )

        if not same_spacing:
            out_size = [
                int(round(osz * ospc / nspc))
                for osz, ospc, nspc in zip(original_size, original_spacing, out_spacing)
            ]
            resample_filter = sitk.ResampleImageFilter()
            resample_filter.SetOutputSpacing(out_spacing)
            resample_filter.SetSize(out_size)
            resample_filter.SetOutputDirection(image.GetDirection())
            resample_filter.SetOutputOrigin(image.GetOrigin())
            resample_filter.SetTransform(sitk.Transform())

            if is_mask:
                resample_filter.SetInterpolator(sitk.sitkNearestNeighbor)
            else:
                resample_filter.SetInterpolator(sitk.sitkBSpline)

            image = resample_filter.Execute(image)

        image = sitk.DICOMOrient(image, "LPS")
        image.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
        image.SetOrigin((0.0, 0.0, 0.0))

        return image

    def extract_features(self, image: sitk.Image, mask: sitk.Image) -> Dict[str, float]:
        """Run pyradiomics feature extraction on the given image and mask."""
        image_np = sitk.GetArrayFromImage(image)
        mask_np = sitk.GetArrayFromImage(mask)

        is_3d = image_np.ndim == 3 and all(s > 1 for s in image_np.shape)

        if mask_np.sum() == 0:
            return {}

        image_roi_np = image_np
        mask_roi_np = mask_np

        labels = [l for l in np.unique(mask_roi_np) if l > 0]
        if not labels:
            return {}

        label = labels[0]
        mask_roi_i_np = np.where(mask_roi_np == label, 1, 0)

        if mask_roi_i_np.sum() < 5:
            return {}

        img_sitk_in = sitk.GetImageFromArray(
            image_roi_np if is_3d else image_roi_np[np.newaxis]
        )
        msk_sitk_in = sitk.GetImageFromArray(
            mask_roi_i_np if is_3d else mask_roi_i_np[np.newaxis]
        )

        features_raw = self.extractor.execute(img_sitk_in, msk_sitk_in)
        features = {
            f"Radiomics@{key}": features_raw[key]
            for key in features_raw
            if not key.startswith("diagnostics_")
        }
        return features

    def process(
        self, image: sitk.Image, mask: Optional[sitk.Image] = None
    ) -> Dict[str, float]:
        """Run the full feature-extraction pipeline on a single CT image.

        Args:
            image: SimpleITK image of the CT scan.
            mask: SimpleITK image of the segmentation mask. If None, a full-image
                  mask (all voxels = 1) is created automatically.

        Returns:
            Dict mapping ``Radiomics@<feature_name>`` to float values.
        """
        if mask is None:
            arr = sitk.GetArrayFromImage(image)
            mask = sitk.GetImageFromArray(np.ones(arr.shape, dtype=np.uint8))
            mask.CopyInformation(image)

        image = self.apply_windowing(image)
        image = self.apply_resampling(image, is_mask=False)
        mask = self.apply_resampling(mask, is_mask=True)

        return self.extract_features(image, mask)


if __name__ == "__main__":
    import pandas as pd
    import sys

    data_dir = Path(__file__).parent.parent / "data"
    image_files = sorted(data_dir.glob("*IMG*.nii.gz"))
    mask_files = sorted(data_dir.glob("*MASK*.nii.gz"))

    if not image_files:
        print(f"No image files found in {data_dir}", file=sys.stderr)
        sys.exit(1)

    service = CTRadiomicsService()
    rows = []
    for img_path, msk_path in zip(image_files, mask_files):
        case_id = img_path.name.replace("_IMG.nii.gz", "")
        print(f"Processing: {case_id}")
        image = sitk.ReadImage(str(img_path))
        mask = sitk.ReadImage(str(msk_path))
        features = service.process(image, mask)
        features["case_id"] = case_id
        rows.append(features)

    df = pd.DataFrame(rows)
    cols = ["case_id"] + [c for c in df.columns if c != "case_id"]
    df = df[cols]

    out_path = Path(__file__).parent / "features.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows x {len(df.columns)} columns to {out_path}")
