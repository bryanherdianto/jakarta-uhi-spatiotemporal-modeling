import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject, calculate_default_transform
import numpy as np
import os

# Configuration
dem_input = "raw_data/DEM_Jakarta.tif"
ref_raster = "processed_data/2023/LST_Jakarta.tif"
dem_output = "processed_data/DEM_Jakarta_resampled.tif"


def resample_dem_to_match():
    print("Resampling DEM to match LST dimensions...")

    # Load reference raster
    print("   Loading reference raster (LST 2023)...")
    with rasterio.open(ref_raster) as ref:
        ref_crs = ref.crs
        ref_transform = ref.transform
        ref_width = ref.width
        ref_height = ref.height
        ref_bounds = ref.bounds
        print(f"      Target shape: ({ref_height}, {ref_width})")
        print(f"      Target CRS: {ref_crs}")
        print(f"      Target resolution: {ref.res}")

    # Load and resample DEM
    print("   Loading DEM and resampling...")
    with rasterio.open(dem_input) as src:
        print(f"      Source shape: {src.shape}")
        print(f"      Source CRS: {src.crs}")
        print(f"      Source resolution: {src.res}")

        # Create empty array with target dimensions
        dem_resampled = np.empty((ref_height, ref_width), dtype=np.float32)

        # Reproject and resample
        reproject(
            source=rasterio.band(src, 1),
            destination=dem_resampled,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=ref_transform,
            dst_crs=ref_crs,
            resampling=Resampling.bilinear,
        )

        # Create output profile
        out_profile = src.profile.copy()
        out_profile.update(
            crs=ref_crs,
            transform=ref_transform,
            width=ref_width,
            height=ref_height,
            dtype=rasterio.float32,
            nodata=-999,
        )

    # Save result
    print("   Saving resampled DEM...")
    with rasterio.open(dem_output, "w", **out_profile) as dst:
        dst.write(dem_resampled, 1)

    print(f"Done! Resampled DEM saved: {dem_output}")
    print(f"   New shape: ({ref_height}, {ref_width})")
    print(f"   Total pixels: {ref_height * ref_width}")


if __name__ == "__main__":
    if os.path.exists(dem_input) and os.path.exists(ref_raster):
        resample_dem_to_match()
    else:
        print("Error: DEM or reference raster not found!")
        if not os.path.exists(dem_input):
            print(f"   Missing: {dem_input}")
        if not os.path.exists(ref_raster):
            print(f"   Missing: {ref_raster}")
