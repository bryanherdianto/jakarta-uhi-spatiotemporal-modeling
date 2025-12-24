import rasterio
import numpy as np
import joblib
import os

# Configuration
model_path = "results/UHI_Model_RF.pkl"
stats_path = "results/yearly_stats.pkl"  # For denormalization
base_path = "processed_data"
last_year_path = os.path.join(base_path, "2023")
output_path = "results/LST_Prediction_2030.tif"

# Static feature paths
dem_path = os.path.join(base_path, "DEM_Jakarta_resampled.tif")
dist_path = os.path.join(base_path, "Distance_to_Road.tif")


def predict_future():
    print("Starting LST Prediction for 2030...")

    # Load model
    if not os.path.exists(model_path):
        print("Error: Model file not found. Run train_model.py first!")
        return
    rf_model = joblib.load(model_path)
    print("   Model loaded.")

    # Load yearly stats for denormalization
    if not os.path.exists(stats_path):
        print("Error: yearly_stats.pkl not found. Run train_model.py first!")
        return
    yearly_stats = joblib.load(stats_path)
    global_mean = yearly_stats["global"]["mean"]
    global_std = yearly_stats["global"]["std"]
    print(f"   Stats loaded: Global Mean={global_mean:.1f}°C, Std={global_std:.1f}°C")

    # Load base features from 2023
    print("   Loading 2023 data as baseline...")
    with rasterio.open(os.path.join(last_year_path, "NDVI_Jakarta.tif")) as src:
        ndvi_2023 = src.read(1)
        profile = src.profile

    with rasterio.open(os.path.join(last_year_path, "NDBI_Jakarta.tif")) as src:
        ndbi_2023 = src.read(1)

    # Load static features (optional)
    use_dem = os.path.exists(dem_path)
    use_dist = os.path.exists(dist_path)

    if use_dem:
        with rasterio.open(dem_path) as src:
            dem = src.read(1)
        print("   DEM loaded")
    else:
        print("   DEM not found, skipping")
        dem = None

    if use_dist:
        with rasterio.open(dist_path) as src:
            dist = src.read(1)
        print("   Distance to Road loaded")
    else:
        print("   Distance to Road not found, skipping")
        dist = None

    # Apply future scenario: vegetation -10%, buildings +10%
    print("   Applying scenario: Vegetation -10%, Buildings +10%...")

    ndvi_2030 = ndvi_2023 * 0.90
    ndbi_2030 = ndbi_2023 * 1.10
    ndbi_2030 = np.where(ndbi_2030 > 1, 1, ndbi_2030)

    # Prepare prediction array
    valid_mask = (ndvi_2023 != -999) & (~np.isnan(ndvi_2023))

    # Build features dynamically based on available data
    features = [ndvi_2030[valid_mask], ndbi_2030[valid_mask]]

    if use_dem and dem is not None and len(dem.flatten()) == len(ndvi_2023.flatten()):
        features.append(dem[valid_mask])

    if (
        use_dist
        and dist is not None
        and len(dist.flatten()) == len(ndvi_2023.flatten())
    ):
        features.append(dist[valid_mask])

    X_2030 = np.column_stack(features)

    # Predict (outputs normalized anomalies)
    print(f"   Predicting {len(X_2030)} pixels with {X_2030.shape[1]} features...")
    y_pred_norm = rf_model.predict(X_2030)

    # Denormalize: convert anomalies back to absolute temperature
    y_pred_2030 = y_pred_norm * global_std + global_mean
    print(
        f"   Predicted temp range: {y_pred_2030.min():.1f}°C - {y_pred_2030.max():.1f}°C"
    )

    # Reshape back to map
    print("   Rebuilding map...")
    lst_2030_map = np.full(ndvi_2023.shape, -999.0, dtype=np.float32)
    lst_2030_map[valid_mask] = y_pred_2030

    # Save float result (for analysis)
    profile.update(dtype=rasterio.float32, count=1, nodata=-999)
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(lst_2030_map, 1)

    # Create 8-bit colored version for Google Earth Pro
    print("   Creating colored version for Google Earth...")

    # Normalize to 0-255 range (20°C=0, 50°C=255)
    temp_min, temp_max = 20.0, 50.0
    lst_normalized = np.clip(
        (lst_2030_map - temp_min) / (temp_max - temp_min) * 254 + 1, 0, 255
    )
    lst_normalized = np.where(valid_mask, lst_normalized, 0).astype(np.uint8)

    # Create heat colormap (256 entries: 0=nodata, 1-255=temp gradient)
    colormap = {0: (0, 0, 0, 0)}  # Transparent nodata
    for i in range(1, 256):
        ratio = (i - 1) / 254.0
        if ratio < 0.25:  # Blue to Cyan
            r, g, b = 0, int(255 * ratio * 4), 255
        elif ratio < 0.5:  # Cyan to Green
            r, g, b = 0, 255, int(255 * (1 - (ratio - 0.25) * 4))
        elif ratio < 0.75:  # Green to Yellow
            r, g, b = int(255 * (ratio - 0.5) * 4), 255, 0
        else:  # Yellow to Red
            r, g, b = 255, int(255 * (1 - (ratio - 0.75) * 4)), 0
        colormap[i] = (r, g, b, 255)

    # Save colored GeoTIFF
    colored_output = output_path.replace(".tif", "_colored.tif")
    profile_8bit = profile.copy()
    profile_8bit.update(dtype=rasterio.uint8, count=1, nodata=0)

    with rasterio.open(colored_output, "w", **profile_8bit) as dst:
        dst.write(lst_normalized, 1)
        dst.write_colormap(1, colormap)

    print(f"Prediction complete!")
    print(f"   Float version: {output_path}")
    print(f"   Colored version: {colored_output} (for Google Earth)")


if __name__ == "__main__":
    predict_future()
