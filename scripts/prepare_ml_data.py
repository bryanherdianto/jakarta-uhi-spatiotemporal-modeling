import rasterio
import numpy as np
import os
import glob

# Configuration
base_path = "processed_data"
years_train = [2013, 2015, 2017, 2019, 2021]
year_target = 2023

# Static feature paths
dem_path = os.path.join(base_path, "DEM_Jakarta_resampled.tif")
dist_path = os.path.join(base_path, "Distance_to_Road.tif")


def load_raster_as_array(path):
    with rasterio.open(path) as src:
        return src.read(1).flatten()


def prepare_data():
    print("Starting ML Dataset Preparation...")

    X_list = []
    y_list = []

    # Load static features
    print("   Loading static features...")

    if os.path.exists(dem_path):
        dem = load_raster_as_array(dem_path)
        print(f"      DEM loaded ({len(dem)} pixels)")
        use_dem = True
    else:
        print(f"      DEM not found: {dem_path}")
        dem = None
        use_dem = False

    if os.path.exists(dist_path):
        dist = load_raster_as_array(dist_path)
        print(f"      Distance to Road loaded ({len(dist)} pixels)")
        use_dist = True
    else:
        print(f"      Distance to Road not found, skipping.")
        dist = None
        use_dist = False

    # Process each year
    all_years = years_train + [year_target]

    for year in all_years:
        print(f"   Processing year {year}...")
        path_year = os.path.join(base_path, str(year))

        try:
            lst = load_raster_as_array(os.path.join(path_year, "LST_Jakarta.tif"))
            ndvi = load_raster_as_array(os.path.join(path_year, "NDVI_Jakarta.tif"))
            ndbi = load_raster_as_array(os.path.join(path_year, "NDBI_Jakarta.tif"))

            # Filter valid data (exclude nodata)
            valid_mask = (
                (lst != -999)
                & (~np.isnan(lst))
                & (ndvi != -999)
                & (~np.isnan(ndvi))
                & (ndbi != -999)
                & (~np.isnan(ndbi))
            )

            # Build feature list dynamically
            features = [ndvi[valid_mask], ndbi[valid_mask]]
            feature_names = ["NDVI", "NDBI"]

            if use_dem and dem is not None:
                if len(dem) == len(lst):
                    features.append(dem[valid_mask])
                    feature_names.append("DEM")
                else:
                    print(f"      DEM dimension mismatch, skipping for year {year}")

            if use_dist and dist is not None:
                if len(dist) == len(lst):
                    features.append(dist[valid_mask])
                    feature_names.append("Distance")
                else:
                    print(
                        f"      Distance dimension mismatch, skipping for year {year}"
                    )

            # Stack features
            X_year = np.column_stack(features)
            y_year = lst[valid_mask]

            # Save dataset per year
            output_file = os.path.join(base_path, f"dataset_{year}.npz")
            np.savez_compressed(output_file, X=X_year, y=y_year, features=feature_names)
            print(
                f"      Dataset {year} saved ({len(y_year)} pixels, features: {feature_names})."
            )

        except Exception as e:
            print(f"   Error processing {year}: {e}")

    print("Done! Data ready for training.")


if __name__ == "__main__":
    prepare_data()
