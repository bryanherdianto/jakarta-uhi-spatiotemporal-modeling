import rasterio
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, LineString
from pyproj import Transformer
import os

# Configuration
years = [2013, 2015, 2017, 2019, 2021, 2023]
input_base_path = "processed_data"
output_base_path = "results/UHI_Analysis"


def analyze_uhi():
    if not os.path.exists(output_base_path):
        os.makedirs(output_base_path)

    stats_list = []
    centroids_utm = []  # Store UTM coordinates
    centroids_wgs84 = []  # Store WGS84 coordinates
    raster_crs = None

    print("Starting UHI Hotspot Analysis (2013-2023)...")

    for year in years:
        lst_path = f"{input_base_path}/{year}/LST_Jakarta.tif"

        if not os.path.exists(lst_path):
            print(f"Skip year {year}: File not found.")
            continue

        with rasterio.open(lst_path) as src:
            lst_data = src.read(1)
            transform = src.transform
            nodata = src.nodata
            raster_crs = src.crs  # Get CRS from raster

            # Mask nodata and NaN values
            mask = (lst_data != nodata) & (~np.isnan(lst_data))
            valid_lst = lst_data[mask]

            if len(valid_lst) == 0:
                print(f"Year {year} has empty data!")
                continue

            # Calculate threshold statistics
            mean_temp = np.nanmean(valid_lst)
            std_temp = np.nanstd(valid_lst)

            # Hotspot definition: > Mean + 1 STD
            threshold_hotspot = mean_temp + (1.0 * std_temp)

            print(
                f"Year {year} | Mean: {mean_temp:.2f}C | Hotspot Threshold: > {threshold_hotspot:.2f}C"
            )

            # Create classification map (1 = Non-UHI, 2 = UHI Hotspot)
            uhi_map = np.zeros_like(lst_data, dtype=np.uint8)
            uhi_map[mask] = 1
            uhi_map[(lst_data > threshold_hotspot) & mask] = 2

            # Save UHI classification raster with colormap
            out_meta = src.meta.copy()
            out_meta.update(dtype=rasterio.uint8, nodata=0)

            # Create colormap: 0=nodata (transparent), 1=Non-UHI (green), 2=Hotspot (red)
            uhi_colormap = {
                0: (0, 0, 0, 0),  # Transparent (nodata)
                1: (0, 200, 100, 255),  # Green (normal temperature)
                2: (255, 50, 50, 255),  # Red (UHI hotspot)
            }

            with rasterio.open(
                f"{output_base_path}/UHI_Map_{year}.tif", "w", **out_meta
            ) as dest:
                dest.write(uhi_map, 1)
                dest.write_colormap(1, uhi_colormap)

            # Calculate hotspot area
            pixel_size_x = transform[0]
            pixel_size_y = -transform[4]
            pixel_area_m2 = pixel_size_x * pixel_size_y

            hotspot_pixels = np.sum(uhi_map == 2)
            hotspot_area_km2 = (hotspot_pixels * pixel_area_m2) / 1_000_000

            # Calculate centroid of hotspot pixels
            rows, cols = np.where(uhi_map == 2)
            if len(rows) > 0:
                avg_row = np.mean(rows)
                avg_col = np.mean(cols)
                center_x, center_y = rasterio.transform.xy(transform, avg_row, avg_col)
            else:
                center_x, center_y = (0, 0)

            # Store statistics
            stats_list.append(
                {
                    "Year": year,
                    "Mean_Temp": mean_temp,
                    "Std_Dev": std_temp,
                    "Hotspot_Threshold": threshold_hotspot,
                    "Hotspot_Area_km2": hotspot_area_km2,
                    "Centroid_X_UTM": center_x,
                    "Centroid_Y_UTM": center_y,
                }
            )

            centroids_utm.append(Point(center_x, center_y))

    # Save statistics table to CSV
    df = pd.DataFrame(stats_list)
    df.to_csv(f"{output_base_path}/UHI_Statistics_2013_2023.csv", index=False)
    print("Statistics table saved to CSV.")

    # Create centroid points and trajectory lines
    if len(df) > 1 and raster_crs is not None:
        print(f"Raster CRS: {raster_crs}")

        # Create GeoDataFrame with raster's CRS
        gdf_points = gpd.GeoDataFrame(df, geometry=centroids_utm, crs=raster_crs)

        # Convert to WGS84 for Google Earth compatibility
        gdf_points_wgs84 = gdf_points.to_crs("EPSG:4326")

        # Add WGS84 coordinates to properties
        gdf_points_wgs84["Longitude"] = gdf_points_wgs84.geometry.x
        gdf_points_wgs84["Latitude"] = gdf_points_wgs84.geometry.y

        gdf_points_wgs84.to_file(
            f"{output_base_path}/UHI_Centroids.geojson", driver="GeoJSON"
        )
        print(
            f"Centroids saved. Sample coordinate: {gdf_points_wgs84.geometry.iloc[0].x:.4f}, {gdf_points_wgs84.geometry.iloc[0].y:.4f}"
        )

        # Create trajectory lines connecting consecutive years
        lines_utm = []
        for i in range(len(centroids_utm) - 1):
            line = LineString([centroids_utm[i], centroids_utm[i + 1]])
            lines_utm.append(line)

        gdf_lines = gpd.GeoDataFrame(geometry=lines_utm, crs=raster_crs)
        gdf_lines["From_Year"] = df["Year"][:-1].values
        gdf_lines["To_Year"] = df["Year"][1:].values

        # Convert to WGS84 for Google Earth compatibility
        gdf_lines_wgs84 = gdf_lines.to_crs("EPSG:4326")
        gdf_lines_wgs84.to_file(
            f"{output_base_path}/UHI_Movement_Trajectory.geojson", driver="GeoJSON"
        )

        print("Centroid and Trajectory vectors saved (GeoJSON in WGS84).")

    print("\nUHI Hotspot Analysis Complete!")


if __name__ == "__main__":
    analyze_uhi()
