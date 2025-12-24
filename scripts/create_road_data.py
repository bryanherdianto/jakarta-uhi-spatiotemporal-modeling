import osmnx as ox
import geopandas as gpd
import pandas as pd
import os

# Configuration - fetch major roads only (Motorway to Tertiary)
# Only mainland Jakarta (excluding Kepulauan Seribu)
mainland_kotas = [
    "Kota Jakarta Pusat, DKI Jakarta, Indonesia",
    "Kota Jakarta Utara, DKI Jakarta, Indonesia",
    "Kota Jakarta Barat, DKI Jakarta, Indonesia",
    "Kota Jakarta Selatan, DKI Jakarta, Indonesia",
    "Kota Jakarta Timur, DKI Jakarta, Indonesia",
]

tags_jalan = {"highway": ["motorway", "trunk", "primary", "secondary", "tertiary"]}
output_folder = "processed_data"

# Create output folder if not exists
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

print("Fetching main road network data for mainland Jakarta...")

# Fetch roads for each Kota and collect them
gdf_list = []
for kota in mainland_kotas:
    print(f"  - Fetching roads: {kota}")
    try:
        gdf = ox.features_from_place(kota, tags=tags_jalan)
        gdf_list.append(gdf)
    except Exception as e:
        print(f"    Warning: Could not fetch roads for {kota}: {e}")

# Combine all road data into one GeoDataFrame
if gdf_list:
    gdf_jalan = gpd.GeoDataFrame(pd.concat(gdf_list, ignore_index=True))

    # Remove duplicate roads (roads that appear in multiple Kota boundaries)
    gdf_jalan = gdf_jalan.drop_duplicates(subset="geometry")

    # Convert to UTM 48S (Meters)
    gdf_jalan = gdf_jalan.to_crs(epsg=32748)

    # Save to GeoJSON
    output_path = f"{output_folder}/jalan_jakarta.geojson"
    gdf_jalan.to_file(output_path, driver="GeoJSON")

    print(f"\nDone! Road data saved at: {output_path}")
    print(f"Total road features: {len(gdf_jalan)}")
else:
    print("Error: Could not fetch road data.")
