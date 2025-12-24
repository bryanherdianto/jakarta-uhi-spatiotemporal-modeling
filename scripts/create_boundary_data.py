import osmnx as ox
import geopandas as gpd
import pandas as pd
import os

# Configuration - Only mainland Jakarta (excluding Kepulauan Seribu)
mainland_kotas = [
    "Kota Jakarta Pusat, DKI Jakarta, Indonesia",
    "Kota Jakarta Utara, DKI Jakarta, Indonesia",
    "Kota Jakarta Barat, DKI Jakarta, Indonesia",
    "Kota Jakarta Selatan, DKI Jakarta, Indonesia",
    "Kota Jakarta Timur, DKI Jakarta, Indonesia",
]

output_folder = "processed_data"

# Create output folder if not exists
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

print("Fetching mainland Jakarta boundaries (excluding Kepulauan Seribu)...")

# Fetch each Kota boundary and collect them
gdf_list = []
for kota in mainland_kotas:
    print(f"  - Fetching: {kota}")
    try:
        gdf = ox.geocode_to_gdf(kota)
        gdf_list.append(gdf)
    except Exception as e:
        print(f"    Warning: Could not fetch {kota}: {e}")

# Combine all Kota boundaries into one GeoDataFrame
if gdf_list:
    gdf_combined = gpd.GeoDataFrame(pd.concat(gdf_list, ignore_index=True))

    # Dissolve all boundaries into a single polygon (mainland Jakarta)
    gdf_combined["dissolve_key"] = 1
    gdf_jakarta_mainland = gdf_combined.dissolve(by="dissolve_key")

    # Clean up and add metadata
    gdf_jakarta_mainland = gdf_jakarta_mainland.reset_index(drop=True)
    gdf_jakarta_mainland["name"] = "Mainland Jakarta (DKI Jakarta)"
    gdf_jakarta_mainland["description"] = (
        "Merged boundary of 5 Kota in mainland Jakarta, excluding Kepulauan Seribu"
    )

    # Keep only essential columns
    gdf_jakarta_mainland = gdf_jakarta_mainland[["name", "description", "geometry"]]

    # Save to GeoJSON file
    output_path = f"{output_folder}/batas_jakarta.geojson"
    gdf_jakarta_mainland.to_file(output_path, driver="GeoJSON")

    print(f"\nDone! File saved at: {output_path}")
else:
    print("Error: Could not fetch any Kota boundaries.")
