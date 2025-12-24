import rasterio
from rasterio import features
from rasterio.warp import transform_geom
from scipy.ndimage import distance_transform_edt
from shapely.geometry import shape, mapping
import numpy as np
import json
import os

# Configuration
road_path = "processed_data/jalan_jakarta.geojson"
ref_raster_path = "processed_data/2023/LST_Jakarta.tif"
output_path = "processed_data/Distance_to_Road.tif"


def load_geojson_geometries(geojson_path):
    """Load geometries from GeoJSON file using json."""
    with open(geojson_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Get CRS (default WGS84)
    crs = "EPSG:4326"
    if "crs" in data:
        crs_info = data.get("crs", {}).get("properties", {}).get("name", "EPSG:4326")
        if "EPSG" in str(crs_info):
            crs = crs_info

    # Extract geometries
    geometries = []
    if data["type"] == "FeatureCollection":
        for feature in data["features"]:
            geometries.append(feature["geometry"])
    elif data["type"] == "Feature":
        geometries.append(data["geometry"])
    else:
        geometries.append(data)

    return geometries, crs


def create_distance_raster():
    print("Loading reference raster (LST 2023)...")
    with rasterio.open(ref_raster_path) as src:
        ref_shape = src.shape
        ref_transform = src.transform
        ref_crs = src.crs
        profile = src.profile

    print("Loading road GeoJSON...")
    geometries, src_crs = load_geojson_geometries(road_path)
    print(f"   Loaded {len(geometries)} road features")

    # Reproject geometries to match raster CRS
    print(f"Reprojecting roads from {src_crs} to {ref_crs}...")
    reprojected_geoms = []
    for geom in geometries:
        try:
            reproj = transform_geom(src_crs, ref_crs, geom)
            reprojected_geoms.append(reproj)
        except Exception as e:
            continue
    print(f"   Reprojected {len(reprojected_geoms)} geometries")

    print("Rasterizing road lines...")
    shapes = ((geom, 1) for geom in reprojected_geoms)

    # Burn roads into raster (1 = Road, 0 = Not Road)
    road_mask = features.rasterize(
        shapes=shapes,
        out_shape=ref_shape,
        transform=ref_transform,
        fill=0,
        dtype="uint8",
    )

    print("Calculating Euclidean Distance...")
    # Invert mask for distance calculation
    road_mask_inverted = 1 - road_mask

    # Calculate distance in pixels
    dist_pixels = distance_transform_edt(road_mask_inverted)

    # Convert distance to meters
    pixel_size = ref_transform[0]
    dist_meters = dist_pixels * pixel_size

    print("Saving to TIF...")
    profile.update(dtype=rasterio.float32, count=1, nodata=-9999)

    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(dist_meters.astype(rasterio.float32), 1)

    print(f"Done! Distance map saved at: {output_path}")


if __name__ == "__main__":
    if os.path.exists(ref_raster_path):
        create_distance_raster()
    else:
        print("Error: Could not find the reference LST file. Please check path.")
