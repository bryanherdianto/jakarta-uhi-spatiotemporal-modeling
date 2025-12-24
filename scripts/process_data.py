import rasterio
from rasterio.mask import mask
from rasterio.warp import transform_geom
import fiona
from shapely.geometry import shape
import json
import numpy as np
import os

# Jakarta boundary file path
JAKARTA_BOUNDARY = "processed_data/batas_jakarta.geojson"


def load_boundary_geojson(geojson_path):
    """Load boundary from GeoJSON file."""
    with open(geojson_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Get CRS (default WGS84)
    crs = data.get("crs", {}).get("properties", {}).get("name", "EPSG:4326")
    if "EPSG" not in str(crs):
        crs = "EPSG:4326"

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


def clip_raster(input_path, output_path, geometries, src_crs="EPSG:4326"):
    """Clip raster using geometries list."""
    with rasterio.open(input_path) as src:
        # Reproject geometries if CRS differs
        if str(src.crs) != src_crs:
            reprojected_geoms = [
                transform_geom(src_crs, src.crs, geom) for geom in geometries
            ]
        else:
            reprojected_geoms = geometries

        # Clip raster
        out_image, out_transform = mask(src, reprojected_geoms, crop=True, nodata=-999)

        # Update profile
        out_meta = src.meta.copy()
        out_meta.update(
            {
                "driver": "GTiff",
                "height": out_image.shape[1],
                "width": out_image.shape[2],
                "transform": out_transform,
                "nodata": -999,
            }
        )

        # Save clipped result
        with rasterio.open(output_path, "w", **out_meta) as dest:
            dest.write(out_image)


def process_landsat_level2(folder_path, output_folder, geometries, geom_crs):
    # Create output folder
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Find band files
    files = os.listdir(folder_path)
    b4_path = [os.path.join(folder_path, f) for f in files if "SR_B4.TIF" in f][0]
    b5_path = [os.path.join(folder_path, f) for f in files if "SR_B5.TIF" in f][0]
    b6_path = [os.path.join(folder_path, f) for f in files if "SR_B6.TIF" in f][0]
    b10_path = [os.path.join(folder_path, f) for f in files if "ST_B10.TIF" in f][0]

    # Temporary paths before clipping
    temp_lst = f"{output_folder}/temp_LST.tif"
    temp_ndvi = f"{output_folder}/temp_NDVI.tif"
    temp_ndbi = f"{output_folder}/temp_NDBI.tif"

    # Process LST (Temperature)
    with rasterio.open(b10_path) as src:
        st_band = src.read(1).astype("float32")
        st_band[st_band == 0] = np.nan

        # Landsat Level-2 scale factor
        lst_celsius = (st_band * 0.00341802 + 149.0) - 273.15

        profile = src.profile
        profile.update(dtype=rasterio.float32, count=1, nodata=-999)
        with rasterio.open(temp_lst, "w", **profile) as dst:
            dst.write(lst_celsius, 1)

    # Process indices (NDVI and NDBI)
    with rasterio.open(b4_path) as red_f, rasterio.open(
        b5_path
    ) as nir_f, rasterio.open(b6_path) as swir1_f:

        red = red_f.read(1).astype("float32")
        nir = nir_f.read(1).astype("float32")
        swir1 = swir1_f.read(1).astype("float32")

        np.seterr(divide="ignore", invalid="ignore")

        # NDVI = (NIR - Red) / (NIR + Red)
        ndvi = (nir - red) / (nir + red)

        # NDBI = (SWIR1 - NIR) / (SWIR1 + NIR)
        ndbi = (swir1 - nir) / (swir1 + nir)

        with rasterio.open(temp_ndvi, "w", **profile) as dst:
            dst.write(ndvi, 1)

        with rasterio.open(temp_ndbi, "w", **profile) as dst:
            dst.write(ndbi, 1)

    # Clip all rasters to Jakarta boundary
    print(f"   Clipping to Jakarta boundary...")

    clip_raster(temp_lst, f"{output_folder}/LST_Jakarta.tif", geometries, geom_crs)
    clip_raster(temp_ndvi, f"{output_folder}/NDVI_Jakarta.tif", geometries, geom_crs)
    clip_raster(temp_ndbi, f"{output_folder}/NDBI_Jakarta.tif", geometries, geom_crs)

    # Remove temporary files
    os.remove(temp_lst)
    os.remove(temp_ndvi)
    os.remove(temp_ndbi)

    print(f"Done! Folder {folder_path} now has LST, NDVI, and NDBI (clipped).")


def process_dem(input_path, output_path, geometries, geom_crs):
    """Clip DEM file to Jakarta boundary."""
    print(f"\nProcessing DEM...")

    output_dir = os.path.dirname(output_path)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    clip_raster(input_path, output_path, geometries, geom_crs)
    print(f"DEM clipped and saved to {output_path}")


# Main execution
if __name__ == "__main__":
    years = ["2013", "2015", "2017", "2019", "2021", "2023"]

    print("=" * 50)
    print("LANDSAT LEVEL-2 PROCESSING + CLIPPING")
    print("=" * 50)

    # Load Jakarta boundary
    print(f"\nLoading Jakarta boundary from {JAKARTA_BOUNDARY}...")
    geometries, geom_crs = load_boundary_geojson(JAKARTA_BOUNDARY)
    print(f"   Boundary loaded! CRS: {geom_crs}, Features: {len(geometries)}")

    # Process LST, NDVI, NDBI per year
    for year in years:
        input_folder = f"raw_data/{year}"
        output_folder = f"processed_data/{year}"
        print(f"\nProcessing year {year}...")
        try:
            process_landsat_level2(input_folder, output_folder, geometries, geom_crs)
        except Exception as e:
            print(f"Error processing {year}: {e}")

    # Process DEM
    try:
        process_dem(
            input_path="raw_data/DEM_Jakarta.tif",
            output_path="processed_data/DEM_Jakarta.tif",
            geometries=geometries,
            geom_crs=geom_crs,
        )
    except Exception as e:
        print(f"Error processing DEM: {e}")

    print("\n" + "=" * 50)
    print("All processing complete!")
    print("=" * 50)
