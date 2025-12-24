# Urban Heat Island (UHI) Analysis - Mainland Jakarta

Analisis Urban Heat Island menggunakan Citra Landsat dan Machine Learning untuk memprediksi suhu permukaan (Land Surface Temperature) di Mainland Jakarta.

**Author:** Bryan Herdianto (2306210885)

---

## Overview

Project ini melakukan analisis fenomena Urban Heat Island (UHI) di Mainland Jakarta menggunakan:

- Data citra satelit Landsat Level-2 (2013-2023)
- Digital Elevation Model (DEM)
- Data jaringan jalan dari OpenStreetMap
- Machine Learning (Random Forest Regression) dengan **Z-Score Normalization**

Output utama:

- Peta LST (Land Surface Temperature) per tahun
- Peta indeks vegetasi (NDVI) dan bangunan (NDBI)
- Statistik dan peta hotspot UHI (dengan colormap untuk Google Earth Pro)
- Model prediksi suhu permukaan tahun 2030

---

## Key Features

### Mainland Jakarta Only

Boundary data hanya mencakup **daratan Jakarta** (5 Kota Administrasi), tidak termasuk Kepulauan Seribu yang berada di laut.

### Temperature Anomaly Normalization

Model menggunakan **Z-Score normalization** per tahun untuk mengatasi variasi kondisi pengambilan citra:

```txt
y_normalized = (LST - yearly_mean) / yearly_std
```

Ini meningkatkan akurasi prediksi karena model mempelajari pola relatif UHI, bukan suhu absolut.

### Google Earth Pro Compatible

Output raster memiliki **embedded colormap** untuk visualisasi langsung di Google Earth Pro:

- UHI Maps: Hijau (normal) / Merah (hotspot)
- LST Prediction: Gradien Biru → Cyan → Hijau → Kuning → Merah

---

## Project Structure

```txt
2306210885_TPUAS_Proyek/
├── raw_data/                    # Data mentah
│   ├── 2013/                    # Landsat bands per tahun
│   ├── 2015/
│   ├── 2017/
│   ├── 2019/
│   ├── 2021/
│   ├── 2023/
│   └── DEM_Jakarta.tif          # Digital Elevation Model
├── processed_data/              # Data hasil olahan
│   ├── batas_jakarta.geojson    # Batas administrasi (mainland only)
│   ├── jalan_jakarta.geojson    # Jaringan jalan
│   ├── {year}/                  # LST, NDVI, NDBI per tahun
│   ├── DEM_Jakarta_resampled.tif
│   ├── Distance_to_Road.tif
│   └── dataset_{year}.npz       # Dataset ML
├── results/                     # Output analisis
│   ├── UHI_Model_RF.pkl         # Model Random Forest
│   ├── yearly_stats.pkl         # Statistik normalisasi per tahun
│   ├── LST_Prediction_2030.tif  # Prediksi 2030 (float)
│   ├── LST_Prediction_2030_colored.tif  # Prediksi 2030 (colormap)
│   └── UHI_Analysis/            # Statistik dan peta hotspot
├── scripts/                     # Python scripts
│   ├── create_boundary_data.py  # Download batas Jakarta (mainland)
│   ├── create_road_data.py      # Download jaringan jalan
│   ├── create_distance_map.py   # Buat peta jarak ke jalan
│   ├── process_data.py          # Proses Landsat → LST, NDVI, NDBI
│   ├── resample_dem.py          # Resample DEM ke resolusi LST
│   ├── prepare_ml_data.py       # Siapkan dataset ML
│   ├── train_model.py           # Training model (z-score)
│   ├── analyze_hotspots.py      # Analisis hotspot (+ colormap)
│   └── predict_future.py        # Prediksi 2030 (+ colormap)
├── UHI_Analysis.ipynb           # Notebook lengkap
└── README.md
```

---

## Requirements

```txt
rasterio
numpy
pandas
geopandas
shapely
osmnx
scipy
scikit-learn
joblib
```

Install dengan:

```bash
pip install rasterio numpy pandas geopandas shapely osmnx scipy scikit-learn joblib
```

---

## Usage

### Option 1: Jupyter Notebook

Buka dan jalankan `UHI_Analysis.ipynb` secara berurutan.

### Option 2: Python Scripts

Jalankan scripts secara berurutan:

```bash
python scripts/create_boundary_data.py
python scripts/create_road_data.py
python scripts/process_data.py
python scripts/resample_dem.py
python scripts/create_distance_map.py
python scripts/prepare_ml_data.py
python scripts/train_model.py
python scripts/analyze_hotspots.py
python scripts/predict_future.py
```

---

## Data Requirements

### Landsat Level-2 Data

Untuk setiap tahun (2013, 2015, 2017, 2019, 2021, 2023), diperlukan file:

- `*_SR_B4.TIF` (Red band)
- `*_SR_B5.TIF` (NIR band)
- `*_SR_B6.TIF` (SWIR1 band)
- `*_ST_B10.TIF` (Thermal band)

Download dari: <https://earthexplorer.usgs.gov>

### DEM Data

File `DEM_Jakarta.tif` - Digital Elevation Model untuk area Jakarta.

Download dari: <https://earthexplorer.usgs.gov>

### Alternative Data Sources

Semua file yang diperlukan juga bisa didownload dari Google Drive: <https://drive.google.com/drive/folders/17QSurzSBsZBv71XlmO4vmo5rFhUm6GoT?usp=drive_link>

---

## Methodology

### Features Used

| Feature | Description |
| ------- | ----------- |
| NDVI | Normalized Difference Vegetation Index |
| NDBI | Normalized Difference Built-up Index |
| DEM | Elevation (meters) |
| Distance | Distance to nearest road (meters) |

### Model

- **Algorithm:** Random Forest Regressor
- **Normalization:** Z-Score per year (handles varying capture conditions)
- **Training Data:** 2013, 2015, 2017, 2019, 2021
- **Test Data:** 2023
- **Samples per year:** 100,000 (random sampling)

### Model Performance

| Metric | Value |
| ------ | ----- |
| R-Squared | 0.4871 |
| RMSE | 2.55°C |

> Note: R² ~0.5 is typical for LST prediction using NDVI/NDBI features in tropical urban areas.

### Feature Importance

| Feature | Importance |
| ------- | ---------- |
| NDBI | 0.395 |
| NDVI | 0.410 |
| DEM | 0.143 |
| Distance | 0.052 |

---

## Outputs

### Processed Data

- `LST_Jakarta.tif` - Land Surface Temperature (Celsius)
- `NDVI_Jakarta.tif` - Vegetation index (-1 to 1)
- `NDBI_Jakarta.tif` - Built-up index (-1 to 1)
- `DEM_Jakarta_resampled.tif` - Elevation matching LST dimensions
- `Distance_to_Road.tif` - Distance map in meters

### Results

- `UHI_Model_RF.pkl` - Trained Random Forest model
- `yearly_stats.pkl` - Mean/Std per year for denormalization
- `LST_Prediction_2030.tif` - Predicted temperature (float)
- `LST_Prediction_2030_colored.tif` - Colored version for Google Earth
- `UHI_Analysis/`
  - `UHI_Statistics.csv` - Summary statistics per year
  - `UHI_Map_{year}.tif` - Hotspot maps with colormap (Green/Red)
  - `UHI_Centroids.geojson` - Hotspot center points
  - `UHI_Trajectory.geojson` - Hotspot movement lines

---

## Viewing in Google Earth Pro

1. Open Google Earth Pro
2. File → Open → Select `*_colored.tif` or `UHI_Map_*.tif`
3. The colormap will display automatically:
   - **UHI Maps:** Green = Normal, Red = Hotspot
   - **LST Prediction:** Blue (cool) → Red (hot)
