import numpy as np
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import os

# Configuration
data_folder = "processed_data"
model_output_path = "results/UHI_Model_RF.pkl"
stats_output_path = (
    "results/yearly_stats.pkl"  # Save yearly statistics for inverse transform
)
MAX_SAMPLES_PER_YEAR = 100000


def clean_and_filter_logic(X, y):
    """
    Clean NaN values and remove unrealistic temperature values.
    For Jakarta, valid LST is typically between 20C and 50C.
    """
    mask_nan = ~(np.isnan(y) | np.isinf(y))
    for i in range(X.shape[1]):
        mask_nan &= ~(np.isnan(X[:, i]) | np.isinf(X[:, i]))

    y_temp = y.copy()
    y_temp[~mask_nan] = np.nan
    mask_logic = (y_temp > 20.0) & (y_temp < 50.0)
    final_mask = mask_nan & mask_logic

    return X[final_mask], y[final_mask]


def train_model():
    print("Training Random Forest Model (Temperature Anomaly Approach)...")
    print("=" * 60)

    X_train_list = []
    y_train_list = []
    yearly_stats = {}  # Store mean/std per year

    train_years = [2013, 2015, 2017, 2019, 2021]

    print("\nLoading and normalizing data per year:")
    for year in train_years:
        file_path = os.path.join(data_folder, f"dataset_{year}.npz")
        if os.path.exists(file_path):
            with np.load(file_path, mmap_mode="r") as data:
                X_raw = data["X"]
                y_raw = data["y"]

                X_clean, y_clean = clean_and_filter_logic(X_raw, y_raw)

                # Calculate yearly statistics BEFORE sampling
                year_mean = np.mean(y_clean)
                year_std = np.std(y_clean)
                yearly_stats[year] = {"mean": year_mean, "std": year_std}

                # Normalize to temperature anomalies (z-score)
                y_normalized = (y_clean - year_mean) / year_std

                # Random sampling
                if len(y_normalized) > MAX_SAMPLES_PER_YEAR:
                    np.random.seed(42 + year)
                    indices = np.random.choice(
                        len(y_normalized), MAX_SAMPLES_PER_YEAR, replace=False
                    )
                    X_year = X_clean[indices]
                    y_year = y_normalized[indices]
                else:
                    X_year = X_clean
                    y_year = y_normalized

                print(
                    f"  {year}: {len(y_year):,} samples | Mean: {year_mean:.1f}°C | Std: {year_std:.1f}°C"
                )

                X_train_list.append(X_year)
                y_train_list.append(y_year)

    X_train = np.vstack(X_train_list)
    y_train = np.concatenate(y_train_list)

    # Calculate global stats for prediction (average of all years)
    global_mean = np.mean([s["mean"] for s in yearly_stats.values()])
    global_std = np.mean([s["std"] for s in yearly_stats.values()])
    yearly_stats["global"] = {"mean": global_mean, "std": global_std}

    print(f"\nTotal Training Data: {X_train.shape[0]:,} pixels")
    print(f"Normalized Anomaly Range: {y_train.min():.2f} to {y_train.max():.2f} std")
    print(f"Global Reference: Mean={global_mean:.1f}°C, Std={global_std:.1f}°C")

    print("\nTraining Random Forest...")
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=14,
        verbose=1,
    )

    model.fit(X_train, y_train)
    print("Training complete!")

    # Feature importance
    print("\nFeature Importance:")
    feature_names = ["NDVI", "NDBI", "DEM", "Distance"]
    for i, imp in enumerate(model.feature_importances_):
        if i < len(feature_names):
            print(f"   {feature_names[i]}: {imp:.3f}")

    # Evaluation on 2023
    test_path = os.path.join(data_folder, "dataset_2023.npz")
    if os.path.exists(test_path):
        print("\nEvaluating on 2023 data...")
        with np.load(test_path, mmap_mode="r") as data_test:
            X_test, y_test_raw = clean_and_filter_logic(data_test["X"], data_test["y"])

            # Normalize 2023 test data
            test_mean = np.mean(y_test_raw)
            test_std = np.std(y_test_raw)
            y_test_norm = (y_test_raw - test_mean) / test_std
            yearly_stats[2023] = {"mean": test_mean, "std": test_std}

            print(f"  2023 Stats: Mean={test_mean:.1f}°C, Std={test_std:.1f}°C")

            # Sample 10% for faster evaluation
            np.random.seed(2023)
            idx = np.random.choice(
                len(y_test_norm), int(len(y_test_norm) * 0.1), replace=False
            )

            # Predict anomalies
            y_pred_norm = model.predict(X_test[idx])
            y_actual_norm = y_test_norm[idx]

            # Metrics on normalized (anomaly) scale
            rmse_norm = np.sqrt(mean_squared_error(y_actual_norm, y_pred_norm))
            r2 = r2_score(y_actual_norm, y_pred_norm)

            # Convert back to temperature for interpretable RMSE
            y_pred_temp = y_pred_norm * test_std + test_mean
            y_actual_temp = y_actual_norm * test_std + test_mean
            rmse_temp = np.sqrt(mean_squared_error(y_actual_temp, y_pred_temp))

            print("\n" + "=" * 40)
            print("EVALUATION RESULTS")
            print("=" * 40)
            print(f"R-Squared: {r2:.4f}")
            print(f"RMSE (normalized): {rmse_norm:.4f} std")
            print(f"RMSE (temperature): {rmse_temp:.2f}°C")
            print("=" * 40)

    # Save model and statistics
    if not os.path.exists("results"):
        os.makedirs("results")

    joblib.dump(model, model_output_path)
    joblib.dump(yearly_stats, stats_output_path)

    print(f"\nModel saved: {model_output_path}")
    print(f"Yearly stats saved: {stats_output_path}")


if __name__ == "__main__":
    train_model()
