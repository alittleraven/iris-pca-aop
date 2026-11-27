# Iris Dataset PCA Analysis & AOP Performance Monitoring

This repository contains a Python implementation of **Principal Component Analysis (PCA)** applied to the classic **Iris** dataset, integrated with an **Aspect-Oriented Programming (AOP)** layer to handle logging, execution timing, memory tracking, data validation, and exception handling without cluttering the core business logic.

---

## Project Overview

The project separates core data science operations from cross-cutting concerns using Python decorators:

* **Dataset Inspection & Preprocessing:** Loads the Iris dataset (150 samples, 4 numerical features, 3 target classes) and applies Z-score standardization (`StandardScaler`).
* **Dimensionality Reduction (PCA):** Projects the 4-dimensional feature space onto 2 principal components (`PC1` and `PC2`), retaining **95.81%** of the total variance.
* **Data Visualization:** Generates a 2D scatter plot (`iris_pca_sonuc.png`) illustrating class separability across the reduced components.
* **AOP Monitoring Layer:** Intercepts method calls to measure execution time (`ms`), track memory usage (`KB`), validate input arrays, log execution flow to both console and file (`uygulama.log`), and gracefully handle runtime exceptions.

---

## Project Structure

```text
iris-pca-aop/
├── aspects.py          # AOP decorators (logging, timing, memory, validation, error handling)
├── pca_processor.py    # Core Iris dataset loading, scaling, PCA transformation, and plotting
├── main.py             # Entry point running normal workflow and corrupted-data error test
├── requirements.txt    # Required Python dependencies
├── iris_pca_sonuc.png  # Generated 2D PCA scatter plot
├── uygulama.log        # Generated execution and error log file
└── README.md           # Project documentation
```

---

## AOP Architecture (`aspects.py`)

Cross-cutting concerns are modularized into reusable decorators:

1. **`@aspect_logger` (Before / After Advice):** Logs entry and exit timestamps for every decorated method to both the terminal and `uygulama.log`.
2. **`@aspect_performance` (Around Advice):** Uses `time.perf_counter()` and `tracemalloc` to measure exact execution duration in milliseconds (`ms`) and memory allocation in kilobytes (`KB`), storing results in a central `PerformanceTracker`.
3. **`@aspect_validate_data` (Before Advice):** Inspects `DataFrame` and `ndarray` inputs prior to execution to detect empty datasets, `NaN`/`Inf` values, or invalid negative measurements.
4. **`@aspect_error_handler` (After-Throwing Advice):** Catches exceptions raised during execution, logs detailed error traces, and prevents application crashes.

---

## Installation & Usage

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/alittleraven/iris-pca-aop.git](https://github.com/alittleraven/iris-pca-aop.git)
   cd iris-pca-aop
   ```

2. **Create and activate a virtual environment (optional):**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application:**
   ```bash
   python main.py
   ```

---

## Results & Benchmark Metrics

### PCA Variance Retention
* **PC1 Explained Variance:** 72.96%
* **PC2 Explained Variance:** 22.85%
* **Total Retained Variance:** 95.81%

### Sample AOP Performance Summary
During execution, `main.py` runs the complete PCA pipeline followed by a simulated corrupted dataset (`NaN` and negative values) to verify AOP validation and exception interception:

| Method Name | Duration (ms) | Memory Delta (KB) | Status |
| :--- | :---: | :---: | :---: |
| `load_and_inspect_data` | 4.388 | 79.68 | SUCCESS |
| `preprocess_data` | 3.647 | 82.83 | SUCCESS |
| `apply_pca` | 3.736 | 20.89 | SUCCESS |
| `visualize_results` | 1017.174 | 1870.16 | SUCCESS |
| `preprocess_data` *(Corrupted Input Test)* | 0.302 | 0.00 | CAUGHT ERROR |
````[cite: 10]

