# Multi-step Forecasting of Building Energy Loads

A machine learning pipeline for **24-hour horizon energy consumption forecasting** using XGBoost and Pandas. This project demonstrates advanced time-series feature engineering and predictive modeling for building energy management.

## 🎯 Project Overview

### The Gap
Most Building Management Systems (BMS) are **reactive**—they respond to current conditions rather than anticipating future needs. This leads to energy spikes and operational inefficiency.

This project implements a **predictive** approach using machine learning to forecast energy consumption 24 hours ahead, enabling proactive optimization of HVAC, lighting, and other building systems.

### Key Capabilities
- **Multi-step forecasting**: Predict energy loads for a full 24-hour horizon
- **Advanced feature engineering**: Temporal lags, cyclical encoding, rolling statistics
- **Robust preprocessing**: Handle sensor gaps with interpolation and outlier detection
- **Research-standard evaluation**: MAE, RMSE, MAPE metrics

## 📊 Project Structure

```
├── README.md                  # This file
├── requirements.txt           # Python dependencies
├── main.py                    # Pipeline entry point
├── src/
│   ├── data_loader.py         # Data ingestion
│   ├── preprocessing.py       # Cleaning & imputation
│   ├── feature_engineering.py # Temporal features
│   ├── model.py               # XGBoost forecaster
│   └── evaluation.py          # Metrics & visualization
├── notebooks/
│   └── case_study.ipynb       # Interactive walkthrough with visualizations
├── results/                   # Output plots and metrics
└── tests/
    └── test_pipeline.py       # Unit tests
```

## 🚀 Quick Start

### Prerequisites

On macOS, XGBoost requires OpenMP:
```bash
brew install libomp
```

### Installation

```bash
cd "Forecasting Building Energy Loads"
pip install -r requirements.txt
```

### Run with Sample Data

```bash
python main.py --generate-sample --horizon 24
```

### Run with Your Data

```bash
python main.py --data path/to/your/data.csv --horizon 24
```

### Interactive Case Study

Explore the Jupyter notebook for a step-by-step walkthrough with visualizations:
```bash
cd notebooks
jupyter notebook case_study.ipynb
```

## 🔧 Feature Engineering

### Temporal Lag Features
Captures autocorrelation by including previous values as features:
- **t-1 to t-24**: Previous 24 hours of energy readings

### Cyclical Encoding
Uses sine/cosine transforms to ensure temporal continuity:

**Hour of Day:**
$$\sin\left(\frac{2\pi \times hour}{24}\right), \quad \cos\left(\frac{2\pi \times hour}{24}\right)$$

**Day of Week:**
$$\sin\left(\frac{2\pi \times dow}{7}\right), \quad \cos\left(\frac{2\pi \times dow}{7}\right)$$

This encoding ensures the model understands that hour 23 is close to hour 0, and Sunday is close to Monday.

### Data Imputation

Sensor gaps are handled using:
- **Linear interpolation**: Best for short gaps (maintains trend)
- **Forward-fill**: Edge cases where interpolation fails
- **Outlier detection**: IQR-based filtering before imputation

## 📈 Evaluation Metrics

### Mean Absolute Error (MAE)
$$MAE = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|$$

Measures average magnitude of errors without considering direction.

### Root Mean Square Error (RMSE)
$$RMSE = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}$$

Penalizes large errors more heavily, useful for detecting outlier predictions.

### Mean Absolute Percentage Error (MAPE)
$$MAPE = \frac{100\%}{n} \sum_{i=1}^{n} \left| \frac{y_i - \hat{y}_i}{y_i} \right|$$

Scale-independent metric for comparing across different buildings.

## 🔬 Methodology

### Multi-step Forecasting Strategies

**Recursive Strategy** (default):
- Train one model to predict t+1
- Use predictions as inputs for subsequent steps
- More efficient, but errors can accumulate

**Direct Strategy**:
- Train 24 separate models (one per horizon step)
- Each model directly predicts its target step
- More robust but computationally intensive

### XGBoost Configuration

Default hyperparameters optimized for energy forecasting:
- `n_estimators`: 100
- `max_depth`: 6
- `learning_rate`: 0.1
- `subsample`: 0.8
- `colsample_bytree`: 0.8

## 📂 Data Sources

### Synthetic Data
The pipeline includes a synthetic data generator that mimics real building patterns:
- Daily cycles (higher consumption during working hours)
- Weekly patterns (lower on weekends)
- Seasonal HVAC variations

### Building Data Genome 2

This project is compatible with the [Building Data Genome 2 (BDG2)](https://github.com/buds-lab/building-data-genome-project-2) dataset—a comprehensive, open dataset containing:

- **3,053 buildings** from various locations worldwide
- **2 years** of hourly energy meter data
- Multiple meter types (electricity, gas, steam, water)

**Citation:**
> Miller, C., Kathirgamanathan, A., Picchetti, B. et al. The Building Data Genome Project 2, energy meter data from the ASHRAE Great Energy Predictor III competition. *Sci Data* 7, 368 (2020).

Download: [Kaggle](https://www.kaggle.com/datasets/claytonmiller/buildingdatagenomeproject2) | [GitHub](https://github.com/buds-lab/building-data-genome-project-2)

## 🔮 Research Extensions

This project provides a foundation for further research in intelligent built environments:

### Near-term Extensions
- **Weather Integration**: Incorporate outdoor temperature, humidity, and solar radiation as exogenous features to improve HVAC load prediction
- **Occupancy Modeling**: Add occupancy sensor data or calendar events (holidays, special events) for demand-driven forecasting
- **Multi-building Transfer Learning**: Train on data-rich buildings and transfer to buildings with limited historical data

### Advanced Research Directions
- **Deep Learning Comparison**: Benchmark against LSTM, Temporal Fusion Transformer, and N-BEATS architectures
- **Uncertainty Quantification**: Implement probabilistic forecasting using quantile regression or conformal prediction
- **Demand Response Optimization**: Couple forecasts with control algorithms for real-time energy optimization
- **Anomaly Detection**: Use prediction residuals for fault detection and diagnostics (FDD)
- **Digital Twin Integration**: Feed forecasts into building simulation models for what-if scenario analysis

## 🧪 Testing

```bash
python -m pytest tests/ -v
```

## 📚 References

1. Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *KDD '16*.
2. Miller, C., et al. (2020). The Building Data Genome Project 2. *Scientific Data*, 7, 368.
3. Hong, T., et al. (2016). Probabilistic energy forecasting: Global Energy Forecasting Competition 2014. *International Journal of Forecasting*, 32(3), 896-913.
4. Amasyali, K., & El-Gohary, N. M. (2018). A review of data-driven building energy consumption prediction studies. *Renewable and Sustainable Energy Reviews*, 81, 1192-1205.

## 📄 License

MIT License
