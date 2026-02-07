# Results Directory

This directory contains output visualizations from the energy forecasting pipeline.

## Generated Plots

After running the case study notebook, this folder will contain:

- `data_exploration.png` - Energy consumption patterns and distributions
- `cyclical_encoding.png` - Visualization of temporal feature encoding
- `feature_importance.png` - Top features by XGBoost importance score
- `actual_vs_predicted.png` - Comparison of predictions vs ground truth
- `error_analysis.png` - Error distribution and temporal patterns

## Generating Results

Run the Jupyter notebook to generate all plots:

```bash
cd notebooks
jupyter notebook case_study.ipynb
```

Or run the main pipeline:

```bash
python main.py --generate-sample --horizon 24
```
