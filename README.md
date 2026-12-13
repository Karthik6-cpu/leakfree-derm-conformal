# Leak-Free Dermoscopic Classification with Mondrian Conformal Prediction & Grad-CAM++

Official code and experimental results for our **ICCICT 2027** conference paper on trustworthy, leak-free skin lesion classification (HAM10000 & PAD-UFES-20).

## Key Contributions
- **Zero-Leakage Lesion-Grouped Splitting:** Uses `StratifiedGroupKFold` grouped by `lesion_id` (4-way `Train / Val / Cal_CP / Test` in v2; 3-way in v1) and audits the `40.60%` lesion-level leakage present in naive image-level random splits.
- **Lightweight Backbone Benchmark:** Compares `MobileNetV3-Large`, `EfficientNet-B0`, and `ConvNeXt-Tiny` with smoothed inverse-square-root class weighting and temperature scaling calibration.
- **Mondrian (Class-Conditional) Conformal Prediction:** Evaluates Marginal vs. Mondrian LAC and APS conformal prediction sets at $\alpha = 0.10$ (90% target coverage), rescuing minority-class coverage (`bcc`: 58.43% → 89.89%, `df`: 66.67% → 100.00%).
- **Grad-CAM++ Faithfulness & Visual Explanations:** Implements Equation-19 Grad-CAM++ and audits explanation faithfulness (Average Drop % and Increase in Confidence %) alongside conformal prediction sets.

## Repository Structure
```
├── train_conformal_extended.py   # Multi-seed (42, 101, 202), 4-way split, Eq.19 Grad-CAM++, PAD-UFES-20 OOD
├── train_conformal_baseline.py   # Single-seed (42) baseline pipeline
├── requirements.txt
└── results/
    ├── fig1_leakage_and_benchmark.png
    ├── fig2_confusion_matrix.png
    ├── fig3_conformal_coverage.png
    ├── fig4_gradcam_plusplus.png
    ├── paper_results_summary.txt
    ├── table1_dataset_distribution.csv
    ├── table2_benchmark_and_leakage.csv
    └── table3_conformal_coverage.csv
```

## Quick Start
```bash
pip install -r requirements.txt
python train_conformal_extended.py
```
*(Designed for Kaggle / local GPU environments with HAM10000 attached.)*
