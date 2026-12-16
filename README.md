# Automated Semiconductor Wafer Defect Classification

A deep learning pipeline built with **PyTorch** to detect and classify spatial defect patterns on semiconductor wafer maps using the **WM-811K** dataset. This project aims to support automated yield monitoring and root-cause failure analysis in wafer fabrication.

## Overview & Motivation
In high-volume semiconductor manufacturing, identifying spatial defect patterns (such as *Edge-Ring*, *Scratch*, or *Donut*) is critical for diagnosing equipment malfunctions early and maximizing wafer yield. Unlike random single-die failures (`none`), systematic spatial patterns indicate specific process issues in lithography, plasma etching, or chemical mechanical planarization (CMP).

## Methodology
* **Dataset:** WM-811K (`LSWMD.pkl`), filtered for labeled wafer maps across 9 classes (`Center`, `Donut`, `Edge-Loc`, `Edge-Ring`, `Loc`, `Random`, `Scratch`, `Near-full`, and `none`).
* **Preprocessing:** 
  * Resized varying wafer dimensions to a uniform `64x64` grid using nearest-neighbor interpolation to preserve discrete die states (`0`: background, `1`: pass die, `2`: fail die).
  * Encoded each wafer map into 3 spatial channels and applied rotation/flip augmentations to address severe class imbalance.
* **Model Architecture:** Custom 4-block Convolutional Neural Network (`WaferNet`) with Batch Normalization, Dropout, and weighted Cross-Entropy Loss.

## Key Results
* **Overall Validation Accuracy:** ~98.5%
* **High-Precision Detection:** Achieved 99% recall on `Near-full` failures, 97% on normal wafers (`none`), and 79% on symmetrical process defects (`Donut` and `Edge-Ring`).
* *(Tip: Upload your 3 result images into a `results/` folder in GitHub and display them here!)*

## Future Improvements
* Implement **Grad-CAM** (Explainable AI) to highlight exact defective clusters for process engineers.
* Deploy an interactive **Streamlit** dashboard for real-time wafer map inference.
