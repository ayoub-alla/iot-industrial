# Industrial IoT Predictive Maintenance: Supervised vs. Unsupervised Failure Detection

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-green.svg)](https://xgboost.readthedocs.io/)
[![Deep Learning](https://img.shields.io/badge/Autoencoder%20%2F%20MLP-PyTorch%20%2F%20Keras-red.svg)](#)

A comparative machine learning and deep learning study on early machine failure detection using highly imbalanced Industrial IoT (IIoT) sensor data (**AI4I 2020 Predictive Maintenance Dataset**). This repository accompanies the research paper:

> **A Comparative Study of Supervised and Unsupervised Machine Learning for Failure Detection on a Highly Imbalanced Industrial IoT Sensor Data**  
> *Ayoub Alla — Master IAA, Multidisciplinary Faculty of Ouarzazate* ([Read Full Paper PDF](paper/Comparative_Study_IIoT_Failure_Detection.pdf))

---

##  Problem & Motivation

In Industrial IoT environments, unexpected equipment breakdowns cause costly downtime and hardware damage. However, real-world sensor telemetry is severely imbalanced—machine failures represent only **~3.3%** of operating observations, rendering standard accuracy misleading.

This project systematically benchmarks **four supervised classifiers** against **three unsupervised anomaly detection methods** under strict leakage-free preprocessing to answer two practical questions:
1. How much predictive gain do labeled failure histories provide over unsupervised anomaly detectors?
2. Which model families offer the best trade-off between **minority-class recall, precision (false-alarm control), and cross-validation stability**?

---

##  Dataset & Leakage-Free Pipeline

* **Source:** [UCI AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) (`10,000` instances, `14` raw columns, `3.39%` positive failure class).
* **Leakage Prevention:**
  * Dropped non-predictive identifiers (`UID`, `Product ID`).
  * Dropped granular failure-mode flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) since they directly encode the target (`Machine failure`).
  * Performed an **80/20 stratified train/test split** (`8,000` train / `2,000` test) **prior** to scaling and oversampling.
* **Domain Feature Engineering (8 Final Input Features):**
  * **Thermal Gradient:** $T_{\text{diff}} = T_{\text{process}} - T_{\text{air}}$ (captures abnormal heat dissipation).
  * **Mechanical Power Proxy:** $P_{\text{power}} = N_{\text{speed}} \times \tau_{\text{torque}}$ (captures combined rotational load).
  * Retained raw physical sensor signals (`Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`) and encoded machine quality `Type`.
  * *Outlier Retention:* Extreme sensor values were preserved intentionally, as tail readings carry critical failure signals.
* **Imbalance & Scaling Strategy:**
  * Applied `StandardScaler` ($z = \frac{x - \mu}{\sigma}$).
  * **Supervised Track:** Applied **SVMSMOTE** exclusively on the training set (`8,000` $\rightarrow$ `15,458` balanced training samples) to generate synthetic failure examples near decision boundaries, keeping the `2,000`-sample test set untouched.
  * **Unsupervised Track:** Trained exclusively on normal operating states (`label = 0`) within the `8,000`-sample training split.

---

## Experimental Results

Models were tuned via `RandomizedSearchCV` optimizing for **F1-Score** and evaluated on the unseen `2,000`-sample test set using **F1-Score**, **Matthews Correlation Coefficient (MCC)**, **ROC-AUC**, **Recall**, and **Precision**.

### 1. Supervised Classification Performance (Test Set, $n = 2,000$)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | MCC | 5-Fold CV F1 (Mean ± Std) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **0.98** | **0.77** | 0.78 | **0.77** | 0.97 | **0.77** | **0.763 ± 0.017** |
| **XGBoost** | **0.98** | 0.70 | **0.84** | **0.77** | **0.98** | 0.76 | 0.750 ± 0.010 |
| **MLP Neural Network** | 0.97 | 0.59 | 0.78 | 0.67 | 0.97 | 0.66 | 0.656 ± 0.022 |
| **Logistic Regression** | 0.91 | 0.24 | 0.81 | 0.37 | 0.92 | 0.41 | 0.367 ± 0.003 |

### 2. Unsupervised Anomaly Detection Performance (Test Set, $n = 2,000$)

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **One-Class SVM** | 0.95 | **0.29** | **0.28** | **0.29** |
| **Autoencoder** | 0.94 | 0.19 | **0.28** | 0.23 |
| **Isolation Forest** | **0.96** | 0.25 | 0.16 | 0.20 |

---

## Key Findings

* **Tree Ensembles Dominate Tabular Sensor Data:** **Random Forest** and **XGBoost** tied for the top F1-Score (`0.77`) with low cross-validation variance (`±0.017` and `±0.010`). XGBoost achieved the highest failure recall (`0.84`, catching 57/68 failures), whereas Random Forest delivered the highest precision (`0.77`, limiting false alarms to 16/1,932 normal runs).
* **Supervised vs. Unsupervised Trade-off:** Unsupervised methods achieved `0.94–0.96` accuracy purely due to the 96.6% majority class, but struggled to separate subtle failure regimes (`F1 ≤ 0.29`). When historical failure labels exist, supervised learning with boundary oversampling (SVMSMOTE) is substantially more reliable; unsupervised Autoencoders and One-Class SVMs remain practical fallbacks for unlabeled greenfield machinery.
* **Physical Feature Importance:** Both Random Forest and XGBoost identified **`Torque [Nm]`**, **`Rotational speed [rpm]`**, and the engineered **`power`** feature as the strongest predictors of impending machine failure.

---



