# Saura 🌌
### Native Apple Silicon Data Science & AI Workbench for macOS

<p align="center">
  <img src="media/branding/app_icon.png" width="160" height="160" alt="Saura Logo" style="border-radius: 32px; box-shadow: 0 8px 24px rgba(0,0,0,0.25);" />
</p>

<p align="center">
  <a href="https://github.com/Nodibell/Saura-App/releases"><img src="https://img.shields.io/github/v/release/Nodibell/Saura-App?include_prereleases&style=for-the-badge&color=blue&logo=apple&logoColor=white" alt="Latest Release" /></a>
  <img src="https://img.shields.io/badge/Platform-macOS%2027.0%2B-000000?style=for-the-badge&logo=apple&logoColor=white" alt="macOS 27.0+" />
  <img src="https://img.shields.io/badge/Architecture-Apple%20Silicon%20(arm64)-FF3B30?style=for-the-badge&logo=apple" alt="Apple Silicon" />
  <img src="https://img.shields.io/badge/Language-Swift%206.4%20%2B%20SwiftSci%203.15.0-FA7343?style=for-the-badge&logo=swift&logoColor=white" alt="Swift 6.4" />
  <a href="WALKTHROUGH.md"><img src="https://img.shields.io/badge/Walkthrough-User%20Guide-success?style=for-the-badge&logo=bookstack&logoColor=white" alt="Walkthrough Guide" /></a>
  <a href="https://github.com/Nodibell/Saura"><img src="https://img.shields.io/badge/Source%20Code-Nodibell%2FSaura-24292e?style=for-the-badge&logo=github" alt="Source Code" /></a>
</p>

---

## ⚡️ Overview

**Saura** is an in-process, hardware-accelerated Data Science, AutoML, and AI Analytics desktop workbench built from the ground up for macOS and Apple Silicon. 

Unlike traditional data science workflows reliant on heavy Python runtimes, Conda environments, and external server daemons, Saura operates as a **100% native macOS binary**. Powered by **Swift 6.4** and **SwiftSci 3.15.0**, it leverages Apple Silicon's unified memory architecture, Accelerate vDSP vector instructions, and MLX GPU acceleration for sub-millisecond computations with a near-zero memory footprint.

---

## 📥 Download & Installation

### Option 1: Direct DMG Download (Recommended)
1. Download the latest release: **[Saura-1.3.15-arm64.dmg](https://github.com/Nodibell/Saura-App/releases/download/v1.3.15/Saura-1.3.15-arm64.dmg)** (or browse all versions in [GitHub Releases](https://github.com/Nodibell/Saura-App/releases))
2. Open the `.dmg` file.
3. Drag **Saura.app** into your `/Applications` folder.
4. Launch Saura from Launchpad or Spotlight.

> [!NOTE]  
> If prompted by macOS Gatekeeper on first launch, right-click (or Control-click) `Saura.app` in Finder and select **Open**.

### Option 2: Build from Source
Source code is maintained in the dedicated code repository: [Nodibell/Saura](https://github.com/Nodibell/Saura).

---

## 🚀 Key Features

### 📊 1. Universal Zero-Copy Ingestion
- **Tabular & Columnar**: Streaming CSV/TSV, JSON, and Apache Parquet (Snappy decompression & dictionary unpacking).
- **Relational Databases**: Direct native SQLite, PostgreSQL, and MySQL database ingestion with automatic table and schema discovery.
- **Tensors & Images**: Native zero-dependency NPY/NPZ multi-array archives parser with image dimension inference.
- **Hub Streams & Cache Governance**: Ingest datasets on-the-fly directly from Hugging Face Hub and Kaggle datasets with isolated dataset cache management (`Settings → Cache Cleaner`) and preserved remote dataset source URLs in History and Summary.

### 📈 2. Time Series Forecasting & Explorer
- **Algorithms**: Accelerated `AutoARIMA`, `SARIMA`, `Holt-Winters` Exponential Smoothing, GARCH volatility, and Kalman Filtering.
- **Interactive Time Series Explorer**: Three dedicated viewing modes — **Actual vs Forecast**, **Compare Models**, and **Diagnostics / Residuals** — featuring discrete UTC observation snapping, evaluation-region filtering (`train`, `holdout`, `future`), and calendar-aware horizon forecasting.
- **S-ESD Anomaly Alerts & Bands**: 95% forecast prediction intervals paired with Seasonal Extreme Studentized Deviate (MAD-scaled) outlier detection directly on interactive timeline charts.

### 🤖 3. Native Machine Learning & AutoML
- **Models**: Gradient Boosted Decision Trees (GBDT), Random Forest, Logistic & Linear Regression, Multi-Layer Perceptron (MLP).
- **Quantile Loss**: Distribution-free asymmetric prediction bounds ($p_{10}, p_{90}$) built directly into tree ensembles.
- **AutoML**: Automated cross-validation with K-Fold and Stratified K-Fold hyperparameter grid search.
- **One-Click Export**: Export trained ensembles directly to Apple Core ML (`.mlpackage`) or ONNX formats.

### 🔍 4. Explainable AI (XAI) & Manifold Projections
- **SHAP**: Exact polynomial path-dependent TreeSHAP for forests of any width and parallelized KernelSHAP with interactive Beeswarm plots.
- **PDP**: Partial Dependence Plots for multi-feature non-linear interaction discovery.
- **t-SNE Projections**: 2D non-linear manifold dimensionality reduction (SwiftCluster) with interactive Perplexity tuning, quartile binning, and sample drill-down inspection.

### 👁 5. Computer Vision & Native YOLOv8 Training (`SwiftVision`)
- **Native MLX YOLOv8 Training**: Train custom-class YOLOv8 object detectors and image classifiers (sizes `n`, `s`, `m`, `l`, `x`) directly on Apple Silicon with live batch progress, throughput monitoring, and bounded MLX cache governance.
- **Checkpoints & Partial Recovery**: Automatic `best`, `last`, and periodic `epoch_N.safetensors` run checkpoints with one-click checkpoint switching and best-epoch recovery on cancellation.
- **Zero-Python Export & Auto-Reload**: Export to Core ML (`.mlmodel`), ONNX (opset 13), and SafeTensors, reload checkpoints automatically with restored architecture/classes/image size, and run single-image or batch inference in **Predict**.

### 🛡️ 6. Rigorous Data Quality & Drift Guardrails
- **Data Drift**: Real-time 1D Earth Mover's Distance (Wasserstein) and Population Stability Index (PSI) to detect train-test covariate shift.
- **Target Leakage Sentry**: Automated identification of proxy features ($|r| \ge 0.999$, Rank $|\rho| \ge 0.999$), duplicate target vectors, and sequential ID leakage.
- **NLP Text Profiler**: 20 document-level lexical metrics (Shannon entropy, Type-Token Ratio TTR, Hapax Legomena, stopword pruning).

### 🧠 7. Local Autonomous AI Analyst
- **Native Apple Silicon MLX Engine**: In-process local 4-bit LLM execution via `SwiftLLM` & `SwiftAgent`, supporting **Llama 3.2 1B**, **Gemma 3 (270M / 1B)**, **Gemma 4 E2B**, and **Mistral 7B v0.3** with stepped KV-cache allocation, memory-mapped SafeTensors loading, and optional reproducible seeded sampling.
- **Grounded ReAct & Direct Routing**: Combines grounded `DatasetProfile` / `DataFrameQuery` ReAct tool calling with fast direct streaming routes for EDA summaries and chart insights (`SwiftNativeAnalyst`).
- **External Local Runtimes**: Seamless support for local **Ollama** and **LM Studio** servers for natural language querying and interactive diagnostics.

---

## 📸 Interface Preview

<p align="center">
  <img src="media/screenshots/02_summary_dashboard_models.png" width="92%" alt="Saura Summary Dashboard & Model Inspector" style="border-radius: 12px; box-shadow: 0 10px 30px rgba(0,0,0,0.3);" />
  <br/>
  <em>AutoML Model Leaderboard, Model Inspector, Real-time Validation Metrics & Ollama AI Analyst</em>
</p>

<br/>

| 📊 Data Ingestion & Pre-flight Schema | 📈 Model Quality & Partial Dependence (ICE) |
| :---: | :---: |
| <img src="media/screenshots/01_data_preview_and_setup.png" width="100%" alt="Data Preview & Schema Checklist" /> | <img src="media/screenshots/03_charts_distribution.png" width="100%" alt="Charts & Explainability" /> |
| *Streaming dataset preview, schema verification & column stats* | *PDP & ICE curves, SwiftExplain feature importance* |

| 🌌 t-SNE 2D Manifold Projection | 🔥 Pearson Feature Correlation Matrix |
| :---: | :---: |
| <img src="media/screenshots/03b_tsne_manifold_projection.png" width="100%" alt="t-SNE 2D Manifold Projection" /> | <img src="media/screenshots/04_correlation_matrix.png" width="100%" alt="Correlation Matrix & Top Correlations" /> |
| *Interactive perplexity tuning, pinned class coloring & drill-down* | *Interactive correlation heatmap & top ranked feature pairs* |

| 📑 High-Performance Data Inspector | 🧹 Data Cleaning & Time-Travel Lineage |
| :---: | :---: |
| <img src="media/screenshots/05_data_inspector.png" width="100%" alt="Data Inspector Table" /> | <img src="media/screenshots/06_data_cleaning_and_lineage.png" width="100%" alt="Data Cleaning & Lineage" /> |
| *Virtual scrolling table supporting massive datasets* | *Missing value imputation, outlier pruning & version audit* |

| 🔮 Interactive What-If Predictions | 🤖 Autonomous ReAct AI Analyst Copilot |
| :---: | :---: |
| <img src="media/screenshots/07_what_if_predictions.png" width="100%" alt="What-If Predictions & Feature Sliders" /> | <img src="media/screenshots/08_ai_analyst_copilot.png" width="100%" alt="Local AI Analyst & Multi-Agent Copilot" /> |
| *Real-time inference sliders & counterfactual scenario simulator* | *Local multi-agent copilot powered by Ollama / LM Studio* |

---

## 💻 System Requirements

- **Operating System**: macOS 27.0+
- **Architecture**: Apple Silicon (M1 / M2 / M3 / M4 family, Pro, Max, Ultra)
- **Memory**: 8 GB unified memory minimum (16 GB+ recommended for heavy 100k+ row datasets or local LLM execution)

---

## 🎓 Academic & Research Context

Saura was designed and engineered as part of research within the **Department of Automation and Intelligent Information Technologies (AIIT)** at **Vinnytsia National Technical University (VNTU)**:

- **Specialty**: 126 «Information Systems and Technologies»
- **Author**: Oleksii Chumak
- **Core Engine**: [SwiftSci](https://github.com/Nodibell/SwiftSci) (v3.15.0)

---

## 📜 License

Distributed under the **MIT License**. See `LICENSE` for details.
