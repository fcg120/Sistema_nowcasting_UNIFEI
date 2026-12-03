# 🌧️ EEVEE & JOLTEON — Urban flood forecasting and monitoring system

> Product of a master's dissertation — Professional Master's in Water Engineering, UNIFEI
> Historical-learning + nowcasting system for urban flood warning.

This repository holds the source code of a **probabilistic forecasting and webGIS warning system for urban floods**, split into two complementary modules: one that **learns from the basin's history** (EEVEE) and one that **monitors in real time** using that learning (JOLTEON).

🇧🇷 Versão em português: [README.md](README.md)

---

## 🧭 Overview

```mermaid
flowchart TD
    subgraph EEVEE["🧠 EEVEE — Historical learning (run first / periodically)"]
        A[Historical rainfall series<br/>+ outlet discharge] --> B[Automatic choice of rainfall<br/>spatialisation method via LOOCV]
        B --> C[Physical engine SCS-CN +<br/>Muskingum-Cunge]
        C --> D[Observed vs. synthetic dataset<br/>+ HAND raster]
        D --> E[Random Forest risk model<br/>rigorous validation]
        E --> F[(modelo_rf_jolteon.pkl<br/>colunas_rf.pkl<br/>config_modelo_jolteon.json)]
    end

    subgraph JOLTEON["⚡ JOLTEON — Nowcasting (run in real time)"]
        G[Currently observed rainfall] --> H[SCS-CN hydrograph<br/>vs. synthetic TR-50 storm]
        H --> I[Muskingum-Cunge calibrated<br/>by DEAP Genetic Algorithm]
        I --> J[Spatial inference<br/>DEM + HAND + AI<br/>rising limb · peak · envelope]
        J --> K[Interactive WebGIS<br/>+ dashboard + shapefile]
    end

    F -.trained model .-> J

    style EEVEE fill:#e8f0fe,stroke:#4285f4
    style JOLTEON fill:#fef7e0,stroke:#f9ab00
```

**In one sentence:** EEVEE learns from the basin's history and calibrates the system; JOLTEON uses that learning to forecast, in real time, where and when the next flood may occur.

📖 Step-by-step methodology (formulas, glossary, rationale): **[docs/METODOLOGIA.md](docs/METODOLOGIA.md)** (Portuguese).

---

## 📦 The two modules

### 1. `eevee_rev_10.py` — EEVEE

**E**xtrator de **E**ventos e **V**ariáveis de **E**scoamento **E**xtremo (Extreme Runoff Events and Variables Extractor)

1. Reads, cleans and inventories rain-gauge and outlet stream-gauge data.
2. Compares rainfall spatialisation methods by **leave-one-station-out cross-validation (LOOCV)** and picks the lowest-error one (Fig. 5).
3. Runs the **physical engine** — SCS-CN (synthetic unit hydrograph + slow recession) with **Muskingum-Cunge** routing, including CN sensitivity analysis (Figs. 6–7).
4. Integrates the **HAND** raster and builds the **observed vs. synthetic** occurrence dataset.
5. Trains a **Random Forest** flood-risk classifier (dry / historical / severe) with **rigorous validation**: OOB, event-grouped CV, temporal hold-out (2024–2025) and ablation against baselines.
6. Produces diagnostics: confusion matrices, Precision–Recall curves, threshold sensitivity, reliability (calibration) curve and feature importance (Gini vs. permutation) — Figs. 8–9.
7. Exports artefacts for JOLTEON and a final metrics report.

➡️ **Main output:** `modelo_rf_jolteon.pkl`, `colunas_rf.pkl`, `config_modelo_jolteon.json`, plus 400-DPI figures and `.csv` / `.tex` tables in `FIGURAS_TABELAS_ARTIGO/`.

### 2. `J0LT30N_REV16.py` — JOLTEON

**J**oint **O**bservational **T**ool for **E**xtreme **O**verland **N**owcasting **S**ystem

1. Loads the model, columns and configuration produced by EEVEE.
2. Builds the observed-rainfall hydrograph (SCS-CN) and compares it with a **TR-50 synthetic reference storm**.
3. Calibrates with a **Genetic Algorithm (DEAP)** and routes the flood wave section by section (Muskingum-Cunge), for both real and synthetic rainfall.
4. Builds the topographic grid (DEM + HAND + threshold).
5. Runs **dynamic AI inference** for three cuts: rising limb, peak arrival and full-basin envelope.
6. Generates **2 WebGIS tabs (Folium)** and **Plotly** charts (hydrology + Muskingum).
7. Prints a **telemetry dashboard** and exports the flood-mesh **shapefile**.

➡️ **Main output:** interactive WebGIS maps, hydrographs, `malha_inundacao_JOLTEON.shp` and a decision dashboard.

---

## 🗂️ Repository structure

```
.
├── eevee_rev_10.py         # Module 1 — historical learning and calibration
├── J0LT30N_REV16.py        # Module 2 — operational nowcasting
├── requirements.txt
├── LICENSE                 # Proprietary license (all rights reserved)
├── artigos/                # Dissertation and associated papers
├── antigos/                   # Old code and files, reference only
├── docs/METODOLOGIA.md
├── dados/                  # Not versioned — see dados/README.md
├── README.md               # Portuguese
└── README_EN.md            # This file
```

## ⚙️ How to run

```bash
git clone https://github.com/fcg120/Sistema_nowcasting_UNIFEI.git
cd Sistema_nowcasting_UNIFEI
python -m venv .venv && source .venv/bin/activate   # (Windows: .venv\Scripts\activate)
pip install -r requirements.txt
```

Set up the `dados/` folder as described in **[dados/README.md](dados/README.md)**. Paths inside the scripts are relative to it; to use another location, set the `NOWCASTING_DADOS_DIR` environment variable.

```bash
python eevee_rev_10.py      # 1) calibrate and train
python J0LT30N_REV16.py     # 2) nowcasting
```

## 🧠 Academic context

Developed as a product of a master's dissertation (Professional Master's in Water Engineering — UNIFEI), applied to an urban-basin case study. Input data (rainfall, streamflow and geospatial layers) are not included, being specific to the case study.

> ⚠️ **Warning:** research prototype. Must not be used as the sole basis for life-safety, evacuation or civil-defense decisions.

## 🧪 Acknowledgements

Supported by CAPES (Coordenação de Aperfeiçoamento de Pessoal de Nível Superior – Brasil) through the Graduate Program in Water Resources, and by CNPq through projects CNPq 307637/2012-3 (Research Productivity) and CNPq/MCTI/FNDCT No. 59/2022 – Benefits of implementing compensatory techniques to mitigate problems caused by climate change through the management of qualitative and quantitative aspects of urban drainage in Curitiba, Paraná, Brazil.

## 📄 License

**Proprietary — all rights reserved** (see [LICENSE](LICENSE)).

The code is available for **reading and academic evaluation only** (examination committees and peer review). Copying, modification, redistribution and commercial or operational use are **not permitted** without prior written permission from the copyright holders.

Please cite:

GONÇALVES, Franz Costa; DE MACEDO, Marina Batalini; FAVA, Maria Clara. Aplicação híbrida de método físico e Machine Learning para o mapeamento de inundações e desastres hidrológicos. 2026. 114f. Dissertação (Mestrado Profissional em Engenharia Hídrica) - Universidade Federal de Itajubá, Itajubá, 2026.

All rights reserved - MPEH/UNIFEI.
