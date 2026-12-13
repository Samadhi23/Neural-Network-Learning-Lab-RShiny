# Neural Network Learning Lab — Interactive R Shiny Dashboard

**Course:** STA 3402 — Introduction to Neural Networks and Machine Learning  
**Institution:** Department of Physical Science, Faculty of Applied Sciences, Rajarata University of Sri Lanka  
**Author:** G. V. Samadhi (Index No: 5870 | Reg. No: ASP/2022/078)  

---

## 1. Project Overview
The **Neural Network Learning Lab** is an interactive R Shiny web application built to visualize and analyze how a feedforward neural network learns from industrial machine sensor readings (`temperature_c`, `vibration_mm_s`, and `pressure_kpa`) to predict two independent, non-mutually exclusive binary alerts:
* **`overheat_alert`** ($0$ or $1$)
* **`fault_alert`** ($0$ or $1$)

All forward propagation matrix operations, activation functions (`ReLU` and `Sigmoid`), binary cross-entropy loss calculations, and gradient descent updates are implemented explicitly in base R without black-box neural network wrappers.

---

## 2. Network Architecture & Data Pipeline
* **Network Topology (`3 → 5 → 4 → 2`):**
  * **Input Layer:** 3 standardized features (`temperature_c`, `vibration_mm_s`, `pressure_kpa`)
  * **Hidden Layer 1:** 5 neurons ($W^{(1)} \in \mathbb{R}^{3 \times 5}$, $b^{(1)} \in \mathbb{R}^5$, `ReLU` or `Sigmoid`)
  * **Hidden Layer 2:** 4 neurons ($W^{(2)} \in \mathbb{R}^{5 \times 4}$, $b^{(2)} \in \mathbb{R}^4$, `ReLU` or `Sigmoid`)
  * **Output Layer:** 2 independent `Sigmoid` neurons ($W^{(3)} \in \mathbb{R}^{4 \times 2}$, $b^{(3)} \in \mathbb{R}^2$)
* **Leakage-Free Preprocessing:**
  * Uses `sensor_dataset.csv` (180 synthetic records, zero missing values; `machine_id` excluded).
  * Partitioned reproducibly (`seed = 42`) into **70% Training (126 rows)**, **15% Validation (27 rows)**, and **15% Testing (27 rows)**.
  * Inputs are standardized via $z = (x - \mu_{\text{train}}) / \sigma_{\text{train}}$ using training-set statistics only, preventing data leakage across validation, test, and live prediction inputs.

---

## 3. Repository & Folder Structure

```text
├── app.R                              # Main R Shiny UI and Server application
├── neural_network.R                   # Base-R forward propagation, loss, and training functions
├── preprocessed_data.rds              # Pre-split and standardized dataset object (seed = 42)
├── sensor_dataset.csv                 # Raw synthetic industrial sensor dataset (180 records)
├── controlled_experiment_results.csv  # Exported comparison table from the Experiments tab
└── README.md                          # Project documentation and setup instructions
```

---

## 4. Installation & How to Run

### Prerequisites
Ensure **R ($\ge 4.1$)** and **RStudio** are installed, along with the required R packages:

```r
install.packages(c(
  "shiny",
  "shinydashboard",
  "dplyr",
  "ggplot2",
  "readr",
  "DT"
))
```

### Launching the Dashboard
1. Open the project folder in **RStudio** (ensure `app.R`, `neural_network.R`, `preprocessed_data.rds`, and `sensor_dataset.csv` are in the same working directory).
2. Open `app.R` and click **Run App** (or run `shiny::runApp()` in the R Console).
3. Click **Open in Browser** at the top of the RStudio viewer window for full screen layout and CSV file downloads.

---

## 5. Dashboard Features
1. **Overview:** Displays total machine counts, alert distributions (`No Alerts`, `Overheat Only`, `Fault Only`, `Both Alerts`), and the `70 / 15 / 15` split summary.
2. **Model Training:** Interactive sidebar controls for **Learning Rate** (`0.001`–`0.1`), **Training Epochs**, and **Activation Function** (`ReLU` vs. `Sigmoid`), plotting epoch-wise Training vs. Validation Binary Cross-Entropy loss.
3. **Performance:** Evaluates the trained network on the 27 held-out test records (`Accuracy`, `Precision`, `Recall`, `F1-Score`) at the `0.5` probability threshold.
4. **Live Prediction & Neuron Analysis:** Allows manual sensor entry (or dataset sample inspection such as `M001`) to inspect pre-activation ($Z$) and post-activation ($A$) values across every hidden and output neuron.
5. **Controlled Experiment Laboratory:** Executes 5 standardized experiments under identical splits and `seed = 42`, with a **Download Experiments CSV** button to export results.

---

## 6. Controlled Experiment Summary (`seed = 42`)

| Experiment Configuration | Activation | Learning Rate | Epochs | Training Loss | Validation Loss | Validation Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. LR = 0.001 (ReLU, 100 ep) | ReLU | 0.001 | 100 | 0.6845 | 0.7041 | 53.70% |
| 2. LR = 0.01 (ReLU, 100 ep) [Baseline] | ReLU | 0.010 | 100 | 0.6499 | 0.6586 | 62.96% |
| **3. LR = 0.1 (ReLU, 100 ep)** | **ReLU** | **0.100** | **100** | **0.5473** | **0.5639** | **74.07%** |
| 4. Sigmoid (LR 0.01, 100 ep) | Sigmoid | 0.010 | 100 | 0.6790 | 0.6675 | 59.26% |
| 5. Epochs = 300 (ReLU, LR 0.01) | ReLU | 0.010 | 300 | 0.6086 | 0.6118 | 62.96% |

---

## 7. Responsible Use & Academic Integrity
* **Synthetic Data Disclaimer:** `sensor_dataset.csv` consists of 180 synthetic classroom records created solely for educational experimentation. This model must not be deployed for real-world industrial safety or predictive maintenance decisions.
* **Academic Integrity:** Core neural network routines and experiments were implemented and verified directly in R for STA 3402 coursework.
