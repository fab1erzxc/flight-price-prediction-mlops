# Flight Price Prediction - Final Report

## Cover Page

**Course Code:** AINE 204   
**Course Title:** Artificial Intelligence Tools  
**Project Title:** Flight Price Prediction using Machine Learning and AI-Assisted MLOps

**Author:** Makar Derkach   
**Institution:** Final International University  
**Lecturer Name** Asst. Prof. Dr. A Ahmed Hussai    
**Date:** May 14th 2026  

---

<!-- ## 1. Problem Statement

Predicting flight ticket prices is a critical challenge in the travel and hospitality industry. Airline pricing is influenced by multiple factors including airline carrier, flight class, departure time, number of stops, distance (duration), and the number of days remaining until departure. This project aims to build a machine learning pipeline that accurately predicts flight prices based on these features, while adhering to MLOps best practices for reproducibility, experiment tracking, and model deployment.

The dataset contains flight booking information with the following columns:
- `airline`: Carrier name (e.g., IndiGo, Air India, Jet Airways)
- `flight`: Flight number
- `source_city`: Departure city (e.g., Delhi, Mumbai, Bangalore)
- `departure_time`: Time of departure
- `stops`: Number of stops (0, 1, 2, or more)
- `arrival_time`: Time of arrival
- `destination_city`: Destination city (e.g., Bangalore, Hyderabad, Delhi)
- `class`: Travel class (Economy, Business, etc.)
- `duration`: Flight duration in hours
- `days_left`: Days between booking and departure
- `price`: Target variable — ticket price in Indian Rupees (₹)

--- -->

## Table of Contents

1.  **[1. Introduction](#1-introduction)**
    * [1.1 Problem Statement](#11-problem-statement)
    * [1.2 Objectives](#12-objectives)
2.  **[2. AI Tools Used](#2-ai-tools-used)**
    * [2.1 Data Science & Machine Learning](#21-data-science--machine-learning)
    * [2.2 Experiment Tracking & Model Management](#22-experiment-tracking--model-management)
    * [2.3 API & Deployment](#23-api--deployment)
    * [2.4 Version Control & MLOps](#24-version-control--mlops)
    * [2.5 Visualization](#25-visualization)
    * [2.6 AI-Assisted Development (Meta-MLOps)](#26-ai-assisted-development-meta-mlops)
3.  **[3. Methodology](#3-methodology)**
    * [3.1 Project Architecture](#31-project-architecture)
    * [3.2 Data Ingestion and Sampling](#32-data-ingestion-and-sampling)
    * [3.3 Exploratory Data Analysis (EDA)](#33-exploratory-data-analysis-eda)
    * [3.4 Feature Engineering](#34-feature-engineering)
    * [3.5 Model Training](#35-model-training)
    * [3.6 Best Model Selection](#36-best-model-selection)
    * [3.7 API Development](#37-api-development)
    * [3.8 Containerization](#38-containerization)
    * [3.9 Web User Interface](#39-web-user-interface)
4.  **[4. Output Evaluation](#4-output-evaluation)**
    * [4.1 Model Performance Summary](#41-model-performance-summary)
    * [4.2 Feature Importance Insights](#42-feature-importance-insights)
5.  **[5. Ethical Considerations](#5-ethical-considerations)**
    * [5.1 Fairness and Bias](#51-fairness-and-bias)
    * [5.2 Data Privacy](#52-data-privacy)
    * [5.3 Environmental Impact](#53-environmental-impact)
    * [5.4 Responsible AI](#54-responsible-ai)
    * [5.5 AI Agent Risks & Hallucinations](#55-ai-agent-risks--hallucinations)
6.  **[6. Limitations](#6-limitations)**
    * [6.1 Data Limitations](#61-data-limitations)
    * [6.2 Model Limitations](#62-model-limitations)
    * [6.3 MLOps Limitations](#63-mlops-limitations)
7.  **[7. Conclusion](#7-conclusion)**
8.  **[8. References](#8-references)**
9. **[9. Appendix](#9-appendix)**


## 1. Introduction

In the modern travel and hospitality industry, flight ticket pricing is a highly dynamic and complex process. For airlines, optimizing prices is crucial for revenue management, while for consumers, understanding price trends is essential for cost-effective travel planning. This project focuses on the development of a data-driven approach to estimate ticket costs by analyzing historical booking data and various flight attributes.

### 1.1 Problem Statement
Predicting flight ticket prices presents a significant challenge due to the high volatility of airline pricing models. Prices are influenced by a multitude of intersecting factors including the airline carrier, flight class, departure timing, number of stops, total duration, and the lead time between booking and departure.

The goal is to build a predictive model using a dataset that contains the following features:
- `airline`: Carrier name (e.g., IndiGo, Air India, Jet Airways)
- `flight`: Flight number
- `source_city`: Departure city (e.g., Delhi, Mumbai, Bangalore)
- `departure_time`: Time of departure
- `stops`: Number of stops (0, 1, 2, or more)
- `arrival_time`: Time of arrival
- `destination_city`: Destination city (e.g., Bangalore, Hyderabad, Delhi)
- `class`: Travel class (Economy, Business, etc.)
- `duration`: Flight duration in hours
- `days_left`: Days between booking and departure
- `price`: Target variable — ticket price in Indian Rupees (₹)

### 1.2 Objectives
The primary purpose of this project is to create a robust system for flight price estimation while maintaining high engineering standards. The key objectives are:
- `Pipeline Development`: Build an end-to-end machine learning pipeline for data processing, feature engineering, and model training.
- `Predictive Accuracy`: Develop and optimize regression models to provide precise price predictions.
- `MLOps Implementation`: Adhere to best practices for reproducibility, experiment tracking, and model deployment to ensure the project is scalable and maintainable.

---

## 2. AI Tools Used

### 2.1 Data Science & Machine Learning
| Tool | Version | Purpose |
|------|---------|---------|
| pandas | 2.3.3 | Data manipulation, preprocessing, EDA |
| numpy | 2.2.6 | Numerical computing, array operations |
| scikit-learn | 1.7.2 | Preprocessing (ColumnTransformer, StandardScaler), model training, evaluation |
| xgboost | 3.2.0 | Gradient boosting model (XGBRegressor) |

### 2.2 Experiment Tracking & Model Management
| Tool | Version | Purpose |
|------|---------|---------|
| MLflow | 3.11.1 | Experiment tracking, metric logging, model registry |

### 2.3 API & Deployment
| Tool | Version | Purpose |
|------|---------|---------|
| FastAPI | 0.136.1 | RESTful API development for model serving |
| uvicorn | 0.46.0 | ASGI server for FastAPI application |
| Docker | N/A | Containerization of the FastAPI application |

### 2.4 Version Control & MLOps
| Tool | Purpose |
|------|---------|
| Git | Source code and configuration version control |
| DVC (Data Version Control) 3.67.1 | Dataset versioning and tracking |
| Miniconda | Python environment management |

### 2.5 Visualization
| Tool | Purpose |
|------|---------|
| matplotlib 3.9+ | Static figure generation (EDA plots, feature importance) |
| seaborn | Statistical visualizations (box plots, histograms, KDE) |

### 2.6 AI-Assisted Development (Meta-MLOps)

A unique aspect of this project is the integration of an autonomous AI agent to assist with the execution of the MLOps pipeline. This "meta-level" application of AI tools demonstrates the potential of LLMs in accelerating software engineering and data science workflows.

| Tool / Hardware | Specification | Purpose |
| :--- | :--- | :--- |
| **LLM Model** | Qwen3.6-35b-a3b (Q4_K_M quantization) | Core reasoning engine for generating code, debugging, and writing documentation. |
| **Local Server** | LM Studio | Hosted the LLM locally, providing an OpenAI-compatible API endpoint. |
| **Agent Framework** | Cline (VSCode Extension) | Interacted with the local LLM to execute terminal commands, read/write files, and autonomously complete tasks defined in a structured `ToDo.md`. |
| **Hardware** | Lenovo LOQ (i5-13450HX, 32GB DDR5 RAM, RTX 4060 8GB VRAM) | Handled simultaneous execution of the 35B parameter LLM (primarily utilizing VRAM/RAM) and model training (CPU-bound) on the Windows OS. |

**Local LLM Hardware-Aware Optimization (LM Studio):**
To successfully run a heavy 35-billion parameter MoE (Mixture of Experts) model on consumer hardware with an 8GB VRAM bottleneck, strict memory management and hardware routing were required. The following advanced LM Studio configurations were applied to balance the load between the RTX 4060 GPU and the 32GB system RAM:

| Configuration Parameter | Value | Impact / Rationale |
| :--- | :--- | :--- |
| **Context Length** | 65,536 tokens | Maximized to process large project files and context history without losing memory stream. |
| **GPU Offload** | 40 layers | Pushed the maximum possible standard layers to the GPU to accelerate inference. |
| **CPU-Forced Expert Layers** | 30 layers | Offloaded the memory-intensive MoE expert layers to the system RAM to prevent GPU Out-of-Memory (OOM) crashes. |
| **Number of Experts** | 8 | Standard configuration for the Qwen MoE architecture. |
| **CPU Thread Pool Size** | 8 | Matched to the optimal physical/logical core count of the i5-13450HX for CPU-bound tensor operations. |
| **Evaluation Batch Size** | 4096 | Optimized for high-throughput prompt processing. |
| **Flash Attention** | Enabled | Significantly reduced memory footprint and increased generation speed during long context processing. |
| **K/V Cache Quantization** | Q8_0 | Compressed the Key/Value cache to 8-bit precision, saving vital VRAM with negligible accuracy loss. |

**Agent Strategy & Context Management:**
To manage the LLM's context window effectively and prevent memory degradation during long sessions, a "Task-Based Isolation" strategy was employed. The agent was guided by a strict set of rules defined in a `.clinerules` file and tracked progress via a `ToDo.md` file. This included an "Execution Log" for passing technical context (e.g., file paths, bug fixes) between isolated chat sessions.

---

## 3. Methodology

### 3.1 Project Architecture

```
ClineFinalProject/
├── data/
│   ├── raw/              # Raw dataset (flights.csv - 300,153 rows)
│   └── processed/        # Preprocessed data + pipeline artifact
├── src/
│   ├── data/             # Data ingestion scripts
│   ├── features/         # EDA and feature engineering
│   ├── models/           # Model training and evaluation
│   └── api/              # FastAPI application
├── reports/
│   └── figures/          # EDA and evaluation visualizations
├── mlruns/               # MLflow experiment artifacts (local)
├── DVC/                  # DVC configuration
├── Dockerfile            # Docker container definition
├── .dockerignore         # Docker exclusions
├── requirements.txt      # Python dependencies
├── .gitignore            # Git exclusions
├── ToDo.md               # Task tracking and execution log
└── .clinerules # Context and constraints for the autonomous AI agent 
```

### 3.2 Data Ingestion and Sampling

The original dataset (`flights.csv`) contains **300,153 rows × 12 columns** with no missing values. The full dataset was used for final model training to maximize predictive performance.

### 3.3 Exploratory Data Analysis (EDA)

Three key visualizations were generated in `reports/figures/`:

1. **Price Distribution** (`price_distribution.png`): Histogram with KDE showing right-skewed price distribution. Mean price: ₹20,876. Most tickets fall between ₹5,000–₹40,000.

2. **Price by Airline** (`price_by_airline.png`): Box plot comparing 6 airlines. Business class flights show significantly higher prices and variance.

3. **Price vs. Days Left** (`price_vs_days_left.png`): Scatter plot with log-scale y-axis and viridis colormap. Reveals a weak positive correlation — tickets booked further in advance tend to be slightly more expensive.

### 3.4 Feature Engineering

A `ColumnTransformer` pipeline was built in `src/features/build_features.py`:

| Column Type | Columns | Transformation |
|-------------|---------|----------------|
| Numerical (2) | `duration`, `days_left` | SimpleImputer(median) → StandardScaler |
| Categorical (7) | `airline`, `source_city`, `departure_time`, `stops`, `arrival_time`, `destination_city`, `class` | SimpleImputer(most_frequent) → OneHotEncoder(drop="first", sparse_output=False) |

**Output:** 5,000 rows × 37 features (2 numerical + 35 one-hot encoded) + `price` target. The preprocessing pipeline was pickled to `data/processed/preprocessing_pipeline.pkl` for use in the API.

### 3.5 Model Training

Four models were trained on an 80/20 train-test split (240,122 train / 60,031 test). All experiments were logged to MLflow experiment `flight_price_prediction`.

| Model | Key Hyperparameters | RMSE | MAE | R² |
|-------|---------------------|------|-----|-----|
| Linear Regression | Default | 6,761.71 | 4,553.29 | 0.9113 |
| **Random Forest** | n_estimators=100, max_depth=20 | **2,802.74** | **1,300.18** | **0.9848** |
| XGBoost | n_estimators=100, max_depth=6, lr=0.1 | 4,111.22 | 2,348.20 | 0.9672 |
| MLP | hidden_layer_sizes=(100,50), tol=1e-4 | 3,958.30 | 2,250.16 | 0.9696 |

### 3.6 Best Model Selection

The **RandomForestRegressor** was selected as the best model based on lowest RMSE (2,802.74) and highest R² (0.9848). Feature importance analysis revealed:

| Rank | Feature | Importance |
|------|---------|------------|
| 1 | `class_Economy` | 0.4529 |
| 2 | `class_Business` | 0.4352 |
| 3 | `duration` | 0.0550 |
| 4 | `days_left` | 0.0149 |

The travel class (Economy/Business) is the dominant predictor of flight price, followed by flight duration and booking timing.

### 3.7 API Development

A FastAPI application (`src/api/main.py`) was built with:

- **`POST /predict`**: Accepts JSON with 10 input fields, applies the preprocessing pipeline, runs inference with the Random Forest model, and returns the predicted price.
- **`GET /health`**: Returns service status, model name, and version.

Test result: Delhi → Bangalore, Economy class, 0 stops → **₹3,777.57**

### 3.8 Containerization

A multi-stage Dockerfile was created using `python:3.10-slim` base image:
- Exposes port 8000
- HEALTHCHECK on `/health` endpoint
- `.dockerignore` excludes data/raw/, .git, mlruns/, *.md files
- Image size: ~1.4 GB
- Successfully tested with `docker run` — both endpoints functional

### 3.9 Web User Interface

A modern dark-themed web UI was built as part of the FastAPI application to provide an intuitive interface for flight price prediction:

**Architecture:**
- Served via `GET /` endpoint in `src/api/main.py` using `HTMLResponse`
- Template located at `src/api/templates/index.html` — fully self-contained (no external JS frameworks)

**Input Fields (9 active user inputs):**
The `flight` number feature was intentionally hidden from the user interface and hardcoded as a stub ("ANY") in the frontend JS. This aligns with business logic: if a user knows the exact flight number, they already know the price. The "Stops" field was rebranded as "Flight Type" to serve as a user preference filter rather than a rigid constraint.

| # | Field | Type | Description |
|---|-------|------|-------------|
| 1 | `airline` | `<select>` | Carrier (IndiGo, Air India, Vistara, etc.) |
| 2 | `source_city` | `<select>` | Departure city |
| 3 | `destination_city` | `<select>` | Arrival city |
| 4 | `stops` | `<select>` | Flight Type preference (Direct, 1 Stop, etc.) |
| 5 | `departure_time` | `<select>` | Preferred departure time window |
| 6 | `arrival_time` | `<select>` | Preferred arrival time window |
| 7 | `class` | `<select>` | Cabin class (Economy, Business, First Class) |
| 8 | `duration` | `<input number>`| Estimated flight duration in hours |
| 9 | `days_left` | `<input number>`| Days until departure |

**Styling:**
- Gradient dark background with glassmorphism card effect
- Inter font from Google Fonts
- Hover/focus states on all interactive elements
- Responsive 2-column grid layout (stacks on mobile)

**JavaScript Functionality:**
- Vanilla `fetch()` POST to `/predict` endpoint
- INR currency formatting via `Intl.NumberFormat`
- Dynamic detail display (airline, class, duration breakdown)
- Loading spinner during inference
- Error handling with animated error cards

---

## 4. Output Evaluation

### 4.1 Model Performance Summary

The Random Forest model achieved **R² = 0.9848**, meaning it explains approximately **98.5% of the variance** in flight prices. This is an exceptional result for a regression task on real-world pricing data, representing a significant improvement from the 5,000-row sample (R² = 0.9527).

**Key Observations:**
- Tree-based models (specifically Random Forest) and Neural Networks (MLP) significantly outperformed Linear Regression, confirming the complex, non-linear relationships in pricing data.
- **Random Forest** emerged as the clear winner (R² = 0.9848), establishing a comfortable lead over XGBoost (R² = 0.9672). It was selected for the final deployment due to its exceptional accuracy.
- Interestingly, the **MLP (Neural Network)** (R² = 0.9696) performed highly competitively, slightly edging out XGBoost. This demonstrates that deep learning architectures can effectively capture tabular data patterns when provided with a sufficiently large dataset (unlike the previous 5,000-row sample, where the MLP struggled).

### 4.2 Feature Importance Insights

The top two features (`class_Economy` at 0.4529 and `class_Business` at 0.4352, combined importance **0.8881**) confirm that **travel class is the single most important determinant of flight price**. This aligns with industry knowledge: Business class tickets typically cost 2–5× more than Economy.

Other notable findings:
- **Duration** (0.0550): Longer flights cost more, as expected.
- **Days Left** (0.0149): Weak positive correlation — early bookings tend to be slightly pricier.
- **One-hot encoded city/airline features**: Each had minimal individual importance, but their combined effect captures route-specific pricing patterns.

---

## 5. Ethical Considerations

### 5.1 Fairness and Bias
- **Price Discrimination**: Flight pricing algorithms can inadvertently perpetuate or amplify price disparities between routes, airlines, or customer segments. It is important to ensure that pricing is not discriminatory based on protected attributes (e.g., geographic location correlated with socioeconomic status).
- **Transparency**: The API should provide clear pricing explanations to users. Feature importance analysis helps, but SHAP or LIME-based explanations would improve interpretability.

### 5.2 Data Privacy
- The dataset does not contain personally identifiable information (PII), which is positive. However, in production systems handling real user bookings, GDPR/CCPA compliance would be essential.

### 5.3 Environmental Impact
- Training multiple models and logging to MLflow consumes computational resources. In production, consider using more efficient model architectures and cloud-based spot instances to reduce carbon footprint.

### 5.4 Responsible AI
- The model's predictions should be used as **one input** to pricing decisions, not as the sole determinant. Human oversight is critical to account for market dynamics, competitive pressures, and special circumstances.

### 5.5 AI Agent Risks & Hallucinations
- **Code Hallucinations:** When utilizing local Large Language Models (LLMs) or AI coding agents for development assistance, there is a persistent risk of hallucinations. The AI may confidently fabricate non-existent library functions, suggest deprecated APIs, or generate illogical code structures.
- **Security Vulnerabilities:** Relying entirely on AI-generated outputs can inadvertently introduce security vulnerabilities, bugs, or unoptimized logic into the project's codebase.
- **Mitigation & Control:** To safely leverage AI agents, a strict Human-in-the-loop (HITL) review process is mandatory. Developers must rigorously review and validate all AI-generated code before integration. Furthermore, the AI agent's operational scope and behavior must be strictly managed and constrained using a .clinerules file to ensure alignment with the project's security protocols and coding standards.

---

## 6. Limitations

### 6.1 Data Limitations
- **Snapshot in Time**: Although the final model was trained on a robust 300,153-row dataset, it represents a specific snapshot of historical data. Airline pricing strategies evolve continuously, meaning the model would require periodic retraining on newer data to prevent concept drift.
- **Static Features**: The model uses only booking-time features. Real-world pricing also depends on dynamic factors like demand, seasonality, competitor pricing, and fuel costs — none of which are in this dataset.
- **Geographic Scope**: The dataset covers only domestic Indian flights. Model generalizability to international routes is untested.

### 6.2 Model Limitations
- **Interpretability**: While Random Forest provides feature importances, it is inherently less interpretable than linear models. For regulatory compliance, a more explainable model might be preferred.
- **No Confidence Intervals**: The current API returns point predictions only. Quantile regression or ensemble-based uncertainty estimates would be valuable for production.
- **No Temporal Modeling**: The `days_left` feature captures booking timing, but there is no explicit seasonality or trend modeling.

### 6.3 MLOps Limitations
- **Local MLflow**: Experiment tracking uses local `mlruns/` directory. A production system should use a remote MLflow server with a database backend (e.g., PostgreSQL).
- **No CI/CD Pipeline**: No automated testing, linting, or deployment pipeline was implemented.
- **DVC Remote**: Data is tracked with DVC but no remote storage (e.g., S3, GCS) was configured.

---

## 7. Conclusion

This project demonstrates a complete MLOps pipeline for flight price prediction, from data ingestion to model deployment:

1. **Data Pipeline**: Ingested and trained on the full 300,153-row dataset, preprocessed with sklearn's ColumnTransformer.
2. **Experimentation**: Trained and compared 4 models (Linear Regression, Random Forest, XGBoost, MLP) using MLflow for tracking.
3. **Model Selection**: Random Forest emerged as the best model (R² = 0.9848, RMSE = 2,802.74).
4. **Deployment**: Built a FastAPI REST endpoint and containerized it with Docker for scalable serving.
5. **Version Control**: Used Git for code and DVC for data, ensuring full reproducibility.
6. **AI-Assisted Engineering**: Successfully deployed a local autonomous LLM agent to write, execute, and debug the pipeline, demonstrating a modern Meta-MLOps workflow.

**Key Technical Takeaway**: Travel class (Economy/Business) is the dominant predictor of flight price, accounting for ~0.8881 (88.81%) of combined feature importance. This aligns with industry knowledge and validates the model's learned patterns. The significant improvement in R² (from 0.9527 to 0.9848) after training on the full 300,153-row dataset confirms that increased data volume substantially enhances predictive accuracy.

**Engineering & Meta-MLOps Reflection**: 
Beyond the technical success of the pricing model, this project served as a powerful case study in human-AI collaboration. By delegating the direct coding, debugging, and documentation tasks to a local LLM agent, my role shifted from a traditional developer to a technical supervisor and system architect. The AI agent proved highly capable of executing complex MLOps workflows—such as DVC tracking, MLflow logging, and Docker containerization—when guided by strict architectural rules (`.clinerules`) and structured task lists (`ToDo.md`). This paradigm significantly accelerated the development cycle and perfectly illustrates the core objective of the "Artificial Intelligence Tools" course: leveraging AI not just as an end product, but as a collaborative engineering partner.

**Future Work**:
- Add SHAP-based explainability to the API.
- Implement CI/CD with GitHub Actions.
- Deploy to cloud (AWS/GCP) with MLflow remote backend.
- Add A/B testing framework for model monitoring.
- Incorporate external features (seasonality, fuel prices, competitor data).

---

## 8. References

1. **Course Textbook:** Teoh, T. T., & Rong, Z. (2022). *Artificial intelligence with python* (pp. 3-328). New York: Springer.
2. **Course Textbook:** Mishra, P. (2022). *Practical explainable AI using python: Artificial intelligence model explanations using python-based libraries, extensions, and frameworks*. Apress.
3. **Dataset:** Flight Booking Data (Target: Price Prediction). Sourced for machine learning regression analysis. Available at: https://www.kaggle.com/datasets/shubhambathwal/flight-price-prediction
4. **MLflow Documentation:** MLflow Tracking and Model Registry. Available at: https://mlflow.org/docs/latest/index.html
5. **FastAPI Documentation:** FastAPI framework, high performance, easy to learn, fast to code, ready for production. Available at: https://fastapi.tiangolo.com/
6. **Cline:** Autonomous AI Software Engineer (VSCode Extension). Available at: https://github.com/cline/cline
7. **LM Studio:** Local LLM hosting and hardware optimization framework. Available at: https://lmstudio.ai/
8. **Qwen Models:** Alibaba Cloud Qwen3.6-35b Mixture of Experts (MoE) Architecture & Documentation.

---

## 9. Appendix

### Appendix A: Exploratory Data Analysis (EDA) Visualizations

**Appendix A.1: Flight Price Distribution**
*(Histogram and KDE showing the right-skewed distribution of the target variable `price` in INR)*

**Appendix A.2: Price Variance by Airline and Cabin Class**
*(Box plot illustrating the significant price difference between Economy and Business classes across carriers)*

**Appendix A.3: Ticket Price vs. Days Left to Departure**
*(Scatter plot with log-scale showing the correlation between booking lead time and price)*

---

### Appendix B: Meta-MLOps & AI Agent Artifacts

**Appendix B.1: AI Agent System Constraints (`.clinerules`)**
*(This file demonstrates the architectural rules, hardware constraints, and context provided to the local Qwen 35B model to ensure safe and reproducible execution.)*

**Appendix B.2: Agent Task Tracking & Execution Log (ToDo.md excerpt)**
*(An excerpt showing the step-by-step task isolation strategy and execution handoffs performed by the autonomous agent.)*

---
### Appendix C: Deployment & Infrastructure Configurations

**Appendix C.1: Multi-stage Dockerfile**
*(Configuration used to containerize the FastAPI application and machine learning pipeline.)*

**Appendix C.2: FastAPI Prediction Endpoint (src/api/main.py)**
*(Code snippet showcasing the REST API POST method, input validation, and inference routing.)*

---

### Appendix D: Machine Learning Pipeline

**Appendix D.1: Feature Engineering Pipeline (build_features.py)**
*(Implementation of the scikit-learn ColumnTransformer handling numerical imputation, scaling, and one-hot encoding.)*

### Appendix E: Infrastructure & Tooling Interfaces

**Appendix E.1: MLflow Experiment Tracking Dashboard**
*(Screenshot of the MLflow UI showing the registered runs for the flight_price_prediction experiment, comparing metrics like RMSE and R² across different models.)*
<!-- [Вставьте скриншот MLflow] -->

**Appendix E.2: LM Studio Local Server Configuration**
*(Interface showing the Qwen 35B model loaded locally, demonstrating RAM/VRAM resource allocation and the active local OpenAI-compatible server endpoint.)*
<!-- [Вставьте скриншот LM Studio] -->

**Appendix E.3: Cline AI Agent executing tasks in VSCode**
*(The autonomous agent interface within the IDE, illustrating how tasks from `ToDo.md` are interpreted and executed within the project workspace.)*
<!-- [Вставьте скриншот Cline] -->



---





*Report generated by autonomous MLOps agent for AINE 204 Final Project.*
*All code, experiments, and deployment artifacts are reproducible within this repository.*
