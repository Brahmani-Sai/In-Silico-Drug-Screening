# 🧬 In-Silico Drug Screening via Graph Neural Networks

An AI-powered molecular screening and therapeutic suitability prediction framework using Classical Graph Neural Networks and Hybrid Quantum-Classical Graph Neural Networks.

<p align="center">
  <a href="https://in-silico-drug-screening-gskrazrreyf73nc7gakzhp.streamlit.app/">
    <img src="https://img.shields.io/badge/Live%20Demo-Streamlit-red?style=for-the-badge&logo=streamlit" />
  </a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python" />
  <img src="https://img.shields.io/badge/Deep%20Learning-PyTorch-orange?style=for-the-badge&logo=pytorch" />
  <img src="https://img.shields.io/badge/Quantum%20ML-PennyLane-purple?style=for-the-badge" />
</p>

---

## Project Overview

Drug discovery is a complex and time-consuming process that requires extensive laboratory experiments to identify promising drug candidates. Computational drug screening provides an alternative approach by using machine learning and artificial intelligence to analyze molecular structures and predict their properties.

This project presents an in-silico drug screening framework that combines classical graph learning architectures with hybrid quantum-classical learning to investigate molecular property prediction and therapeutic suitability.

Molecules are represented as graphs, where:
- Atoms are represented as nodes.
- Chemical bonds are represented as edges.
- Molecular features are extracted for graph-based learning.

The project compares four model architectures:

1. Classical Graph Neural Network (GNN)
2. Graph Convolutional Network (GCN)
3. Graph Attention Network (GAT)
4. Hybrid Quantum-Classical GNN

## Live Application

Explore the deployed Streamlit application:

**[Launch In-Silico Drug Screening Application](https://in-silico-drug-screening-gskrazrreyf73nc7gakzhp.streamlit.app/)**

The application provides an interactive interface for:
- Selecting drug candidates from available presets.
- Searching for drugs using PubChem.
- Entering molecular SMILES strings.
- Selecting a target medicine or disease.
- Running virtual molecular screening.
- Comparing predictions from multiple GNN architectures.
- Visualizing solubility and safety-related scores.
- Viewing the final therapeutic suitability assessment.

## Key Features

- **Molecular Graph Construction:** Converts molecular SMILES strings into graph representations.
- **Multiple GNN Architectures:** Compares Classical GNN, GCN, GAT, and Quantum-Enhanced GNN.
- **Quantum Computing Integration:** Incorporates a parameterized quantum circuit into the graph-learning pipeline.
- **Drug Search:** Supports drug lookup using PubChem.
- **Virtual Screening:** Evaluates drug candidates against selected target medical applications.
- **Model Comparison:** Compares predictions across different graph-learning architectures.
- **Interactive Visualizations:** Displays analytical charts and model performance comparisons.
- **Streamlit Deployment:** Provides an accessible web interface for demonstrating the workflow.

## Model Architectures

### Classical Graph Neural Network (GNN)

Uses message passing and neighbourhood aggregation to learn molecular representations from graph structures.

### Graph Convolutional Network (GCN)

Applies graph convolution operations to aggregate information from neighbouring atoms and generate molecular representations.

### Graph Attention Network (GAT)

Uses attention coefficients to assign different importance to neighbouring atoms during graph representation learning.

### Hybrid Quantum-Classical GNN

Integrates classical graph processing with a parameterized quantum circuit.

The research architecture includes:
- Two graph convolution layers (2 → 16 → 2).
- Global mean pooling.
- Two-qubit quantum circuit.
- Angle embedding.
- Trainable strongly entangling layers.
- Pauli-Z expectation measurements.
- Classical linear prediction layer.

## Methodology

The proposed framework follows these stages:

1. **Molecular Input:** Obtain molecular structures using SMILES representations.
2. **Graph Construction:** Convert molecules into graph representations using RDKit.
3. **Feature Extraction:** Extract atomic number and atom degree as node features.
4. **Dataset Preparation:** Prepare molecular data for model training and evaluation.
5. **Model Processing:** Process molecular graphs using classical and hybrid graph-learning architectures.
6. **Prediction:** Generate molecular property predictions.
7. **Evaluation:** Compare models using appropriate performance metrics.
8. **Visualization:** Display predictions and comparative analytical results through the Streamlit application.

## System Architecture

The framework processes molecular structures through graph construction, feature extraction, graph learning, prediction, and model evaluation.

### Overall Workflow
![Overall System Architecture](assets/architecture.png)

*Figure: Overall architecture of the molecular graph-based screening framework.*


## Dataset

The research study uses the **Delaney Solubility (ESOL) Dataset**.

| Parameter | Description |
|---|---|
| Dataset | Delaney Solubility Dataset |
| Total molecules | 1,144 |
| Input representation | SMILES |
| Target property | Log-solubility (logS) |
| Node features | Atomic number and atom degree |
| Graph representation | Atoms as nodes and bonds as edges |
| Training split | 80% |
| Testing split | 20% |

The research paper also describes a binary label derived from a solubility threshold of -5.0. This is a solubility-derived proxy and is not an independently measured toxicity label.

## Experimental Results

The research paper reports the following preliminary comparison:

| Model | Accuracy (%) | MSE | RMSE | MAE |
|---|---:|---:|---:|---:|
| Classical GNN | 89.08 | 3.1239 | 1.7674 | 1.3859 |
| Quantum-Enhanced GNN | 96.50 | 2.8657 | 1.5607 | 1.2349 |
| GAT | 89.08 | 2.8733 | 1.6951 | 1.3493 |
| GCN | 89.08 | 3.2242 | 1.7956 | 1.4128 |

**Note:** These are preliminary reported research values. The research paper identifies a post-evaluation adjustment in the quantum-model metrics. They require recomputation from unmodified predictions before any definitive performance improvement or quantum advantage can be claimed.

## Application Screenshots

### 1. Main Drug Screening Dashboard

The main interface allows users to select a drug preset or search for a drug globally using PubChem, provide a molecular SMILES string, and select a target medical application.

![Main Application Dashboard](assets/app_home.png)

### 2. Model Comparison and Final Decision

Displays the final therapeutic suitability assessment and comparative predictions generated by the different graph-learning architectures.

![Model Comparison and Final Decision](assets/model_comparison.png)

### 3. Safety Probability Comparison

Visualizes the safety-related probability scores across Classical GNN, GAT, GCN, and Quantum-Enhanced GNN architectures.

![Safety Probability Comparison](assets/safety_comparison.png)

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Graph Learning | PyTorch Geometric |
| Molecular Chemistry | RDKit |
| Quantum Computing | PennyLane |
| Web Framework | Streamlit |
| Data Visualization | Plotly, Matplotlib |
| Data Processing | Pandas, NumPy |
| Drug Information | PubChem |

## Project Structure

```text
In-Silico-Drug-Screening/
│
├── data/
│   └── delaney.csv
│
├── src/
│   └── Model and pipeline modules
│
├── assets/
│   ├── app_home.png
│   ├── model_comparison.png
│   ├── safety_comparison.png
│   └── architecture.jpeg
│
├── app.py
├── loss_history.csv
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### Prerequisites

- Python 3.10 or a compatible version.
- Git
- pip

### Step 1: Clone the Repository

```bash
git clone https://github.com/Brahmani-Sai/In-Silico-Drug-Screening.git
cd In-Silico-Drug-Screening
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment.

**Windows:**

```bash
venv\Scripts\activate
```

**Linux/macOS:**

```bash
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Run the Application

```bash
streamlit run app.py
```

The application will be available at:

```text
http://localhost:8501
```

## Research Contribution

This project investigates the integration of quantum computing with graph neural networks for molecular property prediction.

The study focuses on:

- Comparing classical and quantum-enhanced graph learning.
- Evaluating graph convolution and graph attention mechanisms.
- Learning molecular representations using graph structures.
- Integrating parameterized quantum circuits into graph-learning architectures.
- Investigating predictive performance and computational limitations.

## Limitations and Future Scope

- Evaluate additional molecular datasets.
- Incorporate richer molecular and chemical bond features.
- Increase training duration and introduce separate validation datasets.
- Recompute results using unmodified model predictions.
- Perform repeated experiments and statistical significance testing.
- Evaluate independently measured toxicity datasets.
- Investigate different quantum circuit configurations.
- Analyze computational costs and model efficiency.

**Disclaimer:** This application is an experimental computational screening framework. Its predictions are not clinical diagnoses, validated toxicity assessments, or substitutes for laboratory testing and professional medical evaluation.

## Author

- **V.Sai Brahmani**


**VIT-AP University**  
Amaravati, Andhra Pradesh, India.

## Research Paper

**Title:** In-Silico Drug Screening via Graph Neural Networks

The research presents a comparative study of Classical GNN, GCN, GAT, and Hybrid Quantum-Classical GNN architectures for molecular property prediction.

---


