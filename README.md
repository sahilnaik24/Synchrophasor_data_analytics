
# Synchrophasor Data Analytics POC

A comprehensive Streamlit-based proof-of-concept demonstrating **machine learning approaches for synchrophasor data analysis** following the methodology from:

> **"A Review of Machine Learning Approaches in Synchrophasor Technology"**  
> *M. DHINU LAL AND RAMESH VARADARAJAN (IEEE Members)*

## 🎯 Overview

This POC demonstrates three critical power system applications:

- **⚡ Fault Event Detection & Classification** - ML-based identification of Normal, L-G, L-L, and LLL-G faults
- **📊 Transient Stability Assessment (TSA)** - Real-time evaluation of system stability (Stable/Unstable)  
- **📈 Voltage Stability Assessment (VSA)** - Monitoring voltage stability margins (Stable/Marginal/Unstable)

## 🚀 Quick Start

### 1. Setup Environment
```bash
# Clone or download the project files
# Install dependencies
pip install -r requirements.txt
```

### 2. Launch the POC
```bash
# Start the Streamlit application
streamlit run synchrophasor_analytics_poc.py
```

### 4. Access the Application
Open your browser and navigate to: **http://localhost:8501**

## 📁 Project Structure

```
synchrophasor-analytics-poc/
├── synchrophasor_analytics_poc.py    # Main Streamlit application
├── requirements.txt                 # Python dependencies
├── README.md                       # This file
│
├── demo_pmu_samples/         # Generated PMU data (auto-created)
│   ├── fault_events/              # Fault classification samples
│   ├── tsa_events/                # Transient stability samples
│   └── vsa_events/                # Voltage stability samples
│
└── models/                        # Trained models (auto-created)
    ├── fault_models/
    ├── tsa_models/
    └── vsa_models/
```

## 🤖 Applications implemented

Following the applications implemented:

- Fault Detection and Classification
- TRansient Stability Analysis
- Voltage stability analysis

## 🤖 Machine Learning Approaches

Following the research paper methodology, this POC implements:

- **Random Forest** - Primary classifier for multi-fault detection
- **Support Vector Machine (SVM)** - Non-linear pattern recognition
- **Neural Networks** - Deep pattern learning for complex fault signatures
- **Ensemble Learning** - Voting classifier combining multiple models


## 📊 Key Features

### Real-time Analytics Pipeline
- Automated data loading from CSV files
- Feature extraction following research methodology
- Model training with cross-validation
- Performance evaluation and visualization

### Interactive Visualizations
- **Event Distribution Analysis** - Pie charts and bar graphs
- **PMU Measurement Patterns** - Time series plots by event type
- **Frequency Analysis** - System frequency and ROCOF trends
- **Model Performance Metrics** - Accuracy comparison charts
- **Feature Importance** - ML model interpretability
- **Confusion Matrices** - Classification performance analysis

## 📈 Performance Metrics

The POC tracks and displays:

- **Classification Accuracy** - Overall model performance
- **Precision & Recall** - Event-specific detection rates
- **F1-Score** - Balanced performance metric
- **Confusion Matrices** - Detailed classification results
- **Feature Importance** - Most relevant PMU measurements
- **Cross-validation Scores** - Model robustness validation

## 🔧 Technical Implementation

### Data Processing Pipeline
1. **Data Loading** - Automated CSV file ingestion
2. **Feature Extraction** - Statistical and power system features
3. **Preprocessing** - Scaling, encoding, dimensionality reduction
4. **Model Training** - Multiple ML algorithms with optimization
5. **Evaluation** - Performance metrics and validation
6. **Visualization** - Interactive charts and insights

### ML Model Architecture
```python
# Random Forest for Fault Detection
RandomForestClassifier(n_estimators=100, max_depth=10)

# SVM for Stability Assessment  
SVC(kernel='rbf', C=10, probability=True)

# Neural Network for Complex Patterns
MLPClassifier(hidden_layer_sizes=(100, 50, 25))

# Ensemble Voting Classifier
VotingClassifier(estimators=[rf, svm, mlp], voting='soft')
```

### Feature Engineering
- **Statistical Features** - Mean, std, min, max of PMU measurements
- **Power System Features** - Voltage stability margins, sequence components
- **Temporal Features** - Rate of change, trends, oscillation patterns
- **Frequency Domain** - Spectral analysis and harmonic content

## 📋 Requirements

### Python Dependencies
- streamlit >= 1.28.0
- pandas >= 1.5.0
- numpy >= 1.24.0
- plotly >= 5.15.0
- scikit-learn >= 1.3.0
- tensorflow >= 2.13.0

✅ **Scalable Architecture** - Production-ready design patterns  
✅ **Industry Relevance** - Practical power system applications  

**Ready for stakeholder demonstration and production deployment!**
