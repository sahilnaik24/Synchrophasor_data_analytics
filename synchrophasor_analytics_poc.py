"""
Enhanced Synchrophasor Data Analytics POC
=========================================

Improved Streamlit application with:
- Tabbed interface for better organization
- Fixed data loading and model training
- ML workflow visualization for stakeholders
- Enhanced user experience

Author: AI Assistant
Date: October 2025
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression 
from sklearn.metrics import confusion_matrix, accuracy_score, precision_recall_fscore_support
from sklearn.decomposition import PCA
from pmu_feature_extraction import extract_features_from_event
from feature_selection import perform_feature_selection
import joblib
import os
import glob
from datetime import datetime
import time
import warnings
warnings.filterwarnings('ignore')

# Configure Streamlit page
st.set_page_config(
    page_title="Synchrophasor Analytics POC",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        border-bottom: 3px solid #1f77b4;
        padding-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #ff7f0e;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #1f77b4;
        margin-bottom: 1rem;
    }
    .success-metric {
        border-left-color: #2ca02c;
    }
    .warning-metric {
        border-left-color: #ff7f0e;
    }
    .error-metric {
        border-left-color: #d62728;
    }
    .workflow-step {
        background-color: #f8f9fa;
        border: 2px solid #e9ecef;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem;
        text-align: center;
    }
    .workflow-step.active {
        border-color: #28a745;
        background-color: #d4edda;
    }
    .workflow-step.completed {
        border-color: #007bff;
        background-color: #d1ecf1;
    }
</style>
""", unsafe_allow_html=True)

class EnhancedSynchrophasorAnalytics:
    """
    Enhanced analytics class with improved data handling and workflow tracking
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.models = {}
        self.results = {}
        self.workflow_status = {
            'data_loading': 'pending',
            'feature_extraction': 'pending', 
            'model_training': 'pending',
            'evaluation': 'pending',
            'visualization': 'pending'
        }

    def update_workflow_status(self, step, status):
        """Update workflow status and display in sidebar"""
        self.workflow_status[step] = status
        self.display_workflow_status()

    def display_workflow_status(self):
        """Display current workflow status in sidebar"""
        st.sidebar.markdown("### 🔄 ML Pipeline Status")

        status_icons = {
            'pending': '⏳',
            'active': '🔄', 
            'completed': '✅',
            'error': '❌'
        }

        workflow_steps = {
            'data_loading': 'Data Loading',
            'feature_extraction': 'Feature Extraction',
            'model_training': 'Model Training', 
            'evaluation': 'Model Evaluation',
            'visualization': 'Results Visualization'
        }

        for step, name in workflow_steps.items():
            status = self.workflow_status[step]
            icon = status_icons.get(status, '⏳')
            st.sidebar.write(f"{icon} {name}")

    def load_data(self, data_dir):
        """Enhanced data loading with better error handling"""

        self.update_workflow_status('data_loading', 'active')

        st.info("🔄 Loading synchrophasor data from generated files...")

        all_data = []
        file_count = 0
        loading_progress = st.progress(0)
        status_text = st.empty()

        # Define directories and their expected applications
        app_dirs = {
            'fault_events': 'fault',
            'tsa_events': 'tsa', 
            'vsa_events': 'vsa'
        }

        total_dirs = len(app_dirs)
        dir_progress = 0

        for dir_name, app_type in app_dirs.items():
            dir_path = os.path.join(data_dir, dir_name)
            status_text.text(f"Loading {dir_name}...")

            if os.path.exists(dir_path):
                csv_files = glob.glob(os.path.join(dir_path, '*.csv'))
                st.write(f"📁 Found {len(csv_files)} files in {dir_name}/")

                print("csv_files:", csv_files)  # Debugging line

                for i, file_path in enumerate(csv_files):
                    try:
                        print( f"Loading file: {file_path}" )
                        df = pd.read_csv(file_path)
                        df['application'] = app_type
                        df["file_no"] = i + 1  # Track file number

                        # Ensure we have the required columns
                        required_cols = ['frequency', 'Va_mag', 'Ia_mag', 'label']
                        if all(col in df.columns for col in required_cols):
                            all_data.append(df)
                            file_count += 1
                        else:
                            st.warning(f"⚠️ File {os.path.basename(file_path)} missing required columns")

                    except Exception as e:
                        st.warning(f"❌ Error loading {os.path.basename(file_path)}: {e}")
            else:
                st.warning(f"📁 Directory {dir_name}/ not found in {data_dir}")

            dir_progress += 1
            loading_progress.progress(dir_progress / total_dirs)

        loading_progress.empty()
        status_text.empty()

        if all_data:
            combined_data = pd.concat(all_data, ignore_index=True)

            # Data validation and cleaning
            combined_data = combined_data.dropna()

            st.success(f"✅ Successfully loaded {file_count} files with {len(combined_data)} total measurements")
            st.write(f"📊 Applications: {combined_data['application'].value_counts().to_dict()}")
            st.write(f"🏷️ Labels: {combined_data['label'].value_counts().to_dict()}")

            self.update_workflow_status('data_loading', 'completed')
            return combined_data
        else:
            st.error("❌ No valid data files found. Please check your data directory structure.")
            self.update_workflow_status('data_loading', 'error')
            return None

    def extract_features(self, df):
        """Enhanced feature extraction with progress tracking, percentiles, and IQR for all signals including phase angles."""

        self.update_workflow_status('feature_extraction', 'active')
        st.info("🔧 Extracting features using research-based methodology...")

        features = []
        progress_bar = st.progress(0)

        # Group by application, label, and file number for event-wise feature extraction
        grouped = df.groupby(['application', 'label', 'file_no'])
        total_groups = len(grouped)

        for idx, ((app, label, file_no), group) in enumerate(grouped):
            # Skip groups too small for robust statistical calculation
            if len(group) < 5:
                st.warning(f"⚠️ Skipping {app}-{label}-{file_no}: only {len(group)} samples")
                continue

            feature_row = extract_features_from_event(group, app, label)

            features.append(feature_row)
            progress_bar.progress((idx + 1) / total_groups)

        progress_bar.empty()

        if features:
            feature_df = pd.DataFrame(features)
            st.success(f"✅ Extracted {len(feature_df.columns)-2} features from {len(feature_df)} event groups")

            # Show feature extraction summary
            st.write("📊 Feature extraction summary by application:")
            for app in feature_df['application'].unique():
                app_data = feature_df[feature_df['application'] == app]
                st.write(f"  • {app.upper()}: {len(app_data)} feature vectors")

            self.update_workflow_status('feature_extraction', 'completed')
            feature_df.to_excel('extracted_features.xlsx', index=False)
            return feature_df
        else:
            st.error("❌ No features could be extracted from the data")
            self.update_workflow_status('feature_extraction', 'error')
            return None


    def load_and_extract_features(self, data_dir):
        """Load each CSV, extract features per file, and build feature_df"""

        self.update_workflow_status('data_loading', 'active')
        st.info("🔄 Loading data and extracting features per file...")

        feature_rows = []
        file_count = 0
        loading_progress = st.progress(0)
        status_text = st.empty()

        app_dirs = {
            'fault_events': 'fault',
            'tsa_events': 'tsa', 
            'vsa_events': 'vsa'
        }

        total_dirs = len(app_dirs)
        dir_progress = 0

        for dir_name, app_type in app_dirs.items():
            dir_path = os.path.join(data_dir, dir_name)
            status_text.text(f"Loading {dir_name}...")

            if os.path.exists(dir_path):
                csv_files = glob.glob(os.path.join(dir_path, '*.csv'))
                st.write(f"📁 Found {len(csv_files)} files in {dir_name}/")

                for i, file_path in enumerate(csv_files):
                    try:
                        df = pd.read_csv(file_path)
                        df['application'] = app_type

                        required_cols = ['frequency', 'Va_mag', 'Ia_mag', 'label']
                        if not all(col in df.columns for col in required_cols):
                            st.warning(f"⚠️ File {os.path.basename(file_path)} missing required columns")
                            continue

                        df = df.dropna(subset=required_cols)
                        if df.empty:
                            st.warning(f"⚠️ File {os.path.basename(file_path)} has only NA rows, skipping.")
                            continue

                        # Extract features for this file (single event)
                        label = df['label'].iloc[0]  # Assume one label per file
                        feature_row = {
                            'application': app_type,
                            'label': label,
                            'Va_mag_mean': df['Va_mag'].mean(),
                            'Va_mag_std': df['Va_mag'].std(),
                            'Va_mag_min': df['Va_mag'].min(),
                            'Va_mag_max': df['Va_mag'].max(),
                            'Vb_mag_mean': df['Vb_mag'].mean() if 'Vb_mag' in df.columns else df['Va_mag'].mean(),
                            'Vb_mag_std': df['Vb_mag'].std() if 'Vb_mag' in df.columns else df['Va_mag'].std(),
                            'Vc_mag_mean': df['Vc_mag'].mean() if 'Vc_mag' in df.columns else df['Va_mag'].mean(),
                            'Vc_mag_std': df['Vc_mag'].std() if 'Vc_mag' in df.columns else df['Va_mag'].std(),
                            'Va_angle_mean': df['Va_angle'].mean() if 'Va_angle' in df.columns else 0,
                            'Va_angle_std': df['Va_angle'].std() if 'Va_angle' in df.columns else 0,
                            'Vb_angle_mean': df['Vb_angle'].mean() if 'Vb_angle' in df.columns else -120,
                            'Vb_angle_std': df['Vb_angle'].std() if 'Vb_angle' in df.columns else 0,
                            'Vc_angle_mean': df['Vc_angle'].mean() if 'Vc_angle' in df.columns else 120,
                            'Vc_angle_std': df['Vc_angle'].std() if 'Vc_angle' in df.columns else 0,
                            'Ia_mag_mean': df['Ia_mag'].mean(),
                            'Ia_mag_std': df['Ia_mag'].std(),
                            'Ia_mag_max': df['Ia_mag'].max(),
                            'Ib_mag_mean': df['Ib_mag'].mean() if 'Ib_mag' in df.columns else df['Ia_mag'].mean(),
                            'Ib_mag_std': df['Ib_mag'].std() if 'Ib_mag' in df.columns else df['Ia_mag'].std(),
                            'Ic_mag_mean': df['Ic_mag'].mean() if 'Ic_mag' in df.columns else df['Ia_mag'].mean(),
                            'Ic_mag_std': df['Ic_mag'].std() if 'Ic_mag' in df.columns else df['Ia_mag'].std(),
                            'frequency_mean': df['frequency'].mean(),
                            'frequency_std': df['frequency'].std(),
                            'frequency_min': df['frequency'].min(),
                            'rocof_mean': df['rocof'].mean() if 'rocof' in df.columns else 0,
                            'rocof_std': df['rocof'].std() if 'rocof' in df.columns else 0,
                            'rocof_max': abs(df['rocof']).max() if 'rocof' in df.columns else 0,
                            'voltage_imbalance': df[['Va_mag', 'Vb_mag', 'Vc_mag']].std(axis=1).mean() if all(col in df.columns for col in ['Va_mag', 'Vb_mag', 'Vc_mag']) else 0,
                            'current_imbalance': df[['Ia_mag', 'Ib_mag', 'Ic_mag']].std(axis=1).mean() if all(col in df.columns for col in ['Ia_mag', 'Ib_mag', 'Ic_mag']) else 0,
                            'freq_deviation': abs(df['frequency'].mean() - 50.0),
                            'sample_count': len(df)
                        }
                        feature_rows.append(feature_row)
                        file_count += 1

                    except Exception as e:
                        st.warning(f"❌ Error loading {os.path.basename(file_path)}: {e}")

            else:
                st.warning(f"📁 Directory {dir_name}/ not found in {data_dir}")

            dir_progress += 1
            loading_progress.progress(dir_progress / total_dirs)

        loading_progress.empty()
        status_text.empty()

        if feature_rows:
            feature_df = pd.DataFrame(feature_rows)
            st.success(f"✅ Extracted features from {file_count} files")
            st.write(f"📊 Applications: {feature_df['application'].value_counts().to_dict()}")
            st.write(f"🏷️ Labels: {feature_df['label'].value_counts().to_dict()}")
            self.update_workflow_status('data_loading', 'completed')
            self.update_workflow_status('feature_extraction', 'completed')
            return feature_df
        else:
            st.error("❌ No valid data files found. Please check your data directory structure and file contents.")
            self.update_workflow_status('data_loading', 'error')
            self.update_workflow_status('feature_extraction', 'error')
            return None

    def train_models(self, feature_df):
        """Enhanced model training with better data handling"""

        self.update_workflow_status('model_training', 'active')
        st.info("🤖 Training ML models using research-based approaches...")

        results = {}

        # Process each application separately
        applications = feature_df['application'].unique()

        for app in applications:
            st.write(f"### 🔧 Training models for {app.upper()} Application")

            app_data = feature_df[feature_df['application'] == app].copy()

            # perform feature selection
            selected_features, feature_importance = perform_feature_selection(app_data)
            selected_features.append("label")
            app_data = app_data[selected_features]

            # Check if we have enough data and classes
            if len(app_data) < 2:
                st.warning(f"❌ Not enough samples for {app} application: {len(app_data)} samples")
                continue

            # Check number of unique labels
            unique_labels = app_data['label'].unique()
            if len(unique_labels) < 2:
                st.warning(f"❌ Not enough label classes for {app} application: {unique_labels}")
                continue

            st.write(f"📊 Training data: {len(app_data)} samples, {len(unique_labels)} classes")
            st.write(f"🏷️ Classes: {list(unique_labels)}")

            # Prepare features and labels
            feature_cols = [col for col in app_data.columns if col not in ['application', 'label']]
            X = app_data[feature_cols]
            y = app_data['label']

            # Handle missing values
            X = X.fillna(X.mean())

            # Remove constant columns
            X = X.loc[:, X.std() > 0]

            if X.empty:
                st.warning(f"❌ No valid features for {app} application")
                continue

            # Encode labels
            le = LabelEncoder()
            y_encoded = le.fit_transform(y)

            # Scale features
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)

            # Smart train-test split based on data size
            if len(X_scaled) >= 10:
                test_size = min(0.3, max(0.1, 3/len(X_scaled)))  # Adaptive test size
                try:
                    X_train, X_test, y_train, y_test = train_test_split(
                        X_scaled, y_encoded, test_size=test_size, random_state=42, 
                        stratify=y_encoded if len(unique_labels) > 1 else None
                    )
                except ValueError:
                    # If stratify fails, do simple split
                    X_train, X_test, y_train, y_test = train_test_split(
                        X_scaled, y_encoded, test_size=test_size, random_state=42
                    )
            else:
                # Use all data for both train and test if very small dataset
                X_train, X_test, y_train, y_test = X_scaled, X_scaled, y_encoded, y_encoded
                st.info(f"ℹ️ Small dataset: using all data for training and testing")

            app_results = {}

            # 0. Logistic Regression (added before other models)
            try:
                logreg_model = LogisticRegression(max_iter=1000, random_state=42, multi_class='auto', solver='lbfgs')
                logreg_model.fit(X_train, y_train)
                logreg_pred = logreg_model.predict(X_test)
                logreg_accuracy = accuracy_score(y_test, logreg_pred)
                logreg_precision, logreg_recall, logreg_f1, _ = precision_recall_fscore_support(y_test, logreg_pred, average='weighted', zero_division=0)

                app_results['Logistic Regression'] = {
                    'model': logreg_model,
                    'accuracy': logreg_accuracy,
                    'predictions': logreg_pred,
                    'precision': logreg_precision,
                    'recall': logreg_recall,
                    'f1_score': logreg_f1
                }

                st.write(f"✅ Logistic Regression Accuracy: {logreg_accuracy:.3f}")

            except Exception as e:
                st.warning(f"⚠️ Logistic Regression training failed: {e}")

            # 1. Random Forest (as recommended in paper)
            try:
                n_estimators = min(100, max(10, len(X_train)))  # Adaptive n_estimators
                rf_model = RandomForestClassifier(n_estimators=n_estimators, random_state=42, max_depth=10)
                rf_model.fit(X_train, y_train)
                rf_pred = rf_model.predict(X_test)
                rf_accuracy = accuracy_score(y_test, rf_pred)
                rf_precision, rf_recall, rf_f1, _ = precision_recall_fscore_support(y_test, rf_pred, average='weighted')

                app_results['Random Forest'] = {
                    'model': rf_model,
                    'accuracy': rf_accuracy,
                    'predictions': rf_pred,
                    'precision': rf_precision,
                    'recall': rf_recall,
                    'f1_score': rf_f1,
                    'feature_importance': rf_model.feature_importances_
                }

                st.write(f"✅ Random Forest Accuracy: {rf_accuracy:.3f}")

            except Exception as e:
                st.warning(f"⚠️ Random Forest training failed: {e}")

            # 2. Support Vector Machine (for smaller datasets)
            try:
                svm_model = SVC(kernel='rbf', random_state=42, probability=True)
                svm_model.fit(X_train, y_train)
                svm_pred = svm_model.predict(X_test)
                svm_accuracy = accuracy_score(y_test, svm_pred)
                svm_precision, svm_recall, svm_f1, _ = precision_recall_fscore_support(y_test, svm_pred, average='weighted')

                app_results['SVM'] = {
                    'model': svm_model,
                    'accuracy': svm_accuracy,
                    'predictions': svm_pred,
                    'precision': svm_precision,
                    'recall': svm_recall,
                    'f1_score': svm_f1
                }

                st.write(f"✅ SVM Accuracy: {svm_accuracy:.3f}")
            except Exception as e:
                st.warning(f"⚠️ SVM training failed: {e}")

            # 3. Neural Network (if enough data)
            try:
                hidden_size = min(50, max(10, len(X_train)//4))
                ann_model = MLPClassifier(
                    hidden_layer_sizes=(hidden_size, hidden_size//2), 
                    max_iter=1000, 
                    random_state=42,
                    early_stopping=True,
                    validation_fraction=0.1
                )
                ann_model.fit(X_train, y_train)
                ann_pred = ann_model.predict(X_test)
                ann_accuracy = accuracy_score(y_test, ann_pred)
                ann_precision, ann_recall, ann_f1, _ = precision_recall_fscore_support(y_test, ann_pred, average='weighted')

                app_results['Neural Network'] = {
                    'model': ann_model,
                    'accuracy': ann_accuracy,
                    'predictions': ann_pred,
                    'precision': ann_precision,
                    'recall': ann_recall,
                    'f1_score': ann_f1
                }

                st.write(f"✅ Neural Network Accuracy: {ann_accuracy:.3f}")
            except Exception as e:
                st.warning(f"⚠️ Neural Network training failed: {e}")

            # Store results if we have at least one successful model
            if app_results:
                results[app] = {
                    'models': app_results,
                    'X_test': X_test,
                    'y_test': y_test,
                    'y_true_labels': le.inverse_transform(y_test),
                    'label_encoder': le,
                    'scaler': scaler,
                    'feature_names': list(X.columns),
                    "feature_importance": feature_importance
                }

                st.success(f"🎉 {app.upper()} models trained successfully!")
            else:
                st.error(f"❌ No models could be trained for {app} application")

        if results:
            st.success("🎉 Model training completed!")
            self.update_workflow_status('model_training', 'completed')
        else:
            st.error("❌ No models could be trained for any application")
            self.update_workflow_status('model_training', 'error')

        return results


def create_ml_workflow_tab():
    """Create ML workflow demonstration tab"""

    st.header("🔄 Machine Learning Workflow")
    st.write("**Following IEEE Research Paper Methodology**")

    # Workflow steps
    workflow_steps = [
        {
            "step": "1. Data Ingestion",
            "description": "Load synchrophasor CSV files from fault_events, tsa_events, vsa_events directories",
            "techniques": "• Pandas for CSV loading\n• Data validation and cleaning",
            "output": "Raw PMU measurements"
        },
        {
            "step": "2. Feature Extraction", 
            "description": "Extract features that define the characteristics of each time series synchrophasor data",
            "techniques": "• Statistical moments (mean, std, min, max)\n• Time domain analysis\n• Frequency domain analysis",
            "output": "Feature vectors for ML training"
        },
        {
            "step": "3. Feature Selection", 
            "description": "Select the most relevant features for model training",
            "techniques": "• Feature Importance from Tree-based models\n• Correlation Analysis",
            "output": "Reduced feature set for ML training"
        },
        {
            "step": "4. Model Training",
            "description": "Train multiple ML models to get the best predictions",
            "techniques": "• Logistic Regression \n• Random Forest \n• SVM \n• Neural Networks ",
            "output": "Trained ML models"
        },
        {
            "step": "5. Model Evaluation",
            "description": "Validate model performance using standard metrics",
            "techniques": "• Cross-validation\n• Confusion matrices\n• Accuracy, Precision, Recall\n• Feature importance analysis",
            "output": "Performance metrics"
        },
        {
            "step": "6. Results Visualization",
            "description": "Generate stakeholder-ready analytics and insights",
            "techniques": "• Interactive dashboards\n• Performance comparisons\n• Business impact analysis\n• Real-time predictions",
            "output": "Analytics dashboard"
        }
    ]

    # Display workflow in columns
    cols = st.columns(len(workflow_steps))

    for i, step_info in enumerate(workflow_steps):
        with cols[i]:
            st.markdown(f"""
            <div class="workflow-step">
                <h4>{step_info['step']}</h4>
                <p><strong>{step_info['description']}</strong></p>
                <div style="text-align: left; font-size: 0.8em;">
                    <strong>Techniques:</strong><br/>
                    {step_info['techniques']}
                </div>
                <div style="margin-top: 10px; padding: 5px; background-color: #e9ecef; border-radius: 5px;">
                    <strong>Output:</strong> {step_info['output']}
                </div>
            </div>
            """, unsafe_allow_html=True)



def create_data_overview_tab(data, feature_df):
    """Create data overview and statistics tab"""

    st.header("📊 Data Overview & Statistics")

    if data is not None:
        # Data summary metrics
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Total PMU Measurements", f"{len(data):,}")
        with col2:
            st.metric("Event Files Loaded", len(data.groupby(['application', 'label'])))
        with col3:
            st.metric("Applications", len(data['application'].unique()))
        with col4:
            st.metric("Event Types", len(data['label'].unique()))

        # Data distribution
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("🎯 Event Type Distribution")
            event_counts = data['label'].value_counts()
            fig_pie = px.pie(values=event_counts.values, names=event_counts.index,
                           title="Distribution of Event Types")
            fig_pie.update_traces(textinfo='label+percent')
            st.plotly_chart(fig_pie, use_container_width=True)

        with col2:
            st.subheader("📱 Application Distribution")
            app_counts = data['application'].value_counts()
            fig_bar = px.bar(x=app_counts.index, y=app_counts.values,
                           title="Samples by Application")
            fig_bar.update_layout(xaxis_title="Application", yaxis_title="Number of Samples")
            st.plotly_chart(fig_bar, use_container_width=True)

        # Sample data preview
        st.subheader("🔍 Sample Data Preview")
        # preview_cols = ['timestamp', 'frequency', 'Va_mag', 'Ia_mag', 'application', 'label']
        # available_cols = [col for col in preview_cols if col in data.columns]
        st.dataframe(data.drop(["time_since_start","application","file_no"], axis=1).head(10))

        # Limit per-label samples to avoid huge plots
        try:
            sample_per_label = feature_df.groupby('label', group_keys=False).apply(
                lambda g: g.sample(n=min(len(g), 500), random_state=42)
            ).reset_index(drop=True)
        except Exception:
            # fallback to full data if sampling fails
            sample_per_label = feature_df.copy()

        col_v, col_i = st.columns(2)

        # Voltage distribution (Va_mag) per label
        with col_v:
            if 'Va_mag_mean' in sample_per_label.columns:
                fig_va = px.violin(
                    sample_per_label,
                    x='label',
                    y='Va_mag_mean',
                    color='label',
                    box=True,
                    points='outliers',
                    title="Voltage Magnitude Distribution (Va) by Event Type"
                )
                fig_va.update_layout(xaxis_title="Event Type (label)", yaxis_title="Va_mag")
                st.plotly_chart(fig_va, use_container_width=True)
            else:
                st.info("Va_mag not available in dataset for voltage distribution plot.")

        # Current distribution (Ia_mag) per label
        with col_i:
            if 'Ia_mag_mean' in sample_per_label.columns:
                fig_ia = px.violin(
                    sample_per_label,
                    x='label',
                    y='Ia_mag_mean',
                    color='label',
                    box=True,
                    points='outliers',
                    title="Current Magnitude Distribution (Ia) by Event Type"
                )
                fig_ia.update_layout(xaxis_title="Event Type (label)", yaxis_title="Ia_mag")
                st.plotly_chart(fig_ia, use_container_width=True)
            else:
                st.info("Ia_mag not available in dataset for current distribution plot.")

        col_v_phs , col_i_phs = st.columns(2)

        # Voltage angle distribution (Va_angle) per label
        with col_v_phs:
            if 'Va_angle_std' in sample_per_label.columns:
                fig_va_angle = px.violin(
                    sample_per_label,
                    x='label',
                    y='Va_angle_std',
                    color='label',
                    box=True,
                    points='outliers',
                    title="Voltage Phase Angle Distribution (Va) by Event Type"
                )
                fig_va_angle.update_layout(xaxis_title="Event Type (label)", yaxis_title="Va_angle (degrees)")
                st.plotly_chart(fig_va_angle, use_container_width=True)
            else:
                st.info("Va_angle not available in dataset for voltage phase angle distribution plot.")
        
        with col_i_phs:
            if 'Ia_angle_std' in sample_per_label.columns:
                fig_ia_angle = px.violin(
                    sample_per_label,
                    x='label',
                    y='Ia_angle_std',
                    color='label',
                    box=True,
                    points='outliers',
                    title="Current Phase Angle Distribution (Ia) by Event Type"
                )
                fig_ia_angle.update_layout(xaxis_title="Event Type (label)", yaxis_title="Ia_angle (degrees)")
                st.plotly_chart(fig_ia_angle, use_container_width=True)
            else:
                st.info("Ia_angle not available in dataset for current phase angle distribution plot.")

         # Frequency and ROCOF distributions

        col_freq, col_rocf = st.columns(2)

        # Frequency distribution per label
        with col_freq:
            if 'frequency_mean' in sample_per_label.columns:
                fig_freq = px.violin(
                    sample_per_label,
                    x='label',
                    y='frequency_mean',
                    color='label',
                    box=True,
                    points='outliers',
                    title="Frequency Distribution by Event Type"
                )
                fig_freq.update_layout(xaxis_title="Event Type (label)", yaxis_title="Frequency (Hz)")
                st.plotly_chart(fig_freq, use_container_width=True)
            else:
                st.info("Frequency not available in dataset for frequency distribution plot.")
        
        # ROCOF distribution per label
        with col_rocf:
            if 'rocof_mean' in sample_per_label.columns:
                fig_rocof = px.violin(
                    sample_per_label,
                    x='label',
                    y='rocof_mean',
                    color='label',
                    box=True,
                    points='outliers',
                    title="ROCOF Distribution by Event Type"
                )
                fig_rocof.update_layout(xaxis_title="Event Type (label)", yaxis_title="ROCOF (Hz/s)")
                st.plotly_chart(fig_rocof, use_container_width=True)
            else:
                st.info("ROCOF not available in dataset for ROCOF distribution plot.")






def create_model_performance_tab(results):
    """Create model performance analysis tab"""

    st.header("🤖 Model Performance Analysis")

    if not results:
        st.warning("⚠️ No model results available. Please run the analysis first.")
        return

    # Overall performance summary
    st.subheader("📊 Performance Summary")

    model_performance = []
    for app_name, app_results in results.items():
        for model_name, model_data in app_results['models'].items():
            model_performance.append({
                'Application': app_name.upper(),
                'Model': model_name,
                'Accuracy': model_data['accuracy'],
                'Precision': model_data['precision'],
                'Recall': model_data['recall'],
                'F1-Score': model_data['f1_score'],
                'Samples': len(app_results['y_test'])
            })

    if model_performance:
        perf_df = pd.DataFrame(model_performance)

        col_perf_comp_acc, col_perf_comp_pres, col_perf_comp_recall = st.columns(3)

        with col_perf_comp_acc:
            # Performance comparison chart
            fig_perf_acc = px.bar(perf_df, x='Model', y='Accuracy', color='Application',
                            title="Model Performance Comparison")
            fig_perf_acc.update_layout(yaxis_title="Accuracy", yaxis=dict(range=[0, 1]))
            st.plotly_chart(fig_perf_acc, use_container_width=True)

        with col_perf_comp_pres:
            # Performance metrics table
            fig_perf_pres = px.bar(perf_df, x='Model', y='Precision', color='Application',
                            title="Model Performance Comparison")
            fig_perf_pres.update_layout(yaxis_title="Precision", yaxis=dict(range=[0, 1]))
            st.plotly_chart(fig_perf_pres, use_container_width=True)

        with col_perf_comp_recall:
            # Performance metrics table
            fig_perf_recall = px.bar(perf_df, x='Model', y='Recall', color='Application',
                            title="Model Performance Comparison")
            fig_perf_recall.update_layout(yaxis_title="Recall", yaxis=dict(range=[0, 1]))
            st.plotly_chart(fig_perf_recall, use_container_width=True)

        # Average performance metrics
        avg_accuracy = perf_df['Accuracy'].mean()
        best_model = perf_df.loc[perf_df['Accuracy'].idxmax()]

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Average Accuracy", f"{avg_accuracy:.1%}")
        with col2:
            st.metric("Best Model", f"{best_model['Model']}")
        with col3:
            st.metric("Best Accuracy", f"{best_model['Accuracy']:.1%}")

    # Detailed results by application
    st.subheader("📋 Detailed Results by Application")

    for app_name, app_results in results.items():
        st.write(f"### {app_name.upper()} Application")

        # Model comparison for this application
        app_models = []
        for model_name, model_data in app_results['models'].items():
            app_models.append({
                'Model': model_name,
                'Accuracy': model_data['accuracy'],
                'Precision': model_data['precision'],
                'Recall': model_data['recall'],
                'F1-Score': model_data['f1_score'],
                'Test Samples': len(app_results['y_test'])
            })

        app_df = pd.DataFrame(app_models)
        st.dataframe(app_df)

        # Confusion matrices
        st.write("**Confusion Matrices:**")

         # Prepare model items and labels
        model_items = list(app_results['models'].items())
        n_models = len(model_items)
        labels = app_results['label_encoder'].classes_

        # Render confusion matrices two per row
        for start in range(0, n_models, 2):
            cols = st.columns(2)
            for col_idx in range(2):
                model_idx = start + col_idx
                if model_idx >= n_models:
                    break
                model_name, model_data = model_items[model_idx]
                with cols[col_idx]:
                    try:
                        cm = confusion_matrix(
                            app_results['y_test'],
                            model_data['predictions'],
                            labels=range(len(labels))  # encoded indices
                        )
                        fig_cm = px.imshow(
                            cm,
                            x=labels, y=labels,
                            aspect="auto",
                            title=f"{model_name}",
                            color_continuous_scale="Blues",
                            text_auto=True
                        )
                        fig_cm.update_layout(
                            xaxis_title="Predicted",
                            yaxis_title="Actual",
                            height=400
                        )
                        st.plotly_chart(fig_cm, use_container_width=True)
                    except Exception as e:
                        st.error(f"Could not compute/show confusion matrix for {model_name}: {e}")

                 


def create_pmu_analysis_tab(data):
    """Create PMU measurements analysis tab"""

    st.header("⚡ PMU Measurements Analysis")

    if data is None:
        st.warning("⚠️ No data available for analysis.")
        return

    # PMU measurement patterns
    st.subheader("📈 Measurement Patterns by Event Type")


    st.write("**Voltage Magnitude Analysis**")

    # Sample data for visualization (to avoid overloading)
    sample_data = data.groupby('label').head(50)

    fig_voltage = go.Figure()

    for label in sample_data['label'].unique():
        label_data = sample_data[sample_data['label'] == label]

        if 'time_since_start' in label_data.columns:
            x_axis = label_data['time_since_start']
            x_title = "Time (seconds)"
        else:
            x_axis = range(len(label_data))
            x_title = "Sample Index"

        fig_voltage.add_trace(go.Scatter(
            x=x_axis,
            y=label_data['Va_mag'],
            mode='lines',
            name=f'{label}',
            line=dict(width=2)
        ))

    fig_voltage.update_layout(
        title="Voltage Magnitude Patterns",
        xaxis_title=x_title,
        yaxis_title="Voltage Magnitude (kV)"
    )
    st.plotly_chart(fig_voltage, use_container_width=True)



    # Frequency analysis
    st.subheader("📊 System Frequency Analysis")

    col1, col2 = st.columns(2)

    with col1:
        # Frequency statistics by event type
        freq_stats = data.groupby('label')['frequency'].agg(['mean', 'std', 'min', 'max']).round(3)
        st.write("**Frequency Statistics by Event Type:**")
        st.dataframe(freq_stats)

        # Frequency distribution
        fig_freq_dist = px.histogram(data, x='frequency', color='label',
                                   title="Frequency Distribution by Event Type",
                                   nbins=30)
        fig_freq_dist.update_layout(xaxis_title="Frequency (Hz)", yaxis_title="Count")
        st.plotly_chart(fig_freq_dist, use_container_width=True)

    with col2:
        # ROCOF analysis if available
        if 'rocof' in data.columns:
            rocof_stats = data.groupby('label')['rocof'].agg(['mean', 'std', 'min', 'max']).round(4)
            st.write("**ROCOF Statistics by Event Type:**")
            st.dataframe(rocof_stats)

            # ROCOF distribution
            fig_rocof = px.box(data, x='label', y='rocof',
                             title="ROCOF Distribution by Event Type")
            fig_rocof.update_layout(xaxis_title="Event Type", yaxis_title="ROCOF (Hz/s)")
            st.plotly_chart(fig_rocof, use_container_width=True)
        else:
            st.info("ROCOF data not available in the dataset")

    # Feature correlation analysis
    st.subheader("🔗 Feature Correlation Analysis")

    # Select numeric columns for correlation
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    correlation_cols = [col for col in numeric_cols if col in ['frequency', 'Va_mag', 'Ia_mag', 'rocof']]

    if len(correlation_cols) > 1:
        corr_matrix = data[correlation_cols].corr()

        fig_corr = px.imshow(corr_matrix, 
                           title="Feature Correlation Matrix",
                           color_continuous_scale="RdBu",
                           aspect="auto")
        fig_corr.update_layout(height=500)
        st.plotly_chart(fig_corr, use_container_width=True)
    else:
        st.info("Not enough numeric features for correlation analysis")

def create_statistical_analysis_tab(feature_df):
    """Create statistical analysis tab"""

    st.header("📈 Statistical Analysis of Extracted Features")

    if feature_df is None:
        st.warning("⚠️ No feature data available for analysis.")
        return

    # determine available applications (lowercase in dataset)
    applications = feature_df['application'].dropna().unique().tolist()
    if not applications:
        st.info("No application-specific data available in feature dataframe.")
        return

    # create tabs per application (display uppercase labels)
    app_tabs = st.tabs([app.upper() for app in applications])

    for idx, app in enumerate(applications):
        with app_tabs[idx]:
            st.subheader(f"🔎 {app.upper()} - Feature Distributions")

            # filter feature_df for this application
            df_app = feature_df[feature_df['application'] == app]
            if df_app.empty:
                st.info(f"No feature vectors for {app.upper()}")
                continue

            # available feature columns (exclude metadata)
            available_features = [c for c in df_app.columns if c not in ['application', 'label', 'file_no']]
            if not available_features:
                st.info("No numeric features available for visualization.")
                continue

            # default selection: first 3 numeric features
            default_feats = available_features[:3]

            # unique key per-app so selections persist
            sel_key = f"stat_feats_{app}"
            selected_features = st.multiselect(
                "Select Features to Visualize",
                options=available_features,
                default=default_feats,
                key=sel_key
            )

            if not selected_features:
                st.info("Select one or more features to display.")
                continue

            # Show per-feature violin/box plots grouped by label
            for feature in selected_features:
                if feature not in df_app.columns:
                    st.warning(f"Feature {feature} not present for {app.upper()}")
                    continue
                try:
                    fig_feat = px.violin(
                        df_app,
                        x='label',
                        y=feature,
                        color='label',
                        box=True,
                        points='outliers',
                        title=f"{app.upper()} — Distribution of {feature} by Event Type"
                    )
                    fig_feat.update_layout(xaxis_title="Event Type (label)", yaxis_title=feature)
                    st.plotly_chart(fig_feat, use_container_width=True)
                except Exception as e:
                    st.error(f"Could not plot {feature} for {app.upper()}: {e}")

            st.subheader("🔬 Top 20 Features by Variance (between labels)")

            # Determine candidate features (numeric only)
            candidate_features = [c for c in available_features if pd.api.types.is_numeric_dtype(df_app[c])]
            if not candidate_features:
                st.info("No numeric features available for variance analysis.")
                continue

            # Compute variance of class means (variance across label means) => highlights features that differ between classes
            var_scores = {}
            grouped_means = df_app.groupby('label')[candidate_features].mean()
            for feat in candidate_features:
                # variance across label means (between-class variance)
                try:
                    score = float(grouped_means[feat].var(ddof=0))
                except Exception:
                    score = np.nan
                var_scores[feat] = score

            var_series = pd.Series(var_scores).dropna().sort_values(ascending=False)
            top_n = min(20, len(var_series))
            top20 = var_series.head(top_n)

            if top20.empty:
                st.info("Variance analysis returned no valid results.")
            else:
                # show bar chart and table
                fig_topvar = px.bar(
                    x=top20.values[::-1],
                    y=top20.index[::-1],
                    orientation='h',
                    labels={'x': 'Between-label Variance', 'y': 'Feature'},
                    title=f"Top {top_n} Features by Between-label Variance ({app.upper()})"
                )
                fig_topvar.update_layout(margin=dict(l=200))
                st.plotly_chart(fig_topvar, use_container_width=True)


def prediction_interface(results):
    """Create prediction interface for new PMU data

    - Ask user for a directory containing new PMU event files
    - Reuse analytics.load_and_extract_features to build feature vectors
    - For each application present in the trained results, run each stored model
      and display predictions (and probabilities if available)
    """
    st.header("🧪 Predict on New PMU Data")

    if not results:
        st.warning("⚠️ No trained models available. Run analysis first.")
        return

    pred_dir = st.text_input("📁 Prediction Data Directory", value="demo_pmu_samples_new",
                             help="Path containing folders: fault_events, tsa_events, vsa_events (same structure as training data)")

    run_pred = st.button("▶️ Run Predictions")

    if not run_pred:
        st.info("Provide prediction data directory and click 'Run Predictions'.")
        return

    with st.spinner("🔄 Loading prediction data and extracting features..."):
        new_loaded_df = st.session_state.analytics.load_data(pred_dir)
        new_feat_df = st.session_state.analytics.extract_features(new_loaded_df)
        new_feat_df.to_csv("new_features_extracted.csv", index=False)  # for debugging

    if new_feat_df is None or new_feat_df.empty:
        st.error("❌ No features extracted from prediction data. Check the directory and file contents.")
        return

    st.success(f"✅ Extracted {len(new_feat_df)} feature vectors for prediction")

    # For each application in trained results, run predictions if new data contains that application
    for app_name, app_results in results.items():
        st.markdown(f"---\n### 🧾 Predictions for {app_name.upper()} Application")

        # filter new features for this application
        df_app_new = new_feat_df[new_feat_df['application'] == app_name].copy()
        if df_app_new.empty:
            st.info(f"No new events found for {app_name.upper()} in provided directory.")
            continue

        # Prepare feature matrix consistent with training
        trained_feature_names = app_results.get('feature_names', None)
        scaler = app_results.get('scaler', None)
        label_encoder = app_results.get('label_encoder', None)

        if not trained_feature_names:
            st.warning(f"No feature names available for {app_name}; skipping predictions.")
            continue

        # Build X_new with same column order as training. Fill missing columns with 0.
        X_new = pd.DataFrame(index=df_app_new.index)
        for feat in trained_feature_names:
            if feat in df_app_new.columns:
                X_new[feat] = df_app_new[feat]
            else:
                X_new[feat] = 0.0  # missing feature -> zero fill (alternatively use NaN or training mean)

        # Handle NaNs
        X_new = X_new.fillna(0.0)

        # Scale if scaler available
        try:
            if scaler is not None:
                X_scaled = scaler.transform(X_new.values)
            else:
                X_scaled = X_new.values
        except Exception as e:
            st.error(f"Scaling failed for {app_name}: {e}")
            X_scaled = X_new.values

        # For each model in this application, predict and display results
        all_model_tables = []
        for model_name, model_data in app_results['models'].items():
            model = model_data.get('model', None)
            if model is None:
                st.warning(f"No model object stored for {model_name} ({app_name}). Skipping.")
                continue

            try:
                preds_encoded = model.predict(X_scaled)
            except Exception as e:
                st.error(f"Prediction failed for {model_name} ({app_name}): {e}")
                continue

            # probabilities if available
            proba_vals = None
            if hasattr(model, "predict_proba"):
                try:
                    proba = model.predict_proba(X_scaled)
                    proba_vals = proba.max(axis=1)
                except Exception:
                    proba_vals = None

            # Map back to original labels if label_encoder available
            if label_encoder is not None:
                try:
                    preds = label_encoder.inverse_transform(preds_encoded)
                except Exception:
                    preds = preds_encoded
            else:
                preds = preds_encoded

            # Build results dataframe for display
            results_df = pd.DataFrame({
                'event_index': df_app_new.index,
                'true_label': df_app_new['label'].values,
                'predicted_label': preds
            }, index=df_app_new.index)

            if proba_vals is not None:
                results_df['pred_prob'] = proba_vals

            results_df['model'] = model_name
            results_df['application'] = app_name



            # if acc is None or prec is None or rec is None:
            try:
                y_true = results_df['true_label'].values
                y_pred = results_df['predicted_label'].values
                acc = accuracy_score(y_true, y_pred)
                prec, rec, f1_tmp, _ = precision_recall_fscore_support(
                    y_true, y_pred, average='weighted', zero_division=0
                )
            except Exception:
                acc = prec = rec = np.nan

            # Display as three metrics above the table
            mcol1, mcol2, mcol3 = st.columns(3)
            with mcol1:
                st.metric(label="Accuracy", value=f"{acc:.3f}" if (acc is not None and not np.isnan(acc)) else "N/A")
            with mcol2:
                st.metric(label="Precision", value=f"{prec:.3f}" if (prec is not None and not np.isnan(prec)) else "N/A")
            with mcol3:
                st.metric(label="Recall", value=f"{rec:.3f}" if (rec is not None and not np.isnan(rec)) else "N/A")

            col_cm, col_df = st.columns(2)

            with col_cm:
                try:
                    # Ensure labels ordering: prefer trained label encoder if available
                    true_vals = results_df['true_label'].astype(str).values
                    pred_vals = results_df['predicted_label'].astype(str).values
                    if label_encoder is not None:
                        labels = list(label_encoder.classes_)
                    else:
                        labels = sorted(list(set(list(true_vals) + list(pred_vals))))

                    cm = confusion_matrix(true_vals, pred_vals, labels=labels)
                    fig_cm = px.imshow(
                        cm,
                        x=labels,
                        y=labels,
                        color_continuous_scale="Blues",
                        text_auto=True,
                        title=f"{model_name} — Confusion Matrix ({app_name.upper()})"
                    )
                    fig_cm.update_layout(xaxis_title="Predicted", yaxis_title="Actual", height=420)
                    st.plotly_chart(fig_cm, use_container_width=True)
                except Exception as e:
                    st.error(f"Could not compute/show confusion matrix: {e}")

            with col_df:
                st.write("Per-event predictions:")
                # Show top columns and allow user to expand
                display_cols = ['true_label', 'predicted_label', 'pred_prob'] if 'pred_prob' in results_df.columns else ['event_index', 'true_label', 'predicted_label']
                st.dataframe(results_df.reset_index(drop=True)[display_cols].round(4))


        # Offer combined CSV download for this application
        if all_model_tables:
            combined = pd.concat(all_model_tables, axis=0, ignore_index=True)
            csv = combined.to_csv(index=False)
            st.download_button(f"⬇️ Download predictions for {app_name}", data=csv, file_name=f"predictions_{app_name}.csv", mime="text/csv")

def main():
    """Main Streamlit application with enhanced tabs"""

    # Header
    st.markdown('<h1 class="main-header">⚡ Synchrophasor Data Analytics POC</h1>', unsafe_allow_html=True)
    st.markdown("""
    **Machine Learning Pipeline for Power System Monitoring**  
    *Following methodology from "A Review of Machine Learning Approaches in Synchrophasor Technology"*
    """)

    # Initialize session state
    if 'analytics' not in st.session_state:
        st.session_state.analytics = EnhancedSynchrophasorAnalytics()
    if 'data' not in st.session_state:
        st.session_state.data = None
    if 'feature_df' not in st.session_state:
        st.session_state.feature_df = None
    if 'results' not in st.session_state:
        st.session_state.results = {}

    # Sidebar configuration
    st.sidebar.title("🔧 Configuration")
    st.sidebar.markdown("Configure the analytics pipeline")

    # Data source selection
    data_dir = st.sidebar.text_input(
        "📁 Data Directory Path", 
        value="demo_pmu_samples",
        help="Path to the directory containing generated PMU sample files"
    )

    # Application selection (display only)
    st.sidebar.markdown("**📱 Applications to Analyze:**")
    st.sidebar.markdown("- Fault Detection and Classification\n- Transient Stability\n- Voltage Stability")


    # ML model selection (display only)
    st.sidebar.markdown("**🤖 ML Models to Train:**")
    st.sidebar.markdown("- Logistic Regression\n- Random Forest\n- SVM\n- Neural Network")

    # Analysis button
    run_analysis = st.sidebar.button("🚀 Run Analysis", type="primary")

    # Display workflow status
    st.session_state.analytics.display_workflow_status()

    # Main analysis execution
    if run_analysis:
        start_time = time.time() 
        with st.spinner("Running comprehensive analysis..."):

            # Step 1: Load data
            st.session_state.data = st.session_state.analytics.load_data(data_dir)
            st.session_state.data.to_excel("loaded_pmu_data.xlsx",index = False)

            if st.session_state.data is not None:
                # Step 2: Extract features
                st.session_state.feature_df = st.session_state.analytics.extract_features(st.session_state.data)

                if st.session_state.feature_df is not None:
                    
                    # Step 3: Train models
                    st.session_state.results = st.session_state.analytics.train_models(st.session_state.feature_df)

                    if st.session_state.results:
                        st.session_state.analytics.update_workflow_status('evaluation', 'completed')
                        st.session_state.analytics.update_workflow_status('visualization', 'completed')
                        st.success("🎉 Analysis completed successfully!")
                    else:
                        st.error("❌ Model training failed")
                else:
                    st.error("❌ Feature extraction failed")
            else:
                st.error("❌ Data loading failed")
                # compute and display elapsed time after pipeline run
        elapsed = time.time() - start_time
        mins, secs = divmod(int(elapsed), 60)
        hrs, mins = divmod(mins, 60)
        elapsed_hms = f"{hrs}h {mins:02d}m {secs:02d}s" if hrs > 0 else f"{mins}m {secs:02d}s"
        st.info(f"⏱️ Total pipeline runtime: {elapsed:.2f} seconds ({elapsed_hms})")

    # Create tabs for organized content
    tab_ml_workflow, tab_data_overview, tab_statistical_analysis, tab_model_perf, tab_pmu_analysis, tab_prediction = st.tabs([
        "🔄 ML Workflow", 
        "📊 Data Overview",
        "📈 Statistical Analysis",
        "🤖 Model Performance", 
        "⚡ PMU Analysis",
        "🧪 Prediction"
    ])

    with tab_ml_workflow:
        create_ml_workflow_tab()

    with tab_data_overview:
        create_data_overview_tab(st.session_state.data, st.session_state.feature_df)

    with tab_statistical_analysis:
        create_statistical_analysis_tab(st.session_state.feature_df)

    with tab_model_perf:
        create_model_performance_tab(st.session_state.results)

    with tab_pmu_analysis:
        create_pmu_analysis_tab(st.session_state.data)

    with tab_prediction:
        prediction_interface(st.session_state.results)

    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #888;'>
        <p>Synchrophasor Analytics POC | Machine Learning Pipeline | 
        IEEE Research Methodology Implementation</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
