from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
import pandas as pd
import numpy as np

def perform_feature_selection(df):
    X_train = df.drop(columns=['label', 'application'])
    y_train = df['label']

    # Step 1: Train Random Forest on all 194 features
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)

    # Step 2: Get feature importances with percentages
    importances = pd.Series(rf.feature_importances_, index=X_train.columns)
    importances_sorted = importances.sort_values(ascending=False)

    # Convert to percentages
    importances_percent = (importances_sorted * 100).round(2)

    # Display top 10 most important features
    print("=" * 60)
    print("TOP 10 MOST IMPORTANT FEATURES")
    print("=" * 60)
    for i, (feature, importance) in enumerate(importances_percent.head(10).items(), 1):
        print(f"{i:2d}. {feature:40s} : {importance:6.2f}%")
    print("=" * 60)

    # Step 3: Automated selection using SelectFromModel
    # This keeps features above median importance
    selector = SelectFromModel(rf, threshold='median', prefit=True)
    selected_features = X_train.columns[selector.get_support()]

    print(f"\n✅ Selected {len(selected_features)} features from {X_train.shape[1]}")
    print(f"   Total importance captured: {importances_percent[selected_features].sum():.2f}%\n")

    to_drop = check_multicollinearity(df, selected_features)
    print(f"Dropping {len(to_drop)} features due to multicollinearity: {to_drop}")
    final_features = [f for f in selected_features if f not in to_drop]
    print(f"Final selected features count: {len(final_features)}")

    return list(final_features), importances_percent

def check_multicollinearity(df, features, threshold=0.9):
    corr_matrix = df[features].corr().abs()
    upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

    to_drop = [column for column in upper_tri.columns if any(upper_tri[column] > threshold)]
    return to_drop
