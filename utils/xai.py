import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

def explain_prediction(model_name, model, scaler, patient_record, features, dataset):
    """
    Computes a localized explanation of the prediction for a specific patient.
    Returns feature contributions (positive = increases risk, negative = decreases risk)
    and a Plotly figure representing a waterfall chart of the explanation.
    """
    # 1. Convert patient record to standardized feature format
    df_patient = pd.DataFrame([patient_record])[features]
    patient_scaled = scaler.transform(df_patient)[0]
    
    # 2. Get baseline values from dataset
    # We compare the patient to the median of the dataset
    dataset_features = dataset[features]
    median_scaled = scaler.transform(dataset_features.median().to_frame().T)[0]
    
    # Difference from the average/median clinical profile
    diff = patient_scaled - median_scaled
    
    contributions = {}
    
    # 3. Model-specific weight calculations
    if model_name == "Logistic Regression" and hasattr(model, "coef_"):
        weights = model.coef_[0]
        for i, feat in enumerate(features):
            contributions[feat] = float(weights[i] * diff[i])
            
    elif model_name == "SVM" and hasattr(model, "coef_") and model.kernel == "linear":
        weights = model.coef_[0]
        for i, feat in enumerate(features):
            contributions[feat] = float(weights[i] * diff[i])
            
    else:
        # For non-linear models (RF, XGBoost, SVM RBF):
        # We estimate contribution as: diff * importance * correlation_direction
        # Determine correlation direction of each feature with target globally
        correlations = dataset[features].corrwith(dataset.iloc[:, -1])
        
        # Get feature importances from the model package
        # If not present, default to uniform importance
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        else:
            importances = np.ones(len(features)) / len(features)
            
        for i, feat in enumerate(features):
            direction = 1 if correlations[feat] >= 0 else -1
            contributions[feat] = float(diff[i] * importances[i] * direction * 4.0) # scaled for visibility
            
    # Normalize contributions so they represent relative score impact
    total_abs = sum(abs(v) for v in contributions.values())
    if total_abs > 0:
        # scale contributions to fit inside a logical risk percentage change
        contributions = {k: (v / total_abs) * 50.0 for k, v in contributions.items()}
    else:
        contributions = {k: 0.0 for k in features}
        
    # 4. Generate Waterfall Chart
    sorted_features = sorted(contributions.items(), key=lambda x: abs(x[1]), reverse=True)
    top_features = sorted_features[:10] # Show top 10 contributing factors
    
    feat_names = [f[0].replace('_', ' ') for f in top_features]
    feat_vals = [f[1] for f in top_features]
    
    # Compute cumulative values for waterfall formatting
    # Starting base risk is 50%
    base_val = 50.0
    cumulative_vals = [base_val]
    for val in feat_vals:
        cumulative_vals.append(cumulative_vals[-1] + val)
        
    fig = go.Figure(go.Waterfall(
        name="Risk Contribution",
        orientation="v",
        measure=["relative"] * len(feat_names),
        x=feat_names,
        text=[f"{v:+.1f}%" for v in feat_vals],
        y=feat_vals,
        connector={"line": {"color": "rgba(99, 102, 241, 0.4)"}},
        decreasing={"marker": {"color": "#10b981"}}, # green for risk reduction
        increasing={"marker": {"color": "#f43f5e"}}, # red for risk increase
    ))
    
    fig.update_layout(
        title={
            'text': "Feature Contribution (Impact on Risk Probability)",
            'font': {'size': 16, 'color': '#cbd5e1'}
        },
        showlegend=False,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color="#cbd5e1"),
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', title="Risk Score Shift (%)")
    )
    
    return contributions, fig
