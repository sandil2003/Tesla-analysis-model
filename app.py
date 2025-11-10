from flask import Flask, render_template, request, jsonify
import pandas as pd
import pickle
import os
import numpy as np

app = Flask(__name__)

# Load the model and encoders
MODEL_PATH = 'models/tesla_co2_rf_model.pkl'
with open(MODEL_PATH, 'rb') as f:
    model_artifacts = pickle.load(f)

model = model_artifacts['model']
label_encoders = model_artifacts['label_encoders']
feature_columns = model_artifacts['feature_columns']
performance_metrics = model_artifacts['performance_metrics']
feature_importance = pd.DataFrame(model_artifacts['feature_importance']).sort_values('Importance', ascending=False)

# Load dataset for dropdown options
df = pd.read_csv('tesla_deliveries_dataset_2015_2025.csv')

@app.route('/')
def home():
    """Home page with prediction form"""
    return render_template('index.html',
                         regions=sorted(df['Region'].unique()),
                         models=sorted(df['Model'].unique()),
                         source_types=sorted(df['Source_Type'].unique()))

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction request"""
    try:
        # Get form data
        data = request.json
        
        # Create input dataframe
        input_data = pd.DataFrame([{
            'Year': int(data['year']),
            'Month': int(data['month']),
            'Region': data['region'],
            'Model': data['model'],
            'Source_Type': data['source_type'],
            'Estimated_Deliveries': float(data['estimated_deliveries']),
            'Battery_Capacity_kWh': float(data['battery_capacity']),
            'Range_km': float(data['range_km']),
            'Charging_Stations': int(data['charging_stations'])
        }])
        
        # Encode categorical variables
        for col in ['Region', 'Model', 'Source_Type']:
            if col in label_encoders:
                input_data[col] = label_encoders[col].transform(input_data[col])
        
        # Make prediction
        prediction = model.predict(input_data)[0]
        
        # Calculate confidence interval (approximate)
        predictions_all = []
        for estimator in model.estimators_[:10]:  # Use first 10 trees for speed
            predictions_all.append(estimator.predict(input_data)[0])
        
        std_pred = np.std(predictions_all)
        lower_bound = prediction - 1.96 * std_pred
        upper_bound = prediction + 1.96 * std_pred
        
        return jsonify({
            'success': True,
            'prediction': round(prediction, 2),
            'lower_bound': round(lower_bound, 2),
            'upper_bound': round(upper_bound, 2),
            'confidence_interval': f"{round(lower_bound, 2)} - {round(upper_bound, 2)}"
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/analytics')
def analytics():
    """Analytics dashboard with model performance and data insights"""
    # Calculate dataset statistics
    stats = {
        'total_records': len(df),
        'total_deliveries': int(df['Estimated_Deliveries'].sum()),
        'total_co2_saved': round(df['CO2_Saved_tons'].sum(), 2),
        'avg_price': round(df['Avg_Price_USD'].mean(), 2),
        'date_range': f"{df['Year'].min()}-{df['Year'].max()}"
    }
    
    # Top models by deliveries
    top_models = df.groupby('Model')['Estimated_Deliveries'].sum().sort_values(ascending=False).head(5)
    
    # Top regions by deliveries
    top_regions = df.groupby('Region')['Estimated_Deliveries'].sum().sort_values(ascending=False).head(5)
    
    # Yearly trends
    yearly_trends = df.groupby('Year').agg({
        'Estimated_Deliveries': 'sum',
        'CO2_Saved_tons': 'sum',
        'Avg_Price_USD': 'mean'
    }).round(2)
    
    return render_template('analytics.html',
                         stats=stats,
                         metrics=performance_metrics,
                         feature_importance=feature_importance.head(10).to_dict('records'),
                         top_models=top_models.to_dict(),
                         top_regions=top_regions.to_dict(),
                         yearly_trends=yearly_trends.to_dict('index'))

@app.route('/about')
def about():
    """About page with model information"""
    model_info = {
        'model_type': 'Random Forest Regressor',
        'target_variable': 'CO2_Saved_tons',
        'n_estimators': model.n_estimators,
        'max_depth': model.max_depth,
        'training_date': model_artifacts['training_date'],
        'features': feature_columns
    }
    
    return render_template('about.html',
                         model_info=model_info,
                         metrics=performance_metrics)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
