import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, classification_report
import joblib

def generate_synthetic_data(n_samples=1000):
    np.random.seed(42)
    
    # Features
    age = np.random.randint(18, 70, n_samples)
    tenure = np.random.randint(1, 72, n_samples) # months
    monthly_charges = np.random.uniform(20.0, 120.0, n_samples)
    contract_type = np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples)
    tech_support = np.random.choice(['Yes', 'No', 'No internet service'], n_samples)
    
    # Introduce some logic for churn
    # Higher churn for month-to-month, low tenure, high charges, no tech support
    churn_prob = np.zeros(n_samples)
    churn_prob += np.where(contract_type == 'Month-to-month', 0.3, 0.0)
    churn_prob += np.where(tenure < 12, 0.2, 0.0)
    churn_prob += np.where(monthly_charges > 80, 0.1, 0.0)
    churn_prob += np.where(tech_support == 'No', 0.1, 0.0)
    
    # Normalize probabilities and add noise
    churn_prob = np.clip(churn_prob + np.random.normal(0, 0.1, n_samples), 0, 1)
    
    churn = (np.random.rand(n_samples) < churn_prob).astype(int)
    
    df = pd.DataFrame({
        'Age': age,
        'Tenure': tenure,
        'MonthlyCharges': monthly_charges,
        'Contract': contract_type,
        'TechSupport': tech_support,
        'Churn': churn
    })
    return df

def main():
    print("Generating synthetic data...")
    df = generate_synthetic_data()
    
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    
    # Define categorical and numerical columns
    categorical_cols = ['Contract', 'TechSupport']
    numerical_cols = ['Age', 'Tenure', 'MonthlyCharges']
    
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Create preprocessing pipeline
    from sklearn.preprocessing import OneHotEncoder
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_cols),
            ('cat', OneHotEncoder(drop='first'), categorical_cols)
        ])
    
    # Create full pipeline
    model_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
    ])
    
    print("Training model...")
    model_pipeline.fit(X_train, y_train)
    
    print("Evaluating model...")
    y_pred = model_pipeline.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Save the model
    model_filename = 'model.joblib'
    joblib.dump(model_pipeline, model_filename)
    print(f"Model saved to {model_filename}")

if __name__ == "__main__":
    main()
