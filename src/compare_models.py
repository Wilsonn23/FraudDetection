import pandas as pd
import numpy as np
import sys
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import time

# Add src to path to import models if run from src
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from models.dtl_cart import DecisionTreeCART
    from models.dtl_c45 import DecisionTreeC45
    from models.logistic import LogisticRegression
except ImportError:
    # Fallback if run from root
    sys.path.append(os.path.join(os.getcwd(), 'src'))
    from models.dtl_cart import DecisionTreeCART
    from models.dtl_c45 import DecisionTreeC45
    from models.logistic import LogisticRegression

def create_features(df):
    """Create engineered features based on logreg notebook"""
    df = df.copy()
    
    # 1. Transaction Amount Features
    # Avoid division by zero
    if 'avg_transaction_amount' in df.columns:
        df['avg_transaction_amount'] = df['avg_transaction_amount'].fillna(df['avg_transaction_amount'].mean())
    if 'std_transaction_amount' in df.columns:
        df['std_transaction_amount'] = df['std_transaction_amount'].fillna(df['std_transaction_amount'].mean())
    
    if 'transaction_amount' in df.columns and 'avg_transaction_amount' in df.columns:
        df['transaction_to_avg_ratio'] = df['transaction_amount'] / (df['avg_transaction_amount'] + 1e-6)
        if 'std_transaction_amount' in df.columns:
            df['transaction_deviation'] = (df['transaction_amount'] - df['avg_transaction_amount']) / (df['std_transaction_amount'] + 1e-6)
            df['is_high_transaction'] = (df['transaction_amount'] > df['avg_transaction_amount'] + 2 * df['std_transaction_amount']).astype(int)
    
    # 2. Activity Pattern Features
    if 'transactions_last_24h' in df.columns:
        df['transactions_last_24h'] = df['transactions_last_24h'].fillna(0)
    if 'transactions_last_1h' in df.columns:
        df['transactions_last_1h'] = df['transactions_last_1h'].fillna(0)
    
    if 'transactions_last_24h' in df.columns and 'transactions_last_1h' in df.columns:
        df['activity_intensity'] = df['transactions_last_1h'] + 0.1 * df['transactions_last_24h']
        df['unusual_activity'] = ((df['transactions_last_1h'] > 2) | (df['transactions_last_24h'] > 10)).astype(int)
    
    # Simple imputation for risk scores before combining
    risk_cols = ['ip_risk_score', 'merchant_risk', 'country_risk', 'device_trust_score']
    for col in risk_cols:
        if col in df.columns:
             df[col] = df[col].fillna(df[col].mean())

    if all(c in df.columns for c in ['ip_risk_score', 'merchant_risk', 'country_risk']):
        df['combined_risk'] = df['ip_risk_score'] + df['merchant_risk'] + df['country_risk']
        df['is_high_risk'] = ((df['ip_risk_score'] > 0.7) | (df['merchant_risk'] > 0.5) | (df['country_risk'] > 0.5)).astype(int)
    
    if 'device_trust_score' in df.columns:
        df['trust_deficit'] = 1 - df['device_trust_score']
    
    return df

def main():
    print("Loading data...")
    # Adjust path assuming running from src/ or root
    # Try multiple paths
    possible_paths = [
        '../Datasets/train.csv',
        'Datasets/train.csv',
        'd:/TUBES-2-IF3070---Natural-Stupidity-27-/Datasets/train.csv'
    ]
    
    train_path = None
    for p in possible_paths:
        if os.path.exists(p):
            train_path = p
            break
            
    if not train_path:
        print(f"Error: Could not find train.csv in {possible_paths}")
        return

    print(f"Found dataset at {train_path}")
    df = pd.read_csv(train_path)
    
    # Sampling for speed (Python implementations are slow)
    # SAMPLE_SIZE = 2000
    # print(f"Subsampling {SAMPLE_SIZE} rows for faster execution...")
    # if len(df) > SAMPLE_SIZE:
    #     df = df.sample(n=SAMPLE_SIZE, random_state=42)

    print("Preprocessing...")
    target = 'is_fraud'
    drop_cols = ['ID', 'transaction_id', 'user_id']
    cat_features = ['device_type', 'device_os', 'transaction_type', 'merchant_category', 'gender', 'country']
    
    df = create_features(df)
    
    X = df.drop(columns=drop_cols + [target], errors='ignore')
    y = df[target]

    # Identify numeric columns
    num_features = [c for c in X.columns if c not in cat_features]

    # Preprocessing Pipeline
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False, drop='first'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, num_features),
            ('cat', categorical_transformer, cat_features)
        ],
        verbose_feature_names_out=False
    )
    
    print("Fitting preprocessor...")
    X_processed = preprocessor.fit_transform(X)
    print(f"Processed feature shape: {X_processed.shape}")
    
    # Split
    X_train, X_val, y_train, y_val = train_test_split(X_processed, y, test_size=0.2, random_state=42, stratify=y)
    
    # Convert to DataFrame/Series for models that expect pandas (though arrays work too)
    X_train_pd = pd.DataFrame(X_train)
    X_val_pd = pd.DataFrame(X_val)
    y_train_pd = pd.Series(y_train.values)
    y_val_pd = pd.Series(y_val.values)

    # Models
    models = {
        "LogReg_Default_Momentum": LogisticRegression(learning_rate=0.01, iterations=1000, lambda_param=0.01, momentum=0.9),
        "LogReg_No_Momentum": LogisticRegression(learning_rate=0.01, iterations=1000, lambda_param=0.01, momentum=0.0, decay_rate=0.0),
        "LogReg_LowLR_Momentum": LogisticRegression(learning_rate=0.001, iterations=1000, lambda_param=0.01, momentum=0.9),
        "DecisionTreeC45": DecisionTreeC45(max_depth=5, min_samples=10),
        "DecisionTreeCART": DecisionTreeCART(max_depth=5, min_samples=10, regression=False)
    }

    results = []

    for name, model in models.items():
        print(f"\nTraining {name}...")
        start_time = time.time()
        try:
            # LogisticRegression expects numpy arrays
            if "LogReg" in name:
                model.fit(X_train_pd.values, y_train_pd.values)
            else:
                model.fit(X_train_pd, y_train_pd)
            
            train_time = time.time() - start_time
            print(f"Training completed in {train_time:.2f}s")
            
            print(f"Predicting probabilities...")
            
            if "LogReg" in name:
                y_pred_proba = model.predict_proba(X_val_pd.values)
            else:
                y_pred_proba = model.predict_proba(X_val_pd)
            
            # extract probability of positive class (1)
            pos_probs = None
            if hasattr(y_pred_proba, 'shape') and y_pred_proba.ndim == 2:
                 if y_pred_proba.shape[1] == 2:
                     pos_probs = y_pred_proba[:, 1]
                 elif y_pred_proba.shape[1] > 2:
                     # Check which index is class 1
                     # Assuming class 1 is at index 1 for binary 0,1
                     pos_probs = y_pred_proba[:, 1]
                 else:
                     pos_probs = y_pred_proba.ravel()
            else:
                 pd_probs = pd.DataFrame(y_pred_proba)
                 pos_probs = pd_probs.iloc[:, 1].values
            
            # Handle NaN
            if np.isnan(pos_probs).any():
                print("Warning: NaNs in split probabilities, filling with 0")
                pos_probs = np.nan_to_num(pos_probs)

            auc = roc_auc_score(y_val, pos_probs)
            ll = log_loss(y_val, pos_probs)
            
            print(f"{name} Results: AUC = {auc:.4f}, LogLoss = {ll:.4f}")
            results.append({"Model": name, "AUC": auc, "LogLoss": ll, "Time": train_time})
            
        except Exception as e:
            print(f"Error training {name}: {e}")
            import traceback
            traceback.print_exc()

    print("\n=== Final Comparison ===")
    results_df = pd.DataFrame(results)
    if not results_df.empty:
        print(results_df.sort_values("AUC", ascending=False))
    
if __name__ == "__main__":
    main()
