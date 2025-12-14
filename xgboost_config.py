import optuna
import joblib
import json
import gc
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.metrics import f1_score
import warnings

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings('ignore')

def standalone_tuner(mode='single', n_trials=30, sample_size=50000, strategy='balanced'):
    
    sample_bp_str = body_parts_tracked_list[1]
    train_subset = train[train.body_parts_tracked == sample_bp_str]
    bp_list = json.loads(sample_bp_str)
    
    if len(bp_list) > 5:
        bp_list = [b for b in bp_list if b not in drop_body_parts]

    _fps_lookup = (train_subset[['video_id', 'frames_per_second']]
                   .drop_duplicates('video_id')
                   .set_index('video_id')['frames_per_second']
                   .to_dict())

    X_sample_list = []
    y_sample_list = []
    groups_list = []
    
    print(f"Loading sample data for {mode} mode...")
    count_rows = 0
    
    gen_single = (mode == 'single')
    gen_pair = (mode == 'pair')

    for switch, data, meta, label in generate_mouse_data(train_subset, 'train', 
                                                         generate_single=gen_single, 
                                                         generate_pair=gen_pair):
        if switch != mode: 
            continue

        fps_i = _fps_from_meta(meta, _fps_lookup, default_fps=30.0)
        if mode == 'single':
            X_i = transform_single(data, bp_list, fps_i).astype(np.float32)
        else:
            X_i = transform_pair(data, bp_list, fps_i).astype(np.float32)
        
        target_action = None
        for col in label.columns:
            if label[col].sum() > 10:
                target_action = col
                break
        
        if target_action is None: 
            del data, meta, label, X_i
            gc.collect()
            continue 
            
        y_i = label[target_action].fillna(0).astype(int)
        y_i = y_i.reset_index(drop=True)
        
        X_sample_list.append(X_i)
        y_sample_list.append(y_i)
        groups_list.append(meta['video_id'])
        
        count_rows += len(X_i)
        del data, meta, label, X_i
        gc.collect()
        
        if count_rows >= sample_size:
            print(f"Loaded {count_rows} rows")
            break
            
    if len(X_sample_list) == 0:
        print("No valid data found")
        return None

    X = pd.concat(X_sample_list, ignore_index=True)
    y = pd.concat(y_sample_list, ignore_index=True).astype(int)
    groups = pd.concat(groups_list, ignore_index=True)
    
    del X_sample_list, y_sample_list, groups_list
    gc.collect()

    print(f"Dataset: {X.shape}, Positive rate: {y.mean():.3f}, Unique labels: {y.unique()}")
    
    if len(np.unique(y)) < 2:
        print("Data have only 1 class. Cannot run.")
        return None

    def objective(trial):
        if strategy == 'deep':
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 300, 500),
                'learning_rate': trial.suggest_float('learning_rate', 0.02, 0.08, log=True),
                'max_depth': trial.suggest_int('max_depth', 7, 10),
                'min_child_weight': trial.suggest_int('min_child_weight', 2, 5),
                'subsample': trial.suggest_float('subsample', 0.7, 0.9),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.7, 0.9),
                'reg_alpha': trial.suggest_float('reg_alpha', 0.01, 1.0, log=True),
                'reg_lambda': trial.suggest_float('reg_lambda', 0.01, 1.0, log=True),
            }
        elif strategy == 'fast':
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 150, 300),
                'learning_rate': trial.suggest_float('learning_rate', 0.05, 0.15, log=True),
                'max_depth': trial.suggest_int('max_depth', 4, 6),
                'min_child_weight': trial.suggest_int('min_child_weight', 5, 10),
                'subsample': trial.suggest_float('subsample', 0.7, 0.9),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 0.85),
                'reg_alpha': trial.suggest_float('reg_alpha', 0.1, 2.0, log=True),
                'reg_lambda': trial.suggest_float('reg_lambda', 0.1, 2.0, log=True),
            }
        elif strategy == 'regularized':
            # more regularization to prevent overfitting
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 200, 400),
                'learning_rate': trial.suggest_float('learning_rate', 0.03, 0.1, log=True),
                'max_depth': trial.suggest_int('max_depth', 5, 7),
                'min_child_weight': trial.suggest_int('min_child_weight', 3, 8),
                'subsample': trial.suggest_float('subsample', 0.6, 0.85),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 0.85),
                'reg_alpha': trial.suggest_float('reg_alpha', 0.5, 10.0, log=True),
                'reg_lambda': trial.suggest_float('reg_lambda', 0.5, 10.0, log=True),
                'gamma': trial.suggest_float('gamma', 0.1, 1.0),
            }
        else:  # 'balanced'
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 200, 400),
                'learning_rate': trial.suggest_float('learning_rate', 0.03, 0.1, log=True),
                'max_depth': trial.suggest_int('max_depth', 5, 8),
                'min_child_weight': trial.suggest_int('min_child_weight', 3, 8),
                'subsample': trial.suggest_float('subsample', 0.7, 0.9),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.7, 0.9),
                'reg_alpha': trial.suggest_float('reg_alpha', 0.01, 2.0, log=True),
                'reg_lambda': trial.suggest_float('reg_lambda', 0.01, 2.0, log=True),
            }
        
        # Fixed params
        params.update({
            'tree_method': XGB_TREE_METHOD, 
            'device': XGB_DEVICE,
            'verbosity': 0,
            'random_state': 43,
        })
        
        kf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        scores = []
        
        for i, (tr_idx, val_idx) in enumerate(kf.split(X, y, groups=groups)):
            if i >= 2: break 
            
            X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
            y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]
            
            if len(np.unique(y_tr)) < 2:
                continue
            
            model = XGBClassifier(**params)
            model.fit(X_tr, y_tr, verbose=False)
            
            try:
                y_prob = model.predict_proba(X_val)
                if y_prob.shape[1] == 2:
                    y_pred = (y_prob[:, 1] >= 0.5).astype(int)
                else:
                    y_pred = np.zeros(len(y_val), dtype=int)
            except Exception:
                y_pred = model.predict(X_val).astype(int)
            
            y_val_int = y_val.astype(int)
            
            scores.append(f1_score(y_val_int, y_pred, zero_division=0))
            
            del model
            gc.collect()
        
        if len(scores) == 0:
            return 0.0
            
        return np.mean(scores)

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"\n BEST RESULT FOR {mode.upper()} - {strategy.upper()} (F1: {study.best_value:.4f})")
    print("\nBest Parameters:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")
    
    return study.best_params

best_params = standalone_tuner(mode='single', n_trials=30, strategy='fast')