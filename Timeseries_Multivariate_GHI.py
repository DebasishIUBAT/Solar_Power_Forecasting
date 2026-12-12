# ==========================================================
# Advanced ML Pipeline for Time Series Prediction of GHI
# Optimized for Runtime and Robustness
# ==========================================================

# -------------------- Imports ----------------------------
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import BayesianRidge
from sklearn.feature_selection import VarianceThreshold

import xgboost as xgb
import lightgbm as lgb

import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import LSTM, Dense, Conv1D, MaxPooling1D, Flatten, Input
from tensorflow.keras.optimizers import Adam

import skfuzzy as fuzz
from scipy.spatial.distance import cdist

import os, glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from skopt import gp_minimize
from skopt.space import Real, Integer
from skopt.utils import use_named_args

from outlier_removal import remove_outliers_iqr, remove_outliers_zscore, remove_outliers_stl

# -------------------- Utilities -------------------------
def create_dataset(dataset, npast, nfuture):
    X, Y = [], []
    for i in range(npast, len(dataset) - nfuture + 1):
        X.append(dataset[i - npast:i, :])
        Y.append(dataset[i:i + nfuture, -1])
    return np.array(X), np.array(Y)

def flatten(x):
    return x.reshape(x.shape[0],-1)

def compute_metrics(y_true, y_pred):
    return {
        'MAE': mean_absolute_error(y_true, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
        'R2': r2_score(y_true, y_pred)
    }
def compute_target(df, target_type):
    if target_type == 'GHI':
        return df['GHI'].copy()
    elif target_type == 'CMF':
        return (df['GHI'] / df['Clearsky GHI']).copy()
    elif target_type == 'DELTA_GH':
        return (df['Clearsky GHI'] - df['GHI']).copy()
    else:
        raise ValueError(f"Unknown TARGET_TYPE: {target_type}")

DAYLIGHT_THRESHOLD = 10  # W/m^2

def filter_daylight(df, threshold=DAYLIGHT_THRESHOLD):
    if 'Clearsky GHI' not in df.columns:
        return df
    return df[df['Clearsky GHI'] > threshold].reset_index(drop=True)

def estimate_daily_period(df, day_indicator_col='Clearsky GHI', threshold=DAYLIGHT_THRESHOLD):
    if day_indicator_col not in df.columns:
        return None
    is_day = df[day_indicator_col] > threshold
    block_id = (is_day != is_day.shift()).cumsum()
    day_lengths = df[is_day].groupby(block_id[is_day]).size()
    if day_lengths.empty:
        return None
    return int(round(day_lengths.mean()))

# -------------------- Parameters ------------------------
feature_selection_modes=['selected', 'pca']
outlier_methods = ['none', 'iqr', 'zscore', 'stl']

imputers = {
    'mean': SimpleImputer(strategy='mean'),
    'knn': KNNImputer(n_neighbors=5),
    'iterative': IterativeImputer(estimator=BayesianRidge(), random_state=42)
}
iqr_multiplier, z_thresh, stl_period = 1.5, 3.5, 24

data_folder = r'E:\03. Research & Thesis\Article Writing\08. ML\Article 7\Tropical (Aw)\Spring'
xlsx_files = glob.glob(os.path.join(data_folder, 'Spring20*_Chennai.xlsx'))

npast, nfuture = 60, 3
all_predictions = []
all_results_global = []
optimization_comparison = []

# -------------------- Representative Dataset for Bayesian Optimization ------------------------
REP_FILE = xlsx_files[0]  # representative file
df_rep = pd.read_excel(REP_FILE).dropna()
df_rep = filter_daylight(df_rep)
#feature_cols = [c for c in df_rep.columns if c != 'GHI']
FEATURES = ['Cloud Type', 'Ozone', 'Solar Zenith Angle', 'Precipitable Water',
            'Temperature', 'Relative Humidity', 'Pressure', 'Wind Direction', 'Wind Speed']

# ==========================================================
# Target Variable Selection
# ==========================================================
TARGET_TYPE = 'GHI'
#TARGET_TYPE = 'CMF'
#TARGET_TYPE = 'DELTA_GH'
TARGET_LABEL = {
    'GHI'      : 'Global Horizontal Irradiance',
    'CMF'      : 'Cloud Modification Factor',
    'DELTA_GH' : 'Residual Irradiance'
}
print(f"[INFO] Forecast Target : {TARGET_LABEL[TARGET_TYPE]}")

feature_cols = [c for c in FEATURES if c in df_rep.columns]
X_rep = df_rep[feature_cols]
y_rep = compute_target(df_rep, TARGET_TYPE)
scaler_X, scaler_y = StandardScaler(), StandardScaler()
X_scaled = scaler_X.fit_transform(X_rep)
y_scaled = scaler_y.fit_transform(y_rep.values.reshape(-1,1))
data_scaled = np.hstack([X_scaled, y_scaled])

trainX_seq, trainY_seq = create_dataset(data_scaled, npast, nfuture)
train_size = int(0.7*len(trainX_seq))
trainX, valX = trainX_seq[:train_size], trainX_seq[train_size:]
trainY, valY = trainY_seq[:train_size], trainY_seq[train_size:]

# -------------------- Bayesian Optimization ------------------------
# --- Hybrid LSTM + XGBoost ---
lstm_xgb_space = [
    Integer(80, 200, name='n_estimators'),
    Real(0.03, 0.15, prior='log-uniform', name='learning_rate')
]

@use_named_args(lstm_xgb_space)
def lstm_xgb_objective(n_estimators, learning_rate):
    lstm_model = Sequential([
        Input(shape=(trainX.shape[1], trainX.shape[2])),
        LSTM(64, activation='relu'),
        Dense(nfuture)
    ])
    lstm_model.compile(optimizer='adam', loss='mse')
    lstm_model.fit(trainX, trainY, epochs=10, verbose=0)

    lstm_train_feat = lstm_model.predict(trainX)
    lstm_val_feat = lstm_model.predict(valX)

    xgb_model = MultiOutputRegressor(xgb.XGBRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        objective='reg:squarederror',
        random_state=42
    ))
    xgb_model.fit(lstm_train_feat, trainY)
    preds = xgb_model.predict(lstm_val_feat)

    return np.sqrt(mean_squared_error(valY, preds))

print("[INFO] Running Bayesian Optimization for Hybrid LSTM + XGBoost...")
res_lstm_xgb = gp_minimize(lstm_xgb_objective, lstm_xgb_space, n_calls=50,random_state=42)
BEST_LSTM_XGB = {'n_estimators': res_lstm_xgb.x[0], 'learning_rate': res_lstm_xgb.x[1]}

# --- Hybrid CNN + SVR ---
cnn_svr_space = [
    Real(1.0, 30.0, prior='log-uniform', name='C'),
    Real(1e-4, 0.02, prior='log-uniform', name='gamma')
]

@use_named_args(cnn_svr_space)
def cnn_svr_objective(C, gamma):
    inp = Input(shape=(trainX.shape[1], trainX.shape[2]))
    x = Conv1D(64, 3, activation='relu')(inp)
    x = MaxPooling1D(2)(x)
    x = Flatten()(x)
    cnn_model = Model(inp, x)

    train_feat = cnn_model.predict(trainX)
    val_feat = cnn_model.predict(valX)

    svr_model = MultiOutputRegressor(SVR(C=C, gamma=gamma))
    svr_model.fit(train_feat, trainY)
    preds = svr_model.predict(val_feat)
    return np.sqrt(mean_squared_error(valY, preds))

print("[INFO] Running Bayesian Optimization for Hybrid CNN + SVR...")
res_cnn_svr = gp_minimize(cnn_svr_objective, cnn_svr_space, n_calls=50,random_state=42)
BEST_CNN_SVR = {'C': res_cnn_svr.x[0], 'gamma': res_cnn_svr.x[1]}

# --- Fuzzy Regression ---
fuzzy_space = [
    Integer(2, 6, name='c'),
    Real(1.5, 2.2, name='m'),
    Integer(50, 300, name='n_estimators'),
    Real(0.01, 0.2, prior='log-uniform', name='learning_rate')
]

@use_named_args(fuzzy_space)
def fuzzy_objective(c, m, n_estimators, learning_rate):
    X_train_flat = trainX.reshape(trainX.shape[0], -1)
    cntr, u_train, *_ = fuzz.cluster.cmeans(X_train_flat.T, c=c, m=m, error=0.005, maxiter=1000)
    u_train = u_train.T
    X_train_fuzzy = np.hstack((X_train_flat, u_train))
    model = MultiOutputRegressor(xgb.XGBRegressor(objective='reg:squarederror',n_estimators=n_estimators,learning_rate=learning_rate, random_state=42))
    model.fit(X_train_fuzzy, trainY)

    valX_flat = valX.reshape(valX.shape[0], -1)
    dist = cdist(valX_flat, cntr)
    u_val = dist ** (-2/(m-1))
    u_val /= u_val.sum(axis=1, keepdims=True)
    val_fuzzy = np.hstack((valX_flat, u_val))
    preds = model.predict(val_fuzzy)
    return np.sqrt(mean_squared_error(valY, preds))

print("[INFO] Running Bayesian Optimization for Fuzzy Regression...")
res_fuzzy = gp_minimize(fuzzy_objective, fuzzy_space, n_calls=50,random_state=42)
BEST_FUZZY = {'c': res_fuzzy.x[0], 'm': res_fuzzy.x[1], 'n_estimators': res_fuzzy.x[2],'learning_rate': res_fuzzy.x[3]}

# -------------------- Main Experiment Loop ------------------------
for fsm in feature_selection_modes:
    output_folder = os.path.join(data_folder,TARGET_TYPE,fsm)
    os.makedirs(output_folder, exist_ok=True)

    for om in outlier_methods:
        for file in xlsx_files:

            filename = os.path.basename(file)
            print(f"[INFO] Processing: {filename} | FS={fsm} | Outlier={om}")

            df = pd.read_excel(file).dropna()
            daily_period = estimate_daily_period(df) or stl_period  # falls back to 24 only if detection fails

            df = filter_daylight(df)
            if df.empty:
                print(f"[WARNING] File {filename} empty after daylight filtering")
                continue

            df['TARGET'] = compute_target(df, TARGET_TYPE)

            exclude_cols = [c for c in ['TARGET', 'GHI'] if c in df.columns]

            if om == 'iqr':
                df = remove_outliers_iqr(df, df.columns.drop(exclude_cols), multiplier=iqr_multiplier)
            elif om == 'zscore':
                df = remove_outliers_zscore(df, df.columns.drop(exclude_cols), z_thresh=z_thresh)
            elif om == 'stl':
                df = remove_outliers_stl(df, 'TARGET', period=daily_period, z_thresh=z_thresh)

            if df.empty:
                print(f"[WARNING] File {filename} empty after outlier removal")
                continue

           # X, y = df.drop(columns='GHI'), df['GHI']
            X = df[[c for c in FEATURES if c in df.columns]].copy()
            y = df['TARGET'].copy()

            # ----------- Feature Selection ----------------
           # selector = VarianceThreshold(0.0)
           # selector.fit(X)
           # X = X.iloc[:, selector.get_support()]
            selected_features = [c for c in FEATURES if c in X.columns]
            X = X[selected_features]
            # ----------- Collect ALL metrics for this file -----------
            all_metrics = []
            # ----------- Imputation ----------------
            for imp_name, imputer in imputers.items():

                X_imp = pd.DataFrame(
                    imputer.fit_transform(X),
                    columns=X.columns,
                    index=X.index
                )
                # -------------------------------
                # Feature Mode
                # -------------------------------
                if fsm == 'selected':
                    X_final = X_imp
                elif fsm == 'pca':
                    scaler_temp = StandardScaler()
                    Xs = scaler_temp.fit_transform(X_imp)
                    pca = PCA(n_components=0.95,svd_solver='full')

                    X_final = pca.fit_transform(Xs)

                # ---------------------------------
                # Create sequences FIRST (no scaling)
                # ---------------------------------
                data_raw = np.hstack([X_final, y.values.reshape(-1, 1)])
                X_seq, y_seq = create_dataset(data_raw, npast, nfuture)

                if len(X_seq) < npast + nfuture + 20:
                    continue

                # ---------------------------------
                # Split
                # ---------------------------------
                train_size = int(0.7 * len(X_seq))
                val_size = int(0.15 * len(X_seq))

                trainX = X_seq[:train_size]
                valX = X_seq[train_size:train_size + val_size]
                testX = X_seq[train_size + val_size:]

                trainY = y_seq[:train_size]
                valY = y_seq[train_size:train_size + val_size]
                testY = y_seq[train_size + val_size:]

                # ---------------------------------
                # Scale (fit ONLY on train)
                # ---------------------------------
                scaler_X = StandardScaler()
                scaler_y = StandardScaler()

                # reshape for scaling
                trainX_2d = trainX.reshape(-1, trainX.shape[-1])
                valX_2d = valX.reshape(-1, valX.shape[-1])
                testX_2d = testX.reshape(-1, testX.shape[-1])

                # fit only on train
                scaler_X.fit(trainX_2d)
                scaler_y.fit(trainY.reshape(-1, 1))

                # transform
                trainX = scaler_X.transform(trainX_2d).reshape(trainX.shape)
                valX = scaler_X.transform(valX_2d).reshape(valX.shape)
                testX = scaler_X.transform(testX_2d).reshape(testX.shape)

                trainY = scaler_y.transform(trainY.reshape(-1, 1)).reshape(trainY.shape)
                valY = scaler_y.transform(valY.reshape(-1, 1)).reshape(valY.shape)
                testY = scaler_y.transform(testY.reshape(-1, 1)).reshape(testY.shape)

                # ----------- Flatten ----------------
                def flatten(X): return X.reshape(X.shape[0], -1)

                trainX_f = flatten(trainX)
                valX_f = flatten(valX)
                testX_f = flatten(testX)

                # ----------- Models ----------------
                models = {
                    'XGBoost': MultiOutputRegressor(xgb.XGBRegressor(n_estimators=100, random_state=42)),
                    'LightGBM': MultiOutputRegressor(lgb.LGBMRegressor(n_estimators=100, random_state=42)),
                    'SVR': MultiOutputRegressor(SVR()),
                    'MLP': MultiOutputRegressor(MLPRegressor(hidden_layer_sizes=(100,),max_iter=500,random_state=42)),
                    'RandomForest': MultiOutputRegressor(RandomForestRegressor(n_estimators=25, max_depth=10,random_state=42))
                }

                for name, model in models.items():

                  # ---------------- Train Multi-Output Model ----------------
                    model.fit(trainX_f, trainY)
                  # ---------------- Predict ----------------
                    val_pred = model.predict(valX_f)
                    test_pred = model.predict(testX_f)
                  # Safety check
                    if val_pred.ndim == 1:
                        val_pred = val_pred.reshape(-1, 1)

                    if test_pred.ndim == 1:
                        test_pred = test_pred.reshape(-1, 1)

                      # ================================
                      # Store predictions (TEST ONLY)
                      # ================================
                    for i in range(len(testY)):
                        for h in range(nfuture):
                            all_predictions.append({
                                'File': filename,
                                'Season': os.path.basename(data_folder),
                                'SampleID': i,
                                'FeatureSelection': fsm,
                                'OutlierMethod': om,
                                'Imputer': imp_name,
                                'Model': name,
                                'Horizon': h + 1,
                                'Actual': testY[i, h],
                                'Predicted': test_pred[i, h]
                        })

                    # ---------------- Horizon-wise Metrics ----------------
                    for h in range(nfuture):

                        all_metrics.append({
                            'File': filename,
                            'Season': os.path.basename(data_folder),
                            'FeatureSelection': fsm,
                            'OutlierMethod': om,
                            'Imputer': imp_name,
                            'Model': name,
                            'Horizon': h + 1,

                            # Validation Metrics
                            'Val_MAE': mean_absolute_error(valY[:,h],val_pred[:,h]),
                            'Val_RMSE': np.sqrt(mean_squared_error(valY[:,h],val_pred[:,h])),
                            'Val_R2': r2_score(valY[:,h],val_pred[:,h]),

                             # Test Metrics
                            'Test_MAE': mean_absolute_error(testY[:,h],test_pred[:,h]),
                            'Test_RMSE': np.sqrt(mean_squared_error(testY[:,h],test_pred[:,h])),
                            'Test_R2': r2_score(testY[:,h],test_pred[:,h])
                        })

                # ===============================================
                # Hybrid LSTM-XGB
                # ===============================================
                lstm = Sequential([Input(shape=(trainX.shape[1], trainX.shape[2])),
                    LSTM(64), Dense(nfuture)
                ])

                lstm.compile(optimizer='adam',loss='mse')
                lstm.fit(trainX,trainY,epochs=20,verbose=0)
                tr_feat = lstm.predict(trainX)
                val_feat = lstm.predict(valX)
                test_feat = lstm.predict(testX)

                xgb_default = MultiOutputRegressor(xgb.XGBRegressor(n_estimators=100,learning_rate=0.1,
                                            objective='reg:squarederror', random_state=42))

                xgb_default.fit(tr_feat, trainY)
                val_pred_def = xgb_default.predict(val_feat)
                rmse_def = np.sqrt(mean_squared_error(valY, val_pred_def))

                hxgb = MultiOutputRegressor(xgb.XGBRegressor(**BEST_LSTM_XGB,objective='reg:squarederror'))
                hxgb.fit(tr_feat, trainY)
                val_pred_h = hxgb.predict(val_feat)
                test_pred_h = hxgb.predict(test_feat)

                rmse_opt = np.sqrt(mean_squared_error(valY, val_pred_h))
                improvement = 100 * (rmse_def - rmse_opt) / (rmse_def + 1e-8)

                optimization_comparison.append({
                    'File': filename,
                    'Season': os.path.basename(data_folder),
                    'Model': 'Hybrid_LSTM_XGB',
                    'RMSE_Default': rmse_def,
                    'RMSE_Optimized': rmse_opt,
                    'Improvement_%': improvement
                })

                for i in range(len(testY)):
                    for h in range(nfuture):
                        all_predictions.append({
                            'File': filename,
                            'Season': os.path.basename(data_folder),
                            'SampleID': i,
                            'FeatureSelection': fsm,
                            'OutlierMethod': om,
                            'Imputer': imp_name,
                            'Model': 'Hybrid_LSTM_XGB',
                            'Horizon': h + 1,
                            'Actual': testY[i, h],
                            'Predicted': test_pred_h[i, h]
                        })

                for h in range(nfuture):
                    all_metrics.append({

                        'File': filename,
                        'Season': os.path.basename(data_folder),
                        'FeatureSelection': fsm,
                        'OutlierMethod': om,
                        'Imputer': imp_name,
                        'Model': 'Hybrid_LSTM_XGB',
                        'Horizon': h + 1,

                        # Validation Metrics
                        'Val_MAE': mean_absolute_error(valY[:,h],val_pred_h[:,h]),
                        'Val_RMSE': np.sqrt(mean_squared_error(valY[:,h],val_pred_h[:,h])),
                        'Val_R2': r2_score(valY[:,h],val_pred_h[:,h]),

                        # Test Metrics
                        'Test_MAE': mean_absolute_error(testY[:,h],test_pred_h[:,h]),
                        'Test_RMSE': np.sqrt(mean_squared_error(testY[:,h],test_pred_h[:,h])),
                        'Test_R2': r2_score(testY[:,h],test_pred_h[:,h])
                    })

                # ===============================================
                # Hybrid CNN-SVR
                # ===============================================
                inp = Input(shape=(trainX.shape[1],trainX.shape[2]))
                z = Conv1D(64, 3,activation='relu')(inp)
                z = MaxPooling1D(2)(z)
                z = Flatten()(z)
                cnn = Model(inp, z)

                tr_feat = cnn.predict(trainX)
                val_feat = cnn.predict(valX)
                test_feat = cnn.predict(testX)
                svr_default = MultiOutputRegressor(SVR(C=1.0, gamma='scale'))
                svr_default.fit(tr_feat, trainY)
                rmse_def = np.sqrt(mean_squared_error(valY, svr_default.predict(val_feat)))

                hsvr = MultiOutputRegressor(SVR(**BEST_CNN_SVR))
                hsvr.fit(tr_feat, trainY)

                val_pred_h = hsvr.predict(val_feat)
                test_pred_h = hsvr.predict(test_feat)
                rmse_opt = np.sqrt(mean_squared_error(valY, hsvr.predict(val_feat)))

                improvement = 100 * (rmse_def - rmse_opt) / (rmse_def + 1e-8)

                optimization_comparison.append({
                    'File': filename,
                    'Season': os.path.basename(data_folder),
                    'Model': 'Hybrid_CNN_SVR',
                    'RMSE_Default': rmse_def,
                    'RMSE_Optimized': rmse_opt,
                    'Improvement_%': improvement
                })

                for i in range(len(testY)):
                    for h in range(nfuture):
                        all_predictions.append({
                            'File': filename,
                            'Season': os.path.basename(data_folder),
                            'SampleID': i,
                            'FeatureSelection': fsm,
                            'OutlierMethod': om,
                            'Imputer': imp_name,
                            'Model': 'Hybrid_CNN_SVR',
                            'Horizon': h + 1,
                            'Actual': testY[i, h],
                            'Predicted': test_pred_h[i, h]
                        })

                for h in range(nfuture):
                    all_metrics.append({
                       'File': filename,
                       'Season': os.path.basename(data_folder),
                       'FeatureSelection': fsm,
                       'OutlierMethod': om,
                       'Imputer': imp_name,
                       'Model': 'Hybrid_CNN_SVR',
                       'Horizon': h + 1,

                       # Validation Metrics
                       'Val_MAE': mean_absolute_error(valY[:, h], val_pred_h[:, h]),
                       'Val_RMSE': np.sqrt(mean_squared_error(valY[:, h], val_pred_h[:, h])),
                       'Val_R2': r2_score(valY[:, h], val_pred_h[:, h]),

                       # Test Metrics
                        'Test_MAE': mean_absolute_error(testY[:, h], test_pred_h[:, h]),
                        'Test_RMSE': np.sqrt(mean_squared_error(testY[:, h], test_pred_h[:, h])),
                        'Test_R2': r2_score(testY[:, h], test_pred_h[:, h])
                        })

                # ===============================================
                # Fuzzy Hybrid
                # ===============================================

                # -----------------------------
                # Default Fuzzy Model
                # -----------------------------
                c_default = 2
                m_default = 2.0
                cntr_def, u_train_def, *_ = fuzz.cluster.cmeans(trainX_f.T, c=c_default, m=m_default, error=0.005, maxiter=1000)
                u_train_def = u_train_def.T
                X_train_fuzzy_def = np.hstack([trainX_f, u_train_def])

                fuzzy_default = MultiOutputRegressor(xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, objective='reg:squarederror', random_state=42))
                fuzzy_default.fit(X_train_fuzzy_def, trainY)

                # Validation memberships (default)
                dist_val_def = cdist(valX_f, cntr_def)
                u_val_def = dist_val_def ** (-2 / (m_default - 1))
                u_val_def /= u_val_def.sum(axis=1, keepdims=True)
                X_val_fuzzy_def = np.hstack([valX_f, u_val_def])
                val_pred_def = fuzzy_default.predict(X_val_fuzzy_def)
                rmse_def = np.sqrt(mean_squared_error(valY, val_pred_def))

                # -----------------------------
                # Optimized Fuzzy Model
                # -----------------------------
                c = BEST_FUZZY['c']
                m = BEST_FUZZY['m']
                cntr, u_train, *_ = fuzz.cluster.cmeans(trainX_f.T,c=c, m=m, error=0.005,maxiter=1000)
                u_train = u_train.T

                X_train_fuzzy = np.hstack([trainX_f, u_train])

                fuzzy_model = MultiOutputRegressor(xgb.XGBRegressor(n_estimators=BEST_FUZZY['n_estimators'],
                        learning_rate=BEST_FUZZY['learning_rate'], objective='reg:squarederror', random_state=42))
                fuzzy_model.fit(X_train_fuzzy,trainY)

                # ===================================
                # Validation fuzzy memberships
                # ===================================
                dist_val = cdist(valX_f,cntr)
                u_val = dist_val ** (-2 / (m - 1))
                u_val /= u_val.sum(axis=1,keepdims=True)
                X_val_fuzzy = np.hstack([valX_f, u_val])
                val_pred_fuzzy = fuzzy_model.predict(X_val_fuzzy)
                rmse_opt = np.sqrt(mean_squared_error(valY, val_pred_fuzzy))

                # ===================================
                # Improvement Calculation
                # ===================================
                improvement = 100 * (rmse_def - rmse_opt) / (rmse_def + 1e-8)
                optimization_comparison.append({
                    'File': filename,
                    'Season': os.path.basename(data_folder),
                    'Model': 'Hybrid_Fuzzy_XGB',
                    'RMSE_Default': rmse_def,
                    'RMSE_Optimized': rmse_opt,
                    'Improvement_%': improvement
                })

                # ===================================
                # Test fuzzy memberships
                # ===================================
                dist_test = cdist(testX_f,cntr)
                u_test = dist_test ** (-2 / (m - 1))
                u_test /= u_test.sum(axis=1,keepdims=True)
                X_test_fuzzy = np.hstack([testX_f, u_test])
                test_pred_fuzzy = fuzzy_model.predict(X_test_fuzzy)

                for i in range(len(testY)):
                    for h in range(nfuture):
                        all_predictions.append({
                            'File': filename,
                            'Season': os.path.basename(data_folder),
                            'SampleID': i,
                            'FeatureSelection': fsm,
                            'OutlierMethod': om,
                            'Imputer': imp_name,
                            'Model': 'Hybrid_Fuzzy_XGB',
                            'Horizon': h + 1,
                            'Actual': testY[i, h],
                            'Predicted': test_pred_fuzzy[i, h]
                        })

                for h in range(nfuture):
                    all_metrics.append({

                       'File':filename,
                       'Season': os.path.basename(data_folder),
                       'FeatureSelection':fsm,
                       'OutlierMethod':om,
                       'Imputer':imp_name,
                       'Model':'Hybrid_Fuzzy_XGB',
                       'Horizon':h+1,

                       # Validation Metrics
                       'Val_MAE': mean_absolute_error(valY[:, h], val_pred_fuzzy[:, h]),
                       'Val_RMSE': np.sqrt(mean_squared_error(valY[:, h], val_pred_fuzzy[:, h])),
                       'Val_R2': r2_score(valY[:, h], val_pred_fuzzy[:, h]),

                       # Test Metrics
                       'Test_MAE': mean_absolute_error(testY[:, h], test_pred_fuzzy[:, h]),
                       'Test_RMSE': np.sqrt(mean_squared_error(testY[:, h], test_pred_fuzzy[:, h])),
                       'Test_R2': r2_score(testY[:, h], test_pred_fuzzy[:, h])
                        })

            # ----------- WRITE EXCEL OUTPUT ----------------
            # Store global results
            if all_metrics:
                all_results_global.extend(all_metrics)

            if all_metrics:
                results_df = pd.DataFrame(all_metrics)

                output_file = os.path.join(
                    output_folder,
                    filename.replace('.xlsx', f'_metrics_{om}.xlsx')
                )

                results_df.to_excel(output_file, index=False)

                print(f"[SAVED] {output_file}")
            else:
                print(f"[WARNING] No results for {filename}")

# ==========================================================
# FINAL GLOBAL ANALYSIS (RUN ONCE)
# ==========================================================
print("[INFO] Generating FINAL aggregated analysis...")

global_df = pd.DataFrame(all_results_global)
pred_df = pd.DataFrame(all_predictions)
global_df['Model'] = global_df['Model'].astype(str).apply(lambda x: x.split('(')[0])
pred_df['Model'] = pred_df['Model'].astype(str).apply(lambda x: x.split('(')[0])

BASE_OUTPUT = os.path.join(data_folder, 'output_TimeSeries41_FINAL', TARGET_TYPE)
os.makedirs(BASE_OUTPUT, exist_ok=True)

# ================================
# 1. SUMMARY RESULTS
# ================================
import re

def safe_filename(s):
    return re.sub(r'[\\/*?:"<>| ]+', '_', str(s))

summary = global_df.groupby(
    ['Season','Model','FeatureSelection','OutlierMethod','Imputer','Horizon']
).agg({
    'Test_RMSE': ['mean','std'],
    'Test_MAE': ['mean','std'],
    'Test_R2': ['mean','std']
}).reset_index()

summary.columns = ['_'.join(col).strip('_') for col in summary.columns]
summary.to_excel(os.path.join(BASE_OUTPUT, 'SUMMARY_ALL_RESULTS.xlsx'), index=False)
# ================================
# 2. MODEL RANKING
# ================================
ranking = global_df.groupby(['Season','Model'])['Test_RMSE'].mean().reset_index()
ranking['Rank'] = ranking.groupby('Season')['Test_RMSE'].rank(method='min')
ranking.to_excel(os.path.join(BASE_OUTPUT, 'MODEL_RANKING.xlsx'), index=False)

best_models = ranking.loc[ranking.groupby('Season')['Test_RMSE'].idxmin()]
best_model_names = best_models['Model'].unique()
print("[INFO] Best Models Identified:", best_model_names)

# ================================
# 3. FEATURE SENSITIVITY
# ================================
feature_sensitivity = global_df.groupby(
    ['Season','FeatureSelection','Model']
)['Test_RMSE'].mean().reset_index()

feature_sensitivity.rename(columns={
    'FeatureSelection': 'FeatureSelectionMethod'
}, inplace=True)

feature_sensitivity.to_excel(
    os.path.join(BASE_OUTPUT, 'FEATURE_SENSITIVITY.xlsx'),
    index=False
)

# ================================
# 4. FEATURE RANKING
# ================================
print("[INFO] Computing feature ranking...")

feature_importance_list = []

for file in xlsx_files:
    filename = os.path.basename(file)
    df = pd.read_excel(file).dropna()
    df = filter_daylight(df)
    if df.empty:
        print(f"[WARNING] File {filename} empty after daylight filtering")
        continue

    X = df[[c for c in FEATURES if c in df.columns]]
    y = compute_target(df, TARGET_TYPE)

    model = xgb.XGBRegressor(n_estimators=200, random_state=42)
    model.fit(X, y)

    importances = model.feature_importances_

    for f, imp in zip(X.columns, importances):
        feature_importance_list.append({
            'File': os.path.basename(file),
            'Feature': f,
            'Importance': imp
        })

feature_rank_df = pd.DataFrame(feature_importance_list)

feature_rank_summary = feature_rank_df.groupby('Feature')['Importance'] \
    .agg(['mean','std']).reset_index() \
    .sort_values(by='mean', ascending=False)

feature_rank_summary.to_excel(
    os.path.join(BASE_OUTPUT, 'FEATURE_RANKING.xlsx'),
    index=False
)

# ================================
# 5. OUTLIER COMPARISON
# ================================
outlier_comp = global_df.groupby(
    ['Season','OutlierMethod','Model']
)['Test_RMSE'].mean().reset_index()

outlier_comp.to_excel(
    os.path.join(BASE_OUTPUT, 'OUTLIER_COMPARISON.xlsx'),
    index=False
)

# ================================
# 6. HORIZON EFFECT
# ================================
horizon_effect = global_df.groupby(
    ['Season','Horizon','Model']
)['Test_RMSE'].mean().reset_index()

horizon_effect.to_excel(
    os.path.join(BASE_OUTPUT, 'HORIZON_EFFECT.xlsx'),
    index=False
)
# ================================
# 7. Generating Time Series
# ================================
print("[INFO] Generating time-series comparison...")

ts_output_folder = os.path.join(data_folder,f"output_TS_Comparison_{TARGET_TYPE}")
os.makedirs(ts_output_folder, exist_ok=True)

pred_df = pd.DataFrame(all_predictions)

if pred_df.empty:
    raise ValueError(
        "Prediction dataframe is empty."
    )

required_cols = ['File','Season','SampleID','FeatureSelection','OutlierMethod',
                    'Imputer','Model','Horizon','Actual','Predicted']

missing = [c for c in required_cols if c not in pred_df.columns]

if missing:
    raise ValueError(f"Missing columns in prediction dataframe: {missing}")

pred_df.drop_duplicates(inplace=True)

# ----------------------------------------------------------
# Original Season-wise TS files (unchanged)
# ----------------------------------------------------------
season_model_rmse = (
    global_df
    .groupby(['Season','Model'], as_index=False)['Test_RMSE']
    .mean()
)

best_models = season_model_rmse.loc[
    season_model_rmse.groupby('Season')['Test_RMSE'].idxmin()
].reset_index(drop=True)

for _, row in best_models.iterrows():

    season = row['Season']
    model = row['Model']

    temp = pred_df[
        (pred_df['Season']==season) &
        (pred_df['Model']==model)
    ]

    for h in range(1, nfuture+1):

        temp_h = temp[temp['Horizon']==h]

        if temp_h.empty:
            continue

        out_file = os.path.join(
            ts_output_folder,
            f"TS_{safe_filename(season)}_{safe_filename(model)}_H{h}.xlsx"
        )

        temp_h[['Actual','Predicted']].reset_index(drop=True).to_excel(
            out_file,index=False
        )
    print("[INFO] Time-series comparison saved.")

# ----------------------------------------------------------
# PART A : BEST AVERAGE MODEL
# ----------------------------------------------------------
best_model = (
    global_df.groupby('Model')['Test_RMSE']
    .mean()
    .idxmin()
)

print(f"[INFO] Best Average Model : {best_model}")

temp = pred_df[pred_df['Model']==best_model]
temp = temp.sort_values(['Season','File','SampleID','Horizon'])

ts_avg = temp.pivot_table(
    index=['File','Season','SampleID'],
    columns='Horizon',
    values=['Actual','Predicted'],
    aggfunc='first'
)

ts_avg.columns = [f'{v}_H{h}' for v,h in ts_avg.columns]
ts_avg.reset_index(inplace=True)

ts_avg.to_excel(
    os.path.join(
        ts_output_folder,
        f"TS_AverageBest_{safe_filename(best_model)}.xlsx"
    ),
    index=False
)

# ----------------------------------------------------------
# Best Experimental Configuration
# ----------------------------------------------------------
best_cfg = (
    global_df
    .groupby(
        ['Model','FeatureSelection','OutlierMethod','Imputer'],
        as_index=False
    )['Test_RMSE']
    .mean()
    .nsmallest(1, 'Test_RMSE')
    .iloc[0]
)

print("\nBest Experimental Configuration")
print(f"Model             : {best_cfg['Model']}")
print(f"Feature Selection : {best_cfg['FeatureSelection']}")
print(f"Outlier Method    : {best_cfg['OutlierMethod']}")
print(f"Imputer           : {best_cfg['Imputer']}")
print(f"Average Test RMSE : {best_cfg['Test_RMSE']:.5f}")

temp = pred_df[
    (pred_df['Model']==best_cfg['Model']) &
    (pred_df['FeatureSelection']==best_cfg['FeatureSelection']) &
    (pred_df['OutlierMethod']==best_cfg['OutlierMethod']) &
    (pred_df['Imputer']==best_cfg['Imputer'])
]

temp = temp.sort_values(['Season','File','SampleID','Horizon'])
ts_best = temp.pivot_table(
    index=['File','Season','SampleID'],
    columns='Horizon',
    values=['Actual','Predicted'],
    aggfunc='first'
)

ts_best.columns = [f'{v}_H{h}' for v,h in ts_best.columns]
ts_best.reset_index(inplace=True)

ts_best.to_excel(
    os.path.join(
        ts_output_folder,
        "TS_GlobalBestConfiguration.xlsx"
    ),
    index=False
)

# ----------------------------------------------------------
# SAVE BEST CONFIGURATION
# ----------------------------------------------------------
cfg_df = pd.DataFrame({
    'Item':[
        'Model',
        'Feature Selection',
        'Outlier Method',
        'Imputer',
        'Average Test RMSE'
    ],
    'Value':[
        best_cfg['Model'],
        best_cfg['FeatureSelection'],
        best_cfg['OutlierMethod'],
        best_cfg['Imputer'],
        best_cfg['Test_RMSE']
    ]
})

cfg_df.to_excel(os.path.join(ts_output_folder,"Best_Global_Configuration.xlsx"),
    index=False
)

comparison_df = pd.DataFrame({
    'Selection Strategy': ['Average Best Model', 'Best Configuration'],
    'Model': [best_model, best_cfg['Model']],
    'Feature Selection': ['-', best_cfg['FeatureSelection']],
    'Outlier Method': ['-', best_cfg['OutlierMethod']],
    'Imputer': ['-', best_cfg['Imputer']],
    'Average Test RMSE': [
        round(global_df.groupby('Model')['Test_RMSE'].mean().min(), 5),
        round(best_cfg['Test_RMSE'], 5)
    ]
})

comparison_df.to_excel(
    os.path.join(ts_output_folder, "Model_Configuration_Comparison.xlsx"),
    index=False
)

print("\n[INFO] Publication-quality TS files generated.")

# 8. Optimization Effect
opt_df = pd.DataFrame(optimization_comparison)
opt_summary = opt_df.groupby(['Season','Model']).agg({
    'RMSE_Default':'mean',
    'RMSE_Optimized':'mean',
    'Improvement_%':'mean'
}).reset_index()

opt_summary.to_excel(
    os.path.join(BASE_OUTPUT, 'BAYESIAN_OPTIMIZATION_IMPACT.xlsx'),
    index=False
)

plt.figure()
plt.plot(res_lstm_xgb.func_vals, marker='o')
plt.xlabel('Iteration')
plt.ylabel('Validation RMSE')
plt.title('Bayesian Optimization Convergence (LSTM-XGB)')
plt.grid()
plt.savefig(os.path.join(BASE_OUTPUT, 'BO_LSTM_XGB_Convergence.png'))
plt.close()

plt.figure()
plt.plot(res_cnn_svr.func_vals, marker='o')
plt.xlabel('Iteration')
plt.ylabel('Validation RMSE')
plt.title('Bayesian Optimization Convergence (CNN_SV)')
plt.grid()
plt.savefig(os.path.join(BASE_OUTPUT, 'BO_CNN_SVR_Convergence.png'))
plt.close()

plt.figure()
plt.plot(res_fuzzy.func_vals, marker='o')
plt.xlabel('Iteration')
plt.ylabel('Validation RMSE')
plt.title('Bayesian Optimization Convergence (Fuzzy)')
plt.grid()
plt.savefig(os.path.join(BASE_OUTPUT, 'BO_Fuzzy_Convergence.png'))
plt.close()

# ================================
# 9. SAVE ALL PREDICTIONS
# ================================
best_models = ranking.loc[ranking.groupby('Season')['Test_RMSE'].idxmin()]
best_model_names = best_models['Model'].unique()

print("[INFO] Best Models:", best_model_names)

# -------------------- End of Pipeline ------------------------
print("[INFO] Pipeline completed. Excel outputs generated.")