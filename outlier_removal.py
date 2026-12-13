import numpy as np
import pandas as pd
from scipy.stats import median_abs_deviation
from statsmodels.tsa.seasonal import STL

def remove_outliers_iqr(df, feature_columns, multiplier=1.5):
    """
    Removes outliers using the Interquartile Range (IQR) method.
    """
    Q1 = df[feature_columns].quantile(0.25)
    Q3 = df[feature_columns].quantile(0.75)
    IQR = Q3 - Q1
    mask = ~((df[feature_columns] < (Q1 - multiplier * IQR)) | (df[feature_columns] > (Q3 + multiplier * IQR))).any(axis=1)
    return df[mask]

def remove_outliers_zscore(df, feature_columns, z_thresh=3.5):
    """
    Removes outliers using the robust Z-score (Median & MAD) method.
    """
    df_filtered = df.copy()
    for col in feature_columns:
        col_values = df_filtered[col]
        median = np.median(col_values)
        mad = median_abs_deviation(col_values, scale='normal')
        if mad == 0:
            continue
        robust_z_scores = (col_values - median) / mad
        mask = np.abs(robust_z_scores) <= z_thresh
        df_filtered = df_filtered[mask]
    return df_filtered

def remove_outliers_stl(df, target_col='GHI', period=24, z_thresh=3.5):
    """
    Removes outliers using STL decomposition of the target variable (GHI).
    """
    df = df.copy()
    stl = STL(df[target_col], period=period, robust=True)
    result = stl.fit()
    residual = result.resid
    median = np.median(residual)
    mad = median_abs_deviation(residual, scale='normal')
    robust_z_scores = (residual - median) / mad
    mask = np.abs(robust_z_scores) <= z_thresh
    return df[mask]
