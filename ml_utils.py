"""Helper kept in its own module so the saved model can be unpickled by the Streamlit app."""
import numpy as np

def mark_impossible_hr(a):
    """Cleaning step: physiologically impossible HeartRate (< 30 bpm) -> NaN (imputed later)."""
    a = np.asarray(a, dtype=float).copy()   # columns: Age, SystolicBP, DiastolicBP, BS, BodyTemp, HeartRate
    a[a[:, 5] < 30, 5] = np.nan
    return a
