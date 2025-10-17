from typing import List, Tuple, Optional
import numpy as np

def ratio_seasonals(
        y: np.ndarray,
        N: int,
        A: float,
        B: float,
        Sbar0: float,
        P_init: List[float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Equations:
      (1)  S̄_t = A * (S_t / P_{t-N}) + (1 - A) * S̄_{t-1}
      (2)  P_t = B * (S̄_t / S_t) + (1 - B) * P_{t-N}
      (4)  S̄_t = (1 - A) * S̄_{t-1} + A * (S_t / P_{t-N})
      (5)  P_t = (1 - B) * P_{t-N} + B * (S̄_t / S_t)
      (6)  Forecast T ahead:  Ŝ_{t+T} = S̄_t * P_{t+T-N}

    :param y: Observed series S_t at time t
    :param N: Seasonal period
    :param A: Level smoothing constant (0 < A < 1). Controls how rapidly the smoothed sales rate reacts to changes in observed data.
    :param B: Seasonal smoothing constant (0 < B < 1). Controls how fast the periodic adjustment ratio adapt to new information.
    :param Sbar0: Initial estimate of the smoothed, seasonally adjusted level of the series.
    :param P_init: Initial seasonal indices for the first season (length N).
    :return: Tuple of arrays (Sbar, B_t, P_t):
        - Sbar: Smoothed, seasonally adjusted level estimates at each time t.
        - P: Updated seasonal ratio indices P_t at each time t.
        - yhat_1ahead: One-step-ahead forecasts at each time t.
    """
    T = len(y)
    Sbar = np.empty(T)
    P = np.array(P_init, dtype=float).copy()
    yhat_1 = np.empty(T)

    Sbar_prev = Sbar0
    for t in range(T):
        p_tmN = P[t % N]
        # (4)
        Sbar_t = (1 - A) * Sbar_prev + A * (y[t] / p_tmN)
        # (5)
        P_t = (1 - B) * p_tmN + B * (Sbar_t / y[t])

        Sbar[t] = Sbar_t
        P[t % N] = P_t

        # (6)
        next_seasonal = P[(t + 1) % N]
        yhat_1[t] = Sbar_t * next_seasonal

        Sbar_prev = Sbar_t
    return Sbar, P, yhat_1