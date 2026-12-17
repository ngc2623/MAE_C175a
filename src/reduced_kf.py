
import numpy as np

from stochastic_model import A, REDUCED_H


def reduced_KF(z0: np.ndarray,
                      P0: np.ndarray,
                      Q: np.ndarray,
                      R: np.ndarray,
                      thetas: np.ndarray,
                      Y_pos: np.ndarray,
                      *,
                      delta_t: float = 0.1):
    """
    args:
        z0, P0: prior mean/covariance of Z_0 = (x0, y0, v0)
        Q:      process noise covariance
        R:      measurement noise covariance 
        thetas: headings (theta_1,...,theta_T)
        Y_pos:  position observations (Y_1,...,Y_T) Y = (x, y)
    returns:
        means: Kalman filter best estimates
        covs:  Kalman filter covariances
    """
    T = Y_pos.shape[0]
    means = np.zeros((T, 3))
    covs = np.zeros((T, 3, 3))

    z = z0.copy()
    P = P0.copy()
    I3 = np.eye(3)

    for k in range(T):
        # update to X_{k+1}
        A_k = A(thetas[k], delta_t=delta_t)
        z = A_k @ z
        P = A_k @ P @ A_k.T + Q

        innovation = Y_pos[k] - REDUCED_H @ z
        S = REDUCED_H @ P @ REDUCED_H.T + R
        K = P @ REDUCED_H.T @ np.linalg.inv(S)

        z = z + K @ innovation
        P = (I3 - K @ REDUCED_H) @ P

        means[k] = z
        covs[k] = P

    return means, covs
