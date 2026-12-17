import numpy as np


def F_jacobian(state, alpha, *, delta_t=0.1):
    """
    args:
        state: (x, y, theta, v)
    returns:
        Jacobian of f at input state
    """
    _, _, theta, v = state
    F = np.eye(4)
    F[0, 2] = -delta_t * v * np.sin(theta)
    F[0, 3] = delta_t * np.cos(theta)
    F[1, 2] = delta_t * v * np.cos(theta)
    F[1, 3] = delta_t * np.sin(theta)
    F[3, 3] = 1 - 2 * delta_t * alpha * np.abs(v)
    return F


def H_jacobian(state, b, beta):
    """
    args:
        state: (x, y, theta, v)
    returns:
        Jacobian of h_beta at input state
    """
    x, y = state[0], state[1]
    dx, dy = x - b[0], y - b[1]
    r = np.hypot(dx, dy)
    H = np.zeros((3, 4))
    H[0, 0] = 1.0
    H[1, 1] = 1.0
    if r > 0:
        H[2, 0] = beta * dx / r
        H[2, 1] = beta * dy / r
    return H


class ExtendedKalmanFilter:
    def __init__(self, vehicle_model, measurement_model, m0, P0):
        self.vm = vehicle_model
        self.mm = measurement_model
        self.x = m0.copy()
        self.P = P0.copy()

    def predict(self, omega, *, delta_t=0.1, a=0.0):
        F = F_jacobian(self.x, self.vm.alpha, 
                       delta_t=delta_t)
        
        self.x = self.vm.f(self.x, omega, 
                           delta_t=delta_t, a=a)
        
        self.P = F @ self.P @ F.T + self.vm.Q

    def update(self, y):
        H = H_jacobian(self.x, self.mm.b, self.mm.beta)
        innovation = y - self.mm.h(self.x)

        S = H @ self.P @ H.T + self.mm.R
        K = self.P @ H.T @ np.linalg.inv(S)

        self.x = self.x + K @ innovation
        I_KH = np.eye(4) - K @ H

        # Joseph form of the covariance! :) 
        self.P = I_KH @ self.P @ I_KH.T + K @ self.mm.R @ K.T  

        return self.x, self.P

    def filter(self, observations, omegas, *, delta_t=0.1, a=0.0):
        """
        args:
            observations: Y_1, ..., Y_T
            omegas:       commanded turn rates
        returns:
            means: filtered mean X_hat_{k|k}
            covs:  filtered covariance P_{k|k}
        """
        omegas = np.asarray(omegas)
        T = len(omegas)
        means = np.zeros((T, 4))
        covs = np.zeros((T, 4, 4))
        for k in range(T):
            self.predict(omegas[k], delta_t=delta_t, a=a)
            mean, cov = self.update(observations[k])
            means[k] = mean
            covs[k] = cov
        return means, covs
