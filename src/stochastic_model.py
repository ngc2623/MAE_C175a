import numpy as np


class VehicleModel:
    """Euler-discretized Dubins/unicycle kinematics with quadratic drag

    State X = (x, y, theta, v);
    """

    def __init__(self, *, alpha: float = 0.0, Q: np.ndarray | None = None, seed: int = 42):
        """
        args:
            alpha: drag coefficient, alpha >= 0
            Q:     process-noise covariance
            seed:  rng seed for the state model's process noise
        """
        self.alpha = alpha
        self.Q = Q if Q is not None else np.diag(np.square([0.02, 0.02, 0.015, 0.05]))
        self.rng = np.random.default_rng(seed)

    def f(self,
          state: np.ndarray,
          omega: float,
          *,
          delta_t: float = 0.1, a: float = 0.0) -> np.ndarray:
        """
        Vectorized over the last axis: state may be a single (4,) state or an
        (N, 4) particle cloud; returns the same leading shape.
        """
        x = state[..., 0]
        y = state[..., 1]
        theta = state[..., 2]
        v = state[..., 3]
        x_new = x + delta_t * v * np.cos(theta)
        y_new = y + delta_t * v * np.sin(theta)
        theta_new = theta + delta_t * omega
        v_new = v + delta_t * (a - self.alpha * v * np.abs(v))
        return np.stack([x_new, y_new, theta_new, v_new], axis=-1)

    def step(self, 
             state: np.ndarray, 
             omega: float, 
             *, 
             delta_t: float = 0.1, 
             a: float = 0.0,
             noise: bool = True) -> np.ndarray:
        """
        noise=False propagates the noiseless nominal trajectory with the same drag model
        """
        mean = self.f(state, omega, delta_t=delta_t, a=a)
        if not noise:
            return mean
        w = self.rng.multivariate_normal(np.zeros(4), self.Q)
        return mean + w

    def simulate(self, 
                 x_0: np.ndarray, 
                 omegas, 
                 *, 
                 delta_t: float = 0.1, 
                 a: float = 0.0,
                 noise: bool = True) -> np.ndarray:
        """
        args:
            x_0:     initial state
            omegas:  turn rates
        returns:
            trajectory
        """
        omegas = np.asarray(omegas)
        T = len(omegas)
        traj = np.zeros((T + 1, 4))
        traj[0] = x_0
        for k in range(T):
            traj[k + 1] = self.step(traj[k], omegas[k], delta_t=delta_t, a=a, noise=noise)
        return traj

    def propagate_particles(self,
                             particles: np.ndarray,
                             omega: float,
                             *,
                             delta_t: float = 0.1,
                             a: float = 0.0) -> np.ndarray:
        """
        Particle Filter Prediction

        args:
            particles
            omega:     turn rate
        returns: 
            propagated particles
        """
        N = particles.shape[0]
        mean = self.f(particles, omega, delta_t=delta_t, a=a)
        noise = self.rng.multivariate_normal(np.zeros(4), self.Q, size=N)
        return mean + noise


class MeasurementModel:
    def __init__(self,
                 b, 
                 *, 
                 beta: float = 1.0, 
                 R: np.ndarray | None = None, 
                 seed: int = 123):
        """
        args:
            b:    beacon position (bx, by)
            beta: range channel gain 
            R:    measurement noise covariance
        """
        self.b = np.asarray(b, dtype=float)
        self.beta = beta
        self.R = R if R is not None else np.diag(np.square([1.5, 1.5, 0.25]))
        self.rng = np.random.default_rng(seed)
        self._Rinv = np.linalg.inv(self.R)
        _, self._logdetR = np.linalg.slogdet(self.R)

    def range(self, x, y):
        return np.hypot(x - self.b[0], y - self.b[1])

    def h(self, state: np.ndarray) -> np.ndarray:
        x = state[..., 0]
        y = state[..., 1]
        r = self.range(x, y)
        return np.stack([x, y, self.beta * r], axis=-1)

    def loglikelihood(self, y: np.ndarray, particles: np.ndarray) -> np.ndarray:
        """
        for the Particle Filter
        """
        quad = np.einsum('ij,jk,ik->i', y - self.h(particles), self._Rinv, y - self.h(particles))
        d = self.R.shape[0]
        return -0.5 * (quad + self._logdetR + d * np.log(2 * np.pi))

    def update(self, 
               state: np.ndarray, 
               *, 
               noise: bool = True) -> np.ndarray:
        # noisy observation
        mean = self.h(state)
        if not noise:
            return mean
        v = self.rng.multivariate_normal(np.zeros(3), self.R)
        return mean + v

    def simulate(self, 
                 traj: np.ndarray, 
                 *, 
                 noise: bool = True) -> np.ndarray:
        """
        args:
            traj: trajectory
        returns:
            Y: trajectory measurment
        """
        return np.array([self.update(state, noise=noise) for state in traj])


# ---------------------------------------------------------------------------
# reduced-state linear model
# ---------------------------------------------------------------------------

def nominal_headings(theta0: float, 
                     omega: float, 
                     T: int, 
                     *, 
                     delta_t: float = 0.1) -> np.ndarray:
    k = np.arange(T + 1)
    return theta0 + delta_t * omega * k


def A(theta_k: float, 
    *, 
    delta_t: float = 0.1) -> np.ndarray:
    """
    A_k for the reduced state Z = (x, y, v)
    """
    return np.array([
        [1.0, 0.0, delta_t * np.cos(theta_k)],
        [0.0, 1.0, delta_t * np.sin(theta_k)],
        [0.0, 0.0, 1.0],
    ])

# observation matrix
REDUCED_H = np.array([
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
])


def nominal_reduced_trajectory(z0: np.ndarray, theta0: float, omega: float, T: int,
                                 *, delta_t: float = 0.1) -> np.ndarray:
    """
    args:
        z0:     initial reduced state (x0, y0, v0)
        theta0: initial heading
        omega:  commanded turn rate
        T:      number of steps
    returns:
        traj:   trajectory
    """
    thetas = nominal_headings(theta0, omega, T, delta_t=delta_t)
    traj = np.zeros((T + 1, 3))
    traj[0] = z0
    for k in range(T):
        A_k = A(thetas[k], delta_t=delta_t)
        traj[k + 1] = A_k @ traj[k]
    return traj


def P0(sigma_theta: float) -> np.ndarray:
    return np.diag(np.square([0.5, 0.5, sigma_theta, 0.2]))
