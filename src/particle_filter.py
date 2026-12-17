"""
Bootstrap Particle Filter (approximates Bayesian Filter)



with an empirical particle measure instead of a closed-form density. p(x|x')
is the Gaussian transition density induced by Eq. (1) (mean f_{alpha,k}(x'),
covariance Q); p(y_k|x) is the Gaussian likelihood induced by Eq. (2) (mean
h_beta(x), covariance R). Neither Q nor R depends on the state, so the
transition/likelihood are evaluated with the vehicle/measurement models.

This is a Monte Carlo approximation, not the exact posterior: pi_{k|k} is
represented by N weighted point masses, so everything computed from it
(the conditional mean, covariance, credible regions) carries finite-N sampling
error on top of the model's own uncertainty. That error is quantified
separately in test_driver_4_1.py (see the Monte Carlo error study).
"""

import numpy as np

from stochastic_model import VehicleModel, MeasurementModel


def resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    resamples when the effective sample size N_eff = 1 / sum(weights^2) < N / 2
    args:
        weights: (N,) normalized weights summing to 1
    returns:
        (N,) indices to draw from the current particle set
    """
    N = len(weights)

    # systematic sampling
    positions = (rng.random() + np.arange(N)) / N
    cumulative = np.cumsum(weights)
    cumulative[-1] = 1.0  # guard against floating-point shortfall
    return np.searchsorted(cumulative, positions)


class BootstrapParticleFilter:
    """
    Bootstrap PF for the model in stochastic_model.py
    """
    def __init__(self,
                 vehicle_model: VehicleModel,
                 measurement_model: MeasurementModel,
                 m0: np.ndarray,
                 P0: np.ndarray,
                 *,
                 N: int = 2000,
                 resample_threshold: float = 0.5,
                 seed: int = 0):
        """
        args:
            vehicle_model:     stochastic model (X)
            measurement_model: measurement model
            m0, P0:            prior mean, covariance for X_0
            N:                 number of particles
            resample_fraction: 0.5 as given in project instructions
            seed:              rng seed
        """
        self.vehicle_model = vehicle_model
        self.measurement_model = measurement_model
        self.N = N
        self.resample_fraction = resample_threshold
        self.rng = np.random.default_rng(seed)

        self.particles = self.rng.multivariate_normal(m0, P0, size=N)
        self.log_weights = np.full(N, -np.log(N))  # log(w_i) = -log(N) with w_i = 1 / N

    @property
    def weights(self) -> np.ndarray:
        """normalized weights"""
        w = np.exp(self.log_weights - self.log_weights.max())
        return w / w.sum()

    def N_eff(self) -> float:
        """effective sample size"""
        w = self.weights
        return 1.0 / np.sum(w ** 2)

    def weighted_mean_cov(self):
        """NOTE: compute before resampling"""
        w = self.weights
        mean = w @ self.particles
        cov = ((self.particles - mean).T * w) @ (self.particles - mean)
        return mean, cov

    def predict(self, omega: float, *, delta_t: float = 0.1, a: float = 0.0) -> None:

        self.particles = self.vehicle_model.propagate_particles(
            self.particles, omega, delta_t=delta_t, a=a)

    def update(self, y: np.ndarray):
        # log-likelihood
        l = self.measurement_model.loglikelihood(y, self.particles)
        self.log_weights = self.log_weights + l
        self.log_weights -= np.max(self.log_weights)  
        w = np.exp(self.log_weights)
        w /= w.sum()
        self.log_weights = np.log(w)

        n_eff = self.N_eff()
        mean, cov = self.weighted_mean_cov()

        resampled = False
        if n_eff < self.resample_fraction * self.N:
            idx = resample(w, self.rng)
            self.particles = self.particles[idx]
            self.log_weights = np.full(self.N, -np.log(self.N))
            resampled = True

        return mean, cov, n_eff, resampled

    def filter(self, observations: np.ndarray, omegas, *, delta_t: float = 0.1, a: float = 0.0):
        """
        args:
            observations:  Y_1, ... Y_T
            omegas:        commanded turn rates
        returns:
            means:  weighted conditional mean
            covs:   weighted conditional covariance
            n_effs: effective sampling size
        """
        omegas = np.asarray(omegas)
        T = len(omegas)
        means = np.zeros((T, 4))
        covs = np.zeros((T, 4, 4))
        n_effs = np.zeros(T)
        for k in range(T):
            self.predict(omegas[k], delta_t=delta_t, a=a)
            mean, cov, n_eff, _ = self.update(observations[k])
            means[k] = mean
            covs[k] = cov
            n_effs[k] = n_eff
        return means, covs, n_effs
