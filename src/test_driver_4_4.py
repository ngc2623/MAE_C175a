"""
Problem 4.4: controlled evaluation

  Test 1: RMSE (EKF vs. PF), M=100 trajectories per regime, paired bootstrap
          CI on the RMSE difference -- full regime sweep from test_driver_4_3
  Test 2: ANEES + 95% coverage, representative regimes
  Test 3: representative position-error time series with uncertainty bands

  NOTE: the EKF and PF are given the same M trajectories and observations per regime

"""

import numpy as np
from scipy.stats import chi2
import matplotlib.pyplot as plt

from stochastic_model import VehicleModel, MeasurementModel
from stochastic_model import P0 as initial_P0
from particle_filter import BootstrapParticleFilter
from ekf import ExtendedKalmanFilter

# TODO: move to a possible utilities.py
from test_driver_4_3 import _build_regime_sweep, DT, T, M0_FULL

M = 100
MAIN_N = 2000
REPRESENTATIVE = ("C omega=0.8 sigma_theta=0.35", "F stress")

def generate_trajectories(regime: dict, M: int):
    omegas = np.full(T, regime["omega"])
    trajs = np.zeros((M, T + 1, 4))
    Ys = np.zeros((M, T, 3))
    for m in range(M):
        vm = VehicleModel(alpha=regime["alpha"], Q=regime["Q"], seed=regime["data_seed"] * 10_000 + m)
        traj = vm.simulate(M0_FULL, omegas)

        mm = MeasurementModel(regime["beacon"], beta=regime["beta"], R=regime["R"],
                               seed=regime["meas_seed"] * 10_000 + m)
        Y = mm.h(traj[1:]) + mm.rng.multivariate_normal(np.zeros(3), regime["R"], size=T)
        trajs[m], Ys[m] = traj, Y
    return trajs, Ys, omegas


def run_EKF_batch(regime: dict, Ys: np.ndarray, omegas: np.ndarray):
    Mn = Ys.shape[0]
    means = np.zeros((Mn, T, 4))
    covs = np.zeros((Mn, T, 4, 4))
    P0 = initial_P0(regime["sigma_theta"])
    for m in range(Mn):
        vm = VehicleModel(alpha=regime["alpha"], Q=regime["Q"], seed=0)
        mm = MeasurementModel(regime["beacon"], beta=regime["beta"], R=regime["R"], seed=0)
        ekf = ExtendedKalmanFilter(vm, mm, M0_FULL, P0)
        means[m], covs[m] = ekf.filter(Ys[m], omegas, delta_t=DT)
    return means, covs


def run_PF_batch(regime: dict, Ys: np.ndarray, omegas: np.ndarray, *, N: int = MAIN_N, base_seed: int = 0):
    Mn = Ys.shape[0]
    means = np.zeros((Mn, T, 4))
    covs = np.zeros((Mn, T, 4, 4))
    P0 = initial_P0(regime["sigma_theta"])
    for m in range(Mn):
        vm = VehicleModel(alpha=regime["alpha"], Q=regime["Q"], seed=base_seed + 3 * m)
        mm = MeasurementModel(regime["beacon"], beta=regime["beta"], R=regime["R"], seed=base_seed + 3 * m + 1)
        pf = BootstrapParticleFilter(vm, mm, M0_FULL, P0, N=N, seed=base_seed + 3 * m + 2)
        means[m], covs[m], _n_effs = pf.filter(Ys[m], omegas, delta_t=DT)
    return means, covs


def trajectory_MSE(trajs: np.ndarray, means: np.ndarray) -> np.ndarray:
    """
    MSE for one trajectory
    """
    err = trajs[:, 1:, :2] - means[:, :, :2]
    return np.mean(np.sum(err ** 2, axis=2), axis=1)

# ""
# Estimate the uncertainty in the pooled RMSE difference by a paired
# bootstrap resampling entire trajectories j (not individual time steps). 
# Report a confidence interval and avoid overinterpreting differences 
# that are small relative to its width.
# ""
def pooled_RMSE_difference(d_a: np.ndarray, 
                           d_b: np.ndarray, 
                           *, 
                           B: int = 2000, 
                           seed: int = 0):
    """
    uses 95% confidence interval for the pooled RMSE difference
    """
    rng = np.random.default_rng(seed)
    Mn = len(d_a)
    point = np.sqrt(d_a.mean()) - np.sqrt(d_b.mean())
    diffs = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, Mn, size=Mn)
        diffs[b] = np.sqrt(d_a[idx].mean()) - np.sqrt(d_b[idx].mean())

    # set 95% confidence interval
    low, high = np.percentile(diffs, [2.5, 97.5])
    return point, (low, high)


def position_nees(trajs: np.ndarray, means: np.ndarray, covs: np.ndarray) -> np.ndarray:
    """Normalized Estimation Error Squared (NEES)"""
    err = trajs[:, 1:, :2] - means[:, :, :2]
    Pinv = np.linalg.inv(covs[:, :, :2, :2])
    return np.einsum('mti,mtij,mtj->mt', err, Pinv, err)

def test1(regimes=None):
    """
    RMSE_xy (EKF vs. PF) per regime 
    For M trajectories
    """
    if regimes is None:
        regimes = _build_regime_sweep()
    print(f"\nRMSE (EKF vs. PF), M={M} trajectories per regime")
    print(f"{'regime':28s} {'RMSE EKF':>9s} {'RMSE PF':>9s} {'diff':>8s} {'95% CI':>18s}")

    results = {}
    for regime in regimes:
        trajs, Ys, omegas = generate_trajectories(regime, M)
        ekf_means, ekf_covs = run_EKF_batch(regime, Ys, omegas)
        pf_means, pf_covs = run_PF_batch(regime, 
                                         Ys, 
                                         omegas, 
                                         base_seed=regime["data_seed"] * 10_000 + 777)

        d_ekf = trajectory_MSE(trajs, ekf_means)
        d_pf = trajectory_MSE(trajs, pf_means)
        diff, (low, high) = pooled_RMSE_difference(d_ekf, d_pf)

        print(f"{regime['name']:28s} {np.sqrt(d_ekf.mean()):9.4f} {np.sqrt(d_pf.mean()):9.4f} "
              f"{diff:8.4f} [{low:7.4f}, {high:7.4f}]")

        results[regime["name"]] = dict(trajs=trajs, 
                                       ekf_means=ekf_means, 
                                       ekf_covs=ekf_covs,
                                       pf_means=pf_means, 
                                       pf_covs=pf_covs)
    return results

#                               regime C
def test2(results, regime_names=REPRESENTATIVE, *, plot_path="anees.png"):
    """
    compare predicted posterior covariance with realized errors across independent runs
    NOTE: I chose one regime that is of interest to me (C) and the system 
          under stress (F) to compare the two. 
    """
    import matplotlib.pyplot as plt

    print(f"\nANEES and 95% coverage, M={M}")
    fig, axes = plt.subplots(1, len(regime_names), figsize=(6 * len(regime_names), 4), sharey=True)
    axes = np.atleast_1d(axes)
    band_low = chi2.ppf(0.025, 2 * M) / M
    band_high = chi2.ppf(0.975, 2 * M) / M
    chi2_95_df2 = chi2.ppf(0.95, 2)

    for ax, name in zip(axes, regime_names):
        data = results[name]
        trajs = data["trajs"]
        for label, means, covs, color in (("EKF", data["ekf_means"], data["ekf_covs"], "tab:red"),
                                           ("PF", data["pf_means"], data["pf_covs"], "tab:blue")):
            eps = position_nees(trajs, means, covs)  # (M, T)
            anees_k = eps.mean(axis=0)
            coverage = float(np.mean(eps <= chi2_95_df2))
            ax.plot(np.arange(T), anees_k, label=f"{label} (coverage={coverage:.3f})", color=color)
            print(f"{name:28s} {label:4s}  95% coverage = {coverage:.3f}")

        ax.axhline(band_low, color="gray", linestyle="--")
        ax.axhline(band_high, color="gray", linestyle="--", label="95% reference band")
        ax.axhline(2.0, color="black", linestyle=":", label="nominal (chi2_2 mean = 2)")
        ax.set_title(name)
        ax.set_xlabel("k")
        ax.legend(fontsize=8)

    axes[0].set_ylabel("ANEES_k")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"saved plot to {plot_path}")


def test3(results, regime_names=REPRESENTATIVE, *, plot_path="position_error_bands.png"):
    """
    representative position-error time series with uncertainty bands
    with a mean of +/- std of |e_xy| over the M trajectories
    """
    fig, axes = plt.subplots(1, len(regime_names), figsize=(6 * len(regime_names), 4))
    axes = np.atleast_1d(axes)
    k = np.arange(T)

    for ax, name in zip(axes, regime_names):
        data = results[name]
        trajs = data["trajs"]
        for label, means, color in (("EKF", data["ekf_means"], "tab:red"),
                                     ("PF", data["pf_means"], "tab:blue")):
            err = np.linalg.norm(trajs[:, 1:, :2] - means[:, :, :2], axis=2)  # (M, T)
            mean_err = err.mean(axis=0)
            std_err = err.std(axis=0, ddof=1)
            ax.plot(k, mean_err, label=f"{label} mean |e|", color=color)
            ax.fill_between(k, mean_err - std_err, mean_err + std_err, color=color, alpha=0.2)
        ax.set_title(name)
        ax.set_xlabel("k")
        ax.legend(fontsize=8)

    axes[0].set_ylabel("position error |e_xy| (m), mean +/- std over M trajectories")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"saved plot to {plot_path}")


def main():
    results = test1()
    test2(results)
    test3(results)


if __name__ == "__main__":
    main()
