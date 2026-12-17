"""
Problem 4.3: EKF vs. PF with nonlinear dynamics and a close-pass study

  Test 1: PF vs. EKF
          Regime C (drag, no range: alpha = 0.08, beta = 0)
  Test 2: Regime C, Regime F (stress)
  Test 3: close-pass study
"""

import numpy as np

from stochastic_model import VehicleModel, MeasurementModel
from stochastic_model import P0 as initial_P0
from particle_filter import BootstrapParticleFilter
from ekf import ExtendedKalmanFilter

DT = 0.1
T = 100
BEACON = (0.0, 0.0)
M0_FULL = np.array([4.0, 2.0, 0.0, 2.0])

MAIN_N = 2000
SELECTED_KS = (9, 49, 99)

REGIME_C = dict(
    name="C (drag)",
    omega=0.8,
    alpha=0.08,
    beta=0.0,
    sigma_theta=0.35,
    Q=np.diag(np.square([0.02, 0.02, 0.015, 0.05])),
    R=np.diag(np.square([1.5, 1.5, 0.25])),
    beacon=BEACON,
    data_seed=201,
    meas_seed=202,
)

REGIME_F = dict(
    name="F (stress)",
    omega=0.8,
    alpha=0.08,
    beta=1.0,
    sigma_theta=1.0,
    Q=np.diag(np.square([0.02, 0.02, 0.015, 0.05])),
    R=np.diag(np.square([6.0, 6.0, 0.25])),  # weak GPS
    beacon=BEACON,
    data_seed=211,
    meas_seed=212,
)

REGIME_D_CLOSE = dict(
    name="D (close pass)",
    omega=0.0,
    alpha=0.0,
    beta=1.0,
    sigma_theta=0.35,
    Q=np.diag(np.square([0.02, 0.02, 0.015, 0.05])),
    R=np.diag(np.square([1.5, 1.5, 0.25])),
    beacon=(8.0, 2.5),
    data_seed=221,
    meas_seed=222,
)


def generate_seq(regime: dict):
    vm = VehicleModel(alpha=regime["alpha"], Q=regime["Q"], seed=regime["data_seed"])
    omegas = np.full(T, regime["omega"])
    trajectory = vm.simulate(M0_FULL, omegas)

    mm = MeasurementModel(regime["beacon"], beta=regime["beta"], R=regime["R"], seed=regime["meas_seed"])
    means = mm.h(trajectory[1:])
    noise = mm.rng.multivariate_normal(np.zeros(3), mm.R, size=T)
    Y = means + noise

    return trajectory, Y, omegas
#
# functions to make instantiating regimes B-F easier LOL
#
def _make_regime(name, *, omega, alpha, beta, sigma_theta, R=None, beacon=BEACON, seed):
    return dict(
        name=name, 
        omega=omega, 
        alpha=alpha, 
        beta=beta, 
        sigma_theta=sigma_theta,
        Q=np.diag(np.square([0.02, 0.02, 0.015, 0.05])),
        R=R if R is not None else np.diag(np.square([1.5, 1.5, 0.25])),
        beacon=beacon, data_seed=seed, meas_seed=seed + 1,
    )

#
# also used in the driver for results for 4.4
#
def _build_regime_sweep():
    """regimes on page 2"""
    regimes = []
    seed = 1000
    for omega in (0.0, 0.8):
        for sigma_theta in (0.02, 0.35):
            regimes.append(_make_regime(f"B omega={omega} sigma_theta={sigma_theta}",
                                         omega=omega, alpha=0.0, beta=0.0,
                                         sigma_theta=sigma_theta, seed=seed))
            seed += 10
    for sigma_theta in (0.02, 0.35):
        regimes.append(_make_regime(f"C omega=0.8 sigma_theta={sigma_theta}",
                                     omega=0.8, alpha=0.08, beta=0.0,
                                     sigma_theta=sigma_theta, seed=seed))
        seed += 10
    regimes.append(_make_regime("C omega=0 (straight)", omega=0.0, alpha=0.08,
                                 beta=0.0, sigma_theta=0.35, seed=seed))
    seed += 10
    for sigma_theta in (0.02, 0.35):
        regimes.append(_make_regime(f"D omega=0.8 sigma_theta={sigma_theta}",
                                     omega=0.8, alpha=0.0, beta=1.0,
                                     sigma_theta=sigma_theta, seed=seed))
        seed += 10
    for sigma_theta in (0.02, 0.35):
        regimes.append(_make_regime(f"E sigma_theta={sigma_theta}",
                                     omega=0.8, alpha=0.08, beta=1.0,
                                     sigma_theta=sigma_theta, seed=seed))
        seed += 10
    regimes.append(_make_regime("F stress", omega=0.8, alpha=0.08, beta=1.0,
                                 sigma_theta=1.0, R=np.diag(np.square([6.0, 6.0, 0.25])),
                                 seed=seed))
    return regimes


def test2(regimes=None):
    """
    "Compare EKF and PF in regimes B-F"
    """
    if regimes is None:
        regimes = _build_regime_sweep()
    print(f"\nEKF vs. PF across regimes B-F")
    print(f"{'regime':28s} {'RMSE EKF':>9s} {'RMSE PF':>9s} {'max|EKF-PF|':>12s}")
    for regime in regimes:
        traj, Y, omegas = generate_seq(regime)
        ekf_means, _ekf_covs = run_EKF(regime, Y, omegas)

        # PF
        vm = VehicleModel(alpha=regime["alpha"], Q=regime["Q"], seed=505050)
        mm = MeasurementModel(regime["beacon"], beta=regime["beta"], R=regime["R"], seed=505051)
        P0 = initial_P0(regime["sigma_theta"])
        pf = BootstrapParticleFilter(vm, mm, M0_FULL, P0, N=MAIN_N, seed=505052)
        pf_means, _pf_covs, _n_effs = pf.filter(Y, omegas, delta_t=DT)

        rmse_EKF = np.sqrt(np.mean(np.sum((ekf_means[:, :2] - traj[1:, :2]) ** 2, axis=1)))
        rmse_PF = np.sqrt(np.mean(np.sum((pf_means[:, :2] - traj[1:, :2]) ** 2, axis=1)))
        max_diff = np.max(np.linalg.norm(ekf_means[:, :2] - pf_means[:, :2], axis=1))
        print(f"{regime['name']:28s} {rmse_EKF:9.4f} {rmse_PF:9.4f} {max_diff:12.4f}")


def run_EKF(regime: dict, Y: np.ndarray, omegas: np.ndarray):
    vm = VehicleModel(alpha=regime["alpha"], Q=regime["Q"], seed=0)
    mm = MeasurementModel(regime["beacon"], beta=regime["beta"], R=regime["R"], seed=0)
    P0 = initial_P0(regime["sigma_theta"])
    ekf = ExtendedKalmanFilter(vm, mm, M0_FULL, P0)
    return ekf.filter(Y, omegas, delta_t=DT)


def run_PF_with_snapshots(regime: dict, Y: np.ndarray, omegas: np.ndarray, *, N: int, seed: int):
    """
    `BootstrapParticleFilter.filter()` with a snapshot of pi_{k}k} at each k in `SELECTED_KS`
    """
    vm = VehicleModel(alpha=regime["alpha"], Q=regime["Q"], seed=seed)
    mm = MeasurementModel(regime["beacon"], beta=regime["beta"], R=regime["R"], seed=seed + 1)
    P0 = initial_P0(regime["sigma_theta"])
    pf = BootstrapParticleFilter(vm, mm, M0_FULL, P0, N=N, seed=seed + 2)

    snapshots = {}
    for k in range(T):
        pf.predict(omegas[k], delta_t=DT)
        pf.update(Y[k])
        if k in SELECTED_KS:
            snapshots[k] = (pf.particles.copy(), pf.weights.copy())
    return snapshots


def cov_ellipse(mean_xy, 
                cov_xy, 
                *, 
                n_std=2.0, 
                **kwargs):
    from matplotlib.patches import Ellipse

    vals, vecs = np.linalg.eigh(cov_xy)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    width, height = 2 * n_std * np.sqrt(vals)
    return Ellipse(xy=mean_xy, 
                   width=width, 
                   height=height, 
                   angle=angle,
                   **kwargs)


def test1(regime, Y, omegas, traj, 
          *, 
          plot_path=None):
    """
    particle cloud
    EKF Gaussian
    """
    if plot_path is None:
        plot_path = f"ekf_vs_pf_cloud_{regime['name'][0]}.png"
    print(f"\nEKF vs. PF particle cloud: {regime['name']}")
    ekf_means, ekf_covs = run_EKF(regime, Y, omegas)
    snapshots = run_PF_with_snapshots(regime, Y, omegas, N=MAIN_N, seed=303030)

    plot_test1(regime, snapshots, ekf_means, ekf_covs, traj, plot_path)

    for k in SELECTED_KS:
        particles, weights = snapshots[k]
        pf_mean = weights @ particles[:, :2]
        diff = pf_mean - ekf_means[k, :2]
        print(f"k={k:3d}  PF mean - EKF mean (x,y) = ({diff[0]:.4f}, {diff[1]:.4f})")


def plot_test1(regime, snapshots, ekf_means, ekf_covs, traj, plot_path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(SELECTED_KS), figsize=(5 * len(SELECTED_KS), 5))
    fig.suptitle(
        f"Regime {regime['name']}:  "
        rf"$\omega={regime['omega']}$ rad/s,  "
        rf"$\alpha={regime['alpha']}$,  $\beta={regime['beta']}$"
    )
    for ax, k in zip(axes, SELECTED_KS):
        particles, weights = snapshots[k]
        ax.scatter(particles[:, 0], particles[:, 1], s=weights * len(weights) * 2,
                   alpha=0.3, color="tab:blue", label="PF particles")

        ax.add_patch(cov_ellipse(ekf_means[k, :2], ekf_covs[k, :2, :2],
                                  fill=False, edgecolor="tab:red", linewidth=2,
                                  label="EKF 2σ"))
        ax.plot(*ekf_means[k, :2], "r+", markersize=12, label="EKF mean")
        ax.plot(*traj[k + 1, :2], "k*", markersize=10, label="Hidden state")

        ax.set_title(f"selected time, k = {k}")
        ax.set_xlabel("x (m)")
        ax.set_aspect("equal")
    axes[0].set_ylabel("y (m)")
    axes[0].legend(loc="best", fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"saved plot to {plot_path}")

# 1st derivative
def range_gradient(pos, b):
    d = pos - np.asarray(b)
    r = np.linalg.norm(d)
    return d / r, r

# 2nd derivative
def range_hessian(pos, b):
    u, r = range_gradient(pos, b)
    return (np.eye(2) - np.outer(u, u)) / r


def radial_tangential_std(mean_xy, cov_xy, b):
    """decompose the 2x2 position covariance into radial/tangential std,
    relative to the beacon direction at the current mean"""
    d = mean_xy - np.asarray(b)
    r = np.linalg.norm(d)
    u = d / r if r > 0 else np.array([1.0, 0.0])
    u_perp = np.array([-u[1], u[0]])
    var_r = u @ cov_xy @ u
    var_t = u_perp @ cov_xy @ u_perp
    return np.sqrt(var_r), np.sqrt(var_t)


def test3(regime, *, plot_path="close_pass_radial_tangential.png"):
    """
    close-pass to the beacon

    (1) computes gradient/Hessian norms at the closest point of approach  
    (2) EKF radial/tangential std with and without range.
    """
    print(f"\nclose-pass to beacon: {regime['name']}")
    traj, Y, omegas = generate_seq(regime)

    r_traj = np.linalg.norm(traj[1:, :2] - np.asarray(regime["beacon"]), axis=1)
    k_close = int(np.argmin(r_traj))
    print(f"closest approach at k={k_close}, r={r_traj[k_close]:.4f} m")
    # if r_traj[k_close] < 0.05:
        # print(f"NOTE: near-zero-range -- H_jacobian's r=0 guard is active near k={k_close}")

    u, r = range_gradient(traj[k_close + 1, :2], regime["beacon"])
    Hs = range_hessian(traj[k_close + 1, :2], regime["beacon"])
    print(f"gradient = {np.linalg.norm(u):.6f} (expect 1)")
    print(f"hessian = {np.linalg.norm(Hs, 2):.4f}, 1/r = {1 / r:.4f}")

    ekf_means_range, ekf_covs_range = run_EKF(regime, Y, omegas)
    regime_norange = dict(regime, beta=0.0)
    ekf_means_norange, ekf_covs_norange = run_EKF(regime_norange, Y, omegas)

    std_r_range = np.zeros(T)
    std_t_range = np.zeros(T)
    std_r_norange = np.zeros(T)
    std_t_norange = np.zeros(T)
    for k in range(T):
        std_r_range[k], std_t_range[k] = radial_tangential_std(
            ekf_means_range[k, :2], ekf_covs_range[k, :2, :2], regime["beacon"])
        std_r_norange[k], std_t_norange[k] = radial_tangential_std(
            ekf_means_norange[k, :2], ekf_covs_norange[k, :2, :2], regime["beacon"])

    plot_radial_tangential(std_r_range, std_t_range, std_r_norange, std_t_norange, k_close, plot_path)


def plot_radial_tangential(std_r_range, std_t_range, std_r_norange, std_t_norange, k_close, plot_path):
    import matplotlib.pyplot as plt

    k = np.arange(T)
    fig, (ax_r, ax_t) = plt.subplots(2, 1, sharex=True, figsize=(7, 6))
    ax_r.plot(k, std_r_range, label="beta=1 (range)")
    ax_r.plot(k, std_r_norange, label="beta=0 (no range)")
    ax_r.axvline(k_close, color="gray", linestyle="--", label="closest approach")
    ax_r.set_ylabel("radial std (m)")
    ax_r.set_title("EKF posterior std, radial direction (toward beacon)")
    ax_r.legend()

    ax_t.plot(k, std_t_range, label="beta=1 (range)")
    ax_t.plot(k, std_t_norange, label="beta=0 (no range)")
    ax_t.axvline(k_close, color="gray", linestyle="--")
    ax_t.set_ylabel("tangential std (m)")
    ax_t.set_xlabel("k")
    ax_t.set_title("EKF posterior std, tangential direction")
    ax_t.legend()

    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"saved plot to {plot_path}")


def main():
    traj_c, Y_c, omegas_c = generate_seq(REGIME_C)
    test1(REGIME_C, Y_c, omegas_c, traj_c)

    traj_f, Y_f, omegas_f = generate_seq(REGIME_F)
    test1(REGIME_F, Y_f, omegas_f, traj_f)

    test2()

    test3(REGIME_D_CLOSE)


if __name__ == "__main__":
    main()
