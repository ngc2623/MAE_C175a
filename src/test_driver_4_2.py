"""
Problem 4.1

  Test 1: KF vs. PF agreement on the fixed regime-A sequence, within MC error
  Test 2: replicate-mean-minus-KF bias vs. replicate std, for N in {500, 2000, 5000}
  Test 3: EKF and KF produces the same results under regime A (known heading, alpha = beta = 0)
"""

import numpy as np

from stochastic_model import VehicleModel, MeasurementModel, nominal_headings
from stochastic_model import P0 as initial_P0
from particle_filter import BootstrapParticleFilter
from reduced_kf import reduced_KF
from ekf import ExtendedKalmanFilter

DT = 0.1
T = 100
BEACON = (0.0, 0.0)
M0_FULL = np.array([4.0, 2.0, 0.0, 2.0])

PARTICLE_COUNTS = (500, 2000, 5000)
N_REPLICATES = 20

REGIME_A = dict(
    name="A (exact baseline)",
    omega=0.8,
    alpha=0.0,
    beta=0.0,
    sigma_theta=0.0,
    Q=np.diag(np.square([0.02, 0.02, 0.0, 0.05])),  # Q_theta,theta = 0: known heading
    R=np.diag(np.square([1.5, 1.5, 0.25])),
    data_seed=101,
    meas_seed=102,
)


def generate_seq(regime: dict):
    """fixed ground-truth trajectory + observation sequence"""
    vm = VehicleModel(alpha=regime["alpha"], 
                      Q=regime["Q"], 
                      seed=regime["data_seed"])
    
    omegas = np.full(T, regime["omega"])
    trajectory = vm.simulate(M0_FULL, omegas)

    mm = MeasurementModel(BEACON, beta=regime["beta"], R=regime["R"], seed=regime["meas_seed"])
    means = mm.h(trajectory[1:])
    noise = mm.rng.multivariate_normal(np.zeros(3), mm.R, size=T)
    Y = means + noise

    return trajectory, Y, omegas


def run_KF(regime: dict, Y: np.ndarray):
    z0 = M0_FULL[[0, 1, 3]]
    P0_reduced = np.diag([0.5 ** 2, 0.5 ** 2, 0.2 ** 2])
    Q_reduced = np.diag([regime["Q"][0, 0], 
                         regime["Q"][1, 1], 
                         regime["Q"][3, 3]])
    R_pos = regime["R"][:2, :2]
    thetas = nominal_headings(0.0, regime["omega"], T, delta_t=DT)
    return reduced_KF(z0, P0_reduced, Q_reduced, 
                            R_pos, thetas, 
                            Y[:, :2], delta_t=DT)


def run_EKF(regime: dict, Y: np.ndarray, omegas: np.ndarray):
    vm = VehicleModel(alpha=regime["alpha"], 
                      Q=regime["Q"], 
                      seed=0)
    
    mm = MeasurementModel(BEACON, 
                          beta=regime["beta"], 
                          R=regime["R"], 
                          seed=0)
    P0 = initial_P0(regime["sigma_theta"])
    ekf = ExtendedKalmanFilter(vm, mm, M0_FULL, P0)

    return ekf.filter(Y, omegas, delta_t=DT)


def run_PF(regime: dict, Y: np.ndarray, omegas: np.ndarray, *, N: int, seed: int):
    vm = VehicleModel(alpha=regime["alpha"], Q=regime["Q"], seed=seed)
    mm = MeasurementModel(BEACON, beta=regime["beta"], R=regime["R"], seed=seed + 1)
    P0 = initial_P0(regime["sigma_theta"])
    pf = BootstrapParticleFilter(vm, mm, M0_FULL, P0, N=N, seed=seed + 2)
    return pf.filter(Y, omegas, delta_t=DT)


def compare(regime, Y, omegas, kf_means):
    """
    Function to test "Verify in regime A that the KF and a sufficiently 
    large PF agree within Monte Carlo error on the same observations"
    """
    print(f"\nKalman and Particle Filter Comparison in {regime['name']}")
    N = PARTICLE_COUNTS[-1]
    pf_means, _covs, _n_effs = run_PF(regime, Y, omegas, N=N, seed=909090)
    diff = pf_means[:, :2] - kf_means[:, :2]
    print(f"N = {N}  max |PF - KF| position difference over trajectory: {np.max(np.linalg.norm(diff, axis=1)):.4f} m")
    print(f"PF - KF (x,y) in the final step ({diff[-1,0]:.4f}, {diff[-1,1]:.4f})")

#
# Bias vs. Variability
#
def test2(regime, Y, omegas, kf_means, *, plot_path="bias_vs_variability.png"):
    """
    for each N: replicate-mean average minus KF mean (bias) vs. replicate std
    (variability) -- these are separate things, do not conflate them.
    """
    print(f"\nReplicate bias vs. variability: {regime['name']}")
    final_std = {}
    bias_t, std_t = {}, {}
    for N in PARTICLE_COUNTS:
        replicate_means = np.array([
            run_PF(regime, Y, omegas, N=N, seed=1_000_000 + 13 * N + l)[0][:, :2]
            for l in range(N_REPLICATES)
        ])  # (L, T, 2)
        avg = replicate_means.mean(axis=0)  # (T, 2)
        std = replicate_means.std(axis=0, ddof=1)  # (T, 2)
        bias = avg - kf_means[:, :2]

        bias_t[N] = np.linalg.norm(bias, axis=1)
        std_t[N] = np.linalg.norm(std, axis=1)
        final_std[N] = std_t[N][-1]
        print(f"N={N:5d}  bias (replicate avg - KF) = ({bias[-1,0]:.4f}, {bias[-1,1]:.4f})  "
              f"replicate std = ({std[-1,0]:.4f}, {std[-1,1]:.4f})")

    ratio = final_std[500] / final_std[5000]
    print(f"std ratio N = 500, 5000: {ratio:.2f}  (O(N^-1/2) prediction: {np.sqrt(10):.2f})")
    print("NOTE: a +-2*std band around one run is not a CI for the exact KF mean -- see bias above.")

    plot_test2(bias_t, std_t, plot_path)

#
# plot bias vs. variability
#
def plot_test2(bias_t, std_t, plot_path):
    import matplotlib.pyplot as plt

    k = np.arange(T)
    fig, (ax_bias, ax_std) = plt.subplots(2, 1, sharex=True, figsize=(7, 6))
    for N in PARTICLE_COUNTS:
        ax_bias.plot(k, bias_t[N], label=f"N={N}")
        ax_std.plot(k, std_t[N], label=f"N={N}")

    ax_bias.set_ylabel("|replicate-mean average - KF mean| (m)")
    ax_bias.set_title("estimated finite-particle bias")
    ax_bias.legend()

    ax_std.set_ylabel("replicate std (m)")
    ax_std.set_xlabel("k")
    ax_std.set_title("replicate-to-replicate variability")
    ax_std.legend()

    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"saved plot to {plot_path}")

#
# EKF reduces to KF with a deterministic heading = 0
#
def test3(regime, Y, omegas, kf_means, kf_covs):
    """
    NOTE: in regime A, deterministic heading (sigma_theta = Q_theta,theta = 0) means
    theta decouples from (x, y, v) so the EKF's (x, y, v) 
    should match the reduced KF
    """
    print(f"\nEKF vs reduced-state KF: {regime['name']}")
    ekf_means, ekf_covs = run_EKF(regime, Y, omegas)

    pos_v_diff = np.abs(ekf_means[:, [0, 1, 3]] - kf_means).max()
    print(f"max |EKF(x,y,v) - KF(x,y,v)| over trajectory: {pos_v_diff:.2e}")

    theta_var = np.abs(ekf_covs[:, 2, 2]).max()
    theta_cross = np.abs(ekf_covs[:, 2, [0, 1, 3]]).max()
    print(f"max heading variance (should be ~0): {theta_var:.10e}")
    print(f"max heading cross-covariance (should be ~0): {theta_cross:.10e}")

    xyv_idx = np.ix_([0, 1, 3], [0, 1, 3])
    cov_diff = max(np.abs(ekf_covs[k][xyv_idx] - kf_covs[k]).max() for k in range(T))
    print(f"max |EKF cov(x,y,v) - KF cov| over trajectory: {cov_diff:.2e}")


def main():
    traj, Y, omegas = generate_seq(REGIME_A)
    kf_means, kf_covs = run_KF(REGIME_A, Y)

    compare(REGIME_A, Y, omegas, kf_means)
    test2(REGIME_A, Y, omegas, kf_means)
    test3(REGIME_A, Y, omegas, kf_means, kf_covs)


if __name__ == "__main__":
    main()
