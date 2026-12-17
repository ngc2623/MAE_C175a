"""
Problem 4.1
Tests conditions A and F for Particle Filtering
  Test 1: runs PF at N = 2000.
  Test 2: N = {500, 2000, 5000}

  Test 3: estimates algorithmic Monte Carlo variance conditional on the observations
  Test 4: ? Idk if it's required 

  NOTE: do not foget to explain the "expected O(N^-1/2) standard eviation under scale under suitable conditions
        on the Overleaf
"""

import numpy as np

from stochastic_model import VehicleModel, MeasurementModel, nominal_headings, P0
from particle_filter import BootstrapParticleFilter
from reduced_kf import reduced_KF

# constant parameters
DT = 0.1
T = 100
BEACON = (0.0, 0.0)
M0_FULL = np.array([4.0, 2.0, 0.0, 2.0])

PARTICLE_COUNTS = (500, 2000, 5000)
MAIN_N = 2000
N_REPLICATES = 20
SELECTED_KS = (T // 2 - 1, T - 1)  # mid-trajectory and final-time indices (0-based)

REGIME_A = dict(
    name="A (exact baseline)",
    omega=0.8,
    alpha=0.0,
    beta=0.0,
    sigma_theta=0.0,
    Q=np.diag(np.square([0.02, 0.02, 0.0, 0.05])),  # Q_theta,theta = 0: known heading
    R=np.diag(np.square([1.5, 1.5, 0.25])),
    data_seed=1,
    meas_seed=2,
)

REGIME_F = dict(
    name="F: stress",
    omega=0.8,
    alpha=0.08,
    beta=1.0,
    sigma_theta=1.0,
    Q=np.diag(np.square([0.02, 0.02, 0.015, 0.05])),
    R=np.diag(np.square([6.0, 6.0, 0.25])),
    data_seed=11,
    meas_seed=12,
)


def generate_seq(regime: dict):
    """
    generate fixed observation sequences
    """
    vm = VehicleModel(alpha=regime["alpha"], 
                      Q=regime["Q"], 
                      seed=regime["data_seed"])
  
    mm = MeasurementModel(BEACON, 
                          beta=regime["beta"], 
                          R=regime["R"], 
                          seed=regime["meas_seed"])
 
    omegas = np.full(T, regime["omega"])
    trajectory = vm.simulate(M0_FULL, omegas)
    Y = mm.simulate(trajectory[1:]) 

    return trajectory, Y, omegas


def run_PF(regime: dict, Y: np.ndarray, omegas: np.ndarray, *, N: int, seed: int):

    vm = VehicleModel(alpha=regime["alpha"],
                       Q=regime["Q"],
                         seed=seed)
    
    mm = MeasurementModel(BEACON, 
                          beta=regime["beta"], 
                          R=regime["R"], 
                          seed=seed + 1)
    
    P_init = P0(regime["sigma_theta"])
    pf = BootstrapParticleFilter(vm, mm, M0_FULL, P_init, N=N, seed=seed + 2)
    return pf.filter(Y, omegas, delta_t=DT)


def replicate_PF(regime: dict, 
                    Y: np.ndarray, 
                    omegas: np.ndarray, 
                    *, 
                    N: int, 
                    L: int, 
                    base_seed: int):
    """L independent PF replicates with same fixed sequence

    returns:
        ratio:              N_eff / N
        replicate_means_k:  replicate means (the means computed by each independent particle filter L times)
    """

    # N_eff / N
    ratio = []

    # replicate means
    m_k = {k: [] for k in SELECTED_KS}
    for j in range(L):
        m, _covs, n_effs = run_PF(regime, Y, omegas, N=N, seed=base_seed + 17 * j)
        ratio.append(np.mean(n_effs) / N)
        for k in SELECTED_KS:
            m_k[k].append(m[k])
    m_k = {k: np.array(v) for k, v in m_k.items()}
    return float(np.mean(ratio)), m_k


def test2(regime: dict, Y: np.ndarray, omegas: np.ndarray):
    """
    project instructions say to "compare N in {500, 2000, 5000}; 
    report average N_eff/N and the PF's Monte Carlo variability 
    (replicate spread) for each [regime A and regime F]"
    """
    print(f"Regime {regime['name']}")

    # not sure what to name this variable? 
    # instructions say to "report the PF's Monte Carlo Variability"
    std = {}
    for N in PARTICLE_COUNTS:
        nratio, m_k = replicate_PF(
            regime, Y, omegas, N=N, L=N_REPLICATES, base_seed=1000 * N)
        final_k = SELECTED_KS[-1]
        arr = m_k[final_k][:, :2]  # replicate position means
        std_xy = arr.std(axis=0, ddof=1)
        std[N] = np.linalg.norm(std_xy)
        print(f"N={N:5d}  average (N_eff / N) = {nratio:.3f}   "
              f"replicate std of mean at k = {final_k}: "
              f"({std_xy[0]:.4f}, {std_xy[1]:.4f}) m")

    # O(N^-1/2) 
    if 500 in std and 5000 in std:
        # spread ratio
        ratio = std[500] / std[5000]
        print(f"Standard deviation ratio between N = 500, 5000: {ratio:.2f}\n"
              f"(O(N^-1/2) prediction: {np.sqrt(10):.2f})")


def MC_error(regime: dict, 
             Y: np.ndarray, 
             omegas: np.ndarray,
             exact_means_KF: np.ndarray | None = None):
    """
    Monte Carlo Error
    """
    print(f"Particle Filter Monte Carlo Error (N={MAIN_N}): {regime['name']}")
    # `ratio` denotes N_eff / N
    ratio, replicate_means_k = replicate_PF(regime, Y, omegas, 
                                            N=MAIN_N, L=N_REPLICATES, 
                                            base_seed=2_000_000)
    for k in SELECTED_KS:
        arr = replicate_means_k[k]  # (L, 4)
        avg = arr.mean(axis=0)
        std = arr.std(axis=0, ddof=1)
        print(f"k={k:3d} average replicate mean (x, y) = ({avg[0]:.4f}, {avg[1]:.4f})  "
              f"replicate std (x,y) = ({std[0]:.4f}, {std[1]:.4f})")
        if exact_means_KF is not None:
            kf_xy = exact_means_KF[k, :2]

            # finite particle bias
            bias = avg[:2] - kf_xy
            print(f"        exact KF mean (x,y) = ({kf_xy[0]:.4f}, {kf_xy[1]:.4f})  "
                  f"finite-particle bias = ({bias[0]:.4f}, {bias[1]:.4f})")


def trajectory_rmse(regime: dict, traj: np.ndarray, Y: np.ndarray, omegas: np.ndarray):
    """
    Position error for one trajectory
    """
    #`_ratios` = N_eff / N
    means, _covs, _ratios = run_PF(regime, Y, omegas, N=MAIN_N, seed=424242)
    errors = traj[1:, :2] - means[:, :2]
    rmse = np.sqrt(np.mean(np.sum(errors ** 2, axis=1)))
    print(f"Single-trajectory position RMSE (N={MAIN_N}): {regime['name']}")
    print(f"RMSE_xy = {rmse:.4f} m")


def main():
    for regime in (REGIME_A, REGIME_F):
        traj, Y, omegas = generate_seq(regime)
        test2(regime, Y, omegas)

        exact_kf_means = None
        if regime is REGIME_A:
            z0 = M0_FULL[[0, 1, 3]]
            P0_reduced = np.diag([0.5 ** 2, 0.5 ** 2, 0.2 ** 2])
            Q_reduced = np.diag([regime["Q"][0, 0], 
                                 regime["Q"][1, 1], 
                                 regime["Q"][3, 3]])
            R_pos = regime["R"][:2, :2]
            thetas = nominal_headings(0.0, regime["omega"], T, delta_t=DT)
            Y_pos = Y[:, :2]
            exact_kf_means, _exact_kf_covs = reduced_KF(
                z0, P0_reduced, Q_reduced, R_pos, thetas, Y_pos, delta_t=DT)

        MC_error(regime, Y, omegas, exact_means_KF=exact_kf_means)

        trajectory_rmse(regime, traj, Y, omegas)


if __name__ == "__main__":
    main()
