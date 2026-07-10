import argparse

import matplotlib.pyplot as plt
import numpy as np
import thdm

# Choose the default 2HDM type here, or pass --type 1, --type 2, or --type 4.
MODEL_TYPE = 4

# The thdm package takes the bottom and charm quark masses as mq(mq) in the
# MSbar scheme, and the top quark mass as the pole mass. The up, down, and
# strange quark masses are taken at 2 GeV in the MSbar scheme. 
vev = 246.2
MTpole = 172.5
mbmb = 4.183
mcmc = 1.2730
ms_at_2GeV = 93.5e-3
md_at_2GeV = 4.7e-3
mu_at_2GeV = 2.16e-3
melectron = 511e-5
mmuon = 105.6583755e-3
mtau = 1.77693
m_Heavy = 1.6e3

# Default axes arrays to be used for the contour plot.
n_beta = 50
n_sin_delta = 50
beta_values = np.linspace(5e-1, 1.55, n_beta)
sin_delta_values = np.linspace(1e-5, 1.1e-1, n_sin_delta)

# The electron EDM values in e cm for contour levels.
d_e = [1e-31, 1e-30, 1.1e-29]



def normalize_model_type(model_type):
    model_type = str(model_type).lower().replace("type", "").strip()

    if model_type not in {"1", "2", "4"}:
        raise ValueError("model_type must be 1, 2, or 4")

    return int(model_type)


# Diagonalizes the neutral Higgs mass-squared matrix and returns the physical
# masses and the diagonalization matrix R.
def diagonalize_mass_matrix(sin_delta, beta):
    lam1 = 1 / (np.cos(beta)**2 - np.sin(beta)**2) * 125**2 / vev**2
    Z1 = 125**2 / vev**2
    Z3 = 0
    Z4 = 0

    Z5 = -2j * (1 / np.tan(2 * beta)) * sin_delta * m_Heavy**2 / vev**2
    Z7 = -0.5 * np.sin(2 * beta) * lam1 + 1j * sin_delta * m_Heavy**2 / vev**2
    Z6 = np.conj(Z7)

    Y2 = m_Heavy**2 - 0.5 * vev**2 * Z3

    Z345_plus = Z3 + Z4 + np.real(Z5)
    Z345_minus = Z3 + Z4 - np.real(Z5)

    # Neutral Higgs mass-squared matrix divided by v^2.
    M2_over_v2 = np.array([
        [
            Z1,
            np.real(Z6),
            -np.imag(Z6),
        ],
        [
            np.real(Z6),
            Y2 / vev**2 + 0.5 * Z345_plus,
            -0.5 * np.imag(Z5),
        ],
        [
            -np.imag(Z6),
            -0.5 * np.imag(Z5),
            Y2 / vev**2 + 0.5 * Z345_minus,
        ],
    ], dtype=float)

    eigenvalues, eigenvectors = np.linalg.eigh(M2_over_v2)

    # Skip unphysical parameter points with negative eigenvalues.
    if np.any(eigenvalues < 0):
        return np.array([np.nan, np.nan, np.nan]), np.eye(3)

    mass_squared = vev**2 * eigenvalues
    masses = np.sqrt(mass_squared)

    print(f"current parameter point(sin_delta, beta) = ({sin_delta:.3e}, {beta:.6f})....")

    # Convention for diagonalization: R M^2 R^T = diag(m1^2, m2^2, m3^2).
    R = eigenvectors.T

    return masses, R


# Calculates the mixing angles theta_12, theta_13, and theta_23 from the
# diagonalization matrix R.
def get_mixing_angles(R):
    R = np.asarray(R, dtype=float)

    s13 = np.clip(R[2, 0], -1.0, 1.0)

    # From Eq.13 of the notes:
    theta_13 = np.arcsin(s13)
    theta_12 = np.arctan2(R[1, 0], R[0, 0])
    theta_23 = np.arctan2(R[2, 1], R[2, 2])

    return theta_12, theta_13, theta_23


def diagonal_yukawa_entries(label, masses, scale, phase):
    return {
        f"absrho{label}11": scale * masses[0] / vev,
        f"argrho{label}11": phase,
        f"absrho{label}12": 0.0,
        f"argrho{label}12": 0.0,
        f"absrho{label}13": 0.0,
        f"argrho{label}13": 0.0,
        f"absrho{label}21": 0.0,
        f"argrho{label}21": 0.0,
        f"absrho{label}31": 0.0,
        f"argrho{label}31": 0.0,
        f"absrho{label}22": scale * masses[1] / vev,
        f"argrho{label}22": phase,
        f"absrho{label}23": 0.0,
        f"argrho{label}23": 0.0,
        f"absrho{label}32": 0.0,
        f"argrho{label}32": 0.0,
        f"absrho{label}33": scale * masses[2] / vev,
        f"argrho{label}33": phase,
    }


def yukawa_entries(model_type, tan_beta, cot_beta):
    model_type = normalize_model_type(model_type)

    up_masses = (mu_at_2GeV, mcmc, thdm.mtmt(MTpole))
    down_masses = (md_at_2GeV, ms_at_2GeV, mbmb)
    lepton_masses = (melectron, mmuon, mtau)

    if model_type == 1:
        down_scale, down_phase = cot_beta, 0.0
        lepton_scale, lepton_phase = cot_beta, 0.0
    elif model_type == 2:
        down_scale, down_phase = tan_beta, np.pi
        lepton_scale, lepton_phase = tan_beta, np.pi
    else:
        down_scale, down_phase = tan_beta, np.pi
        lepton_scale, lepton_phase = cot_beta, 0.0

    entries = {}
    entries.update(diagonal_yukawa_entries("u", up_masses, cot_beta, 0.0))
    entries.update(diagonal_yukawa_entries("d", down_masses, down_scale, down_phase))
    entries.update(diagonal_yukawa_entries("l", lepton_masses, lepton_scale, lepton_phase))

    return entries


def build_couplings(sin_delta, beta, masses, theta12, theta13, theta23, model_type):
    tan_beta = np.tan(beta)
    cot_beta = 1 / tan_beta

    lam1 = 1 / (np.cos(beta)**2 - np.sin(beta)**2) * 125**2 / vev**2
    Z7 = -0.5 * np.sin(2 * beta) * lam1 + 1j * sin_delta * m_Heavy**2 / vev**2

    coup = {
        "alphaQED": 1 / 129,
        "alphasMZ": 0.1180,
        "sw2": 0.23129,
        "MZ": 91.1880,
        "MW": 80.3692,
        "MTpole": MTpole,
        "mbmb": mbmb,
        "mcmc": mcmc,
        "ms_at_2GeV": ms_at_2GeV,
        "md_at_2GeV": md_at_2GeV,
        "mu_at_2GeV": mu_at_2GeV,
        "theta12": theta12,
        "theta13": theta13,
        "theta23": theta23,
        "melectron": melectron,
        "mmuon": mmuon,
        "mtau": mtau,
        "Mh1": 125,
        "Mh2": masses[1],
        "Mh3": masses[2],
        "MHp": m_Heavy,
        "vev": vev,
        "Z3": 0.0,
        "absZ7": np.abs(Z7),
        "argZ7": np.angle(Z7),
    }
    coup.update(yukawa_entries(model_type, tan_beta, cot_beta))

    return coup


# Calculates the electron EDM in e cm for a given sin_delta and beta.
def calculate_eEDM(sin_delta, beta, model_type=MODEL_TYPE):
    masses, R = diagonalize_mass_matrix(sin_delta, beta)

    # Skip unphysical parameter points with negative eigenvalues.
    if np.any(np.isnan(masses)):
        return np.nan

    theta12, theta13, theta23 = get_mixing_angles(R)
    coup = build_couplings(sin_delta, beta, masses, theta12, theta13, theta23, model_type)

    mythdm = thdm.thdm(coup)
    eEDM_cm = mythdm.electron_EDM() * 1.97327e-14

    return abs(eEDM_cm)


# Draws d_e contour lines in the tan(beta)-sin_delta plane.
def draw_plot(model_type=MODEL_TYPE):
    model_type = normalize_model_type(model_type)

    # Grid:
    # X-axis: sin_delta
    # Y-axis: tan(beta)
    SIN_DELTA, TAN_BETA = np.meshgrid(sin_delta_values, np.tan(beta_values))

    # Evaluate eEDM(sin_delta, beta) at every grid point.
    Z = np.array([
        [calculate_eEDM(sin_delta, beta, model_type) for sin_delta in sin_delta_values]
        for beta in beta_values
    ])

    fig, ax = plt.subplots(figsize=(5.5, 5.5))

    ax.contour(
        SIN_DELTA,
        TAN_BETA,
        Z,
        levels=d_e,
        colors="black",
        linestyles=["-", "--", ":"],
        linewidths=1.2,
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\sin\delta$")
    ax.set_ylabel(r"$\tan\beta$")
    ax.set_title(
        rf"Type {model_type} contour lines of $\mathrm{{d_e}}(\sin\delta, \tan\beta)$"
    )

    plt.tight_layout()
    plt.show()


def parse_args():
    parser = argparse.ArgumentParser(description="Plot eEDM contours for Type 1, 2, or 3 2HDM.")
    parser.add_argument(
        "--type",
        dest="model_type",
        default=MODEL_TYPE,
        choices=("1", "2", "3"),
        help="2HDM type to use for the Yukawa coupling dictionary.",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    draw_plot(args.model_type)