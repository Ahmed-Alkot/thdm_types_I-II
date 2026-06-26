import numpy as np
import matplotlib.pyplot as plt
import thdm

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
m_Heavy = 1e3

n_beta = 50
n_sin_delta = 50
beta_values = np.linspace(1.0e-1, 1.5, n_beta)
sin_delta_values = -1 * np.logspace(-4, -1, n_sin_delta)

d_e = [1e-31, 1e-30, 1.1e-29]  # e cm


def calculate_eEDM(sin_delta, beta):

    tan_beta = np.tan(beta)
    cot_beta = 1.0 / tan_beta
    z7 = 1j * sin_delta * (m_Heavy**2 / vev**2)

    coup = {
        'alphaQED': 1/129, 'alphasMZ': 0.1180, 'sw2': 0.23129,
        'MZ': 91.1880, 'MW': 80.3692, 'MTpole': MTpole, 'mbmb': mbmb, 'mcmc': mcmc,
        'ms_at_2GeV': ms_at_2GeV, 'md_at_2GeV': md_at_2GeV, 'mu_at_2GeV': mu_at_2GeV,
        'theta12': 0, 'theta13': 0, 'theta23': 0,
        'melectron': melectron, 'mmuon': mmuon, 'mtau': mtau,
        'Mh1': 125.2, 'Mh2': m_Heavy*0.6, 'Mh3': m_Heavy, 'MHp': m_Heavy*1.6,
        'vev': vev,
        'absrhou11': cot_beta * mu_at_2GeV / vev, 'argrhou11': 0.0,
        'absrhou12': 0.0, 'argrhou12': 0.0,
        'absrhou13': 0.0, 'argrhou13': 0.0,
        'absrhou21': 0.0, 'argrhou21': 0.0,
        'absrhou31': 0.0, 'argrhou31': 0.0,
        'absrhou22': cot_beta * mcmc / vev, 'argrhou22': 0.0,
        'absrhou23': 0.0, 'argrhou23': 0.0,
        'absrhou32': 0.0, 'argrhou32': 0.0,
        'absrhou33': cot_beta * thdm.mtmt(MTpole) / vev, 'argrhou33': 0.0,
        'absrhod11': tan_beta * md_at_2GeV / vev, 'argrhod11': np.pi,
        'absrhod12': 0.0, 'argrhod12': 0.0,
        'absrhod13': 0.0, 'argrhod13': 0.0,
        'absrhod21': 0.0, 'argrhod21': 0.0,
        'absrhod31': 0.0, 'argrhod31': 0.0,
        'absrhod22': tan_beta * ms_at_2GeV / vev, 'argrhod22': np.pi,
        'absrhod23': 0.0, 'argrhod23': 0.0,
        'absrhod32': 0.0, 'argrhod32': 0.0,
        'absrhod33': tan_beta * mbmb / vev, 'argrhod33': np.pi,
        'absrhol11': tan_beta * melectron / vev, 'argrhol11': np.pi,
        'absrhol12': 0.0, 'argrhol12': 0.0,
        'absrhol13': 0.0, 'argrhol13': 0.0,
        'absrhol21': 0.0, 'argrhol21': 0.0,
        'absrhol31': 0.0, 'argrhol31': 0.0,
        'absrhol22': tan_beta * mmuon / vev, 'argrhol22': np.pi,
        'absrhol23': 0.0, 'argrhol23': 0.0,
        'absrhol32': 0.0, 'argrhol32': 0.0,
        'absrhol33': tan_beta * mtau / vev, 'argrhol33': np.pi,
        'Z3': 0.0, 'absZ7': abs(z7), 'argZ7': np.angle(z7),
    }
    
    mythdm = thdm.thdm(coup)
    eEDM_cm = mythdm.electron_EDM() * 1.97327e-14

    return abs(eEDM_cm)


def draw_plot():
    # Grid:
    # X-axis: sin_delta
    # Y-axis: beta
    ABS_SIN_DELTA, TAN_BETA = np.meshgrid(abs(sin_delta_values), np.tan(beta_values))

    # Evaluate eEDM(beta, sin_delta) at every grid point
    Z = np.array([
        [calculate_eEDM(sin_delta, beta) for sin_delta in sin_delta_values]
        for beta in beta_values
    ])

    plt.figure(figsize=(7, 5))

    contours = plt.contour(
        ABS_SIN_DELTA,
        TAN_BETA,
        Z,
        levels=d_e,  
    )

    plt.clabel(contours, inline=True, fontsize=8)

    plt.xscale("log")     # because sin_delta_values are logarithmically spaced
    plt.yscale("log") 
    plt.xlabel(r"$|\sin\delta|$")
    plt.ylabel(r"$\tan\beta$")
    plt.title(r"Contour lines of $\mathrm{d_e}(|\sin\delta|, \tan\beta). Type II$")

    plt.colorbar(contours, label="eEDM value")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    draw_plot()

    # print("The electron EDM is")
    # print("de = {:.3e} e cm".format(calculate_eEDM(1.0e-3, 1.47)))