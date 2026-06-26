import numpy as np
import matplotlib.pyplot as plt
import thdm

#The thdm package takes the bottom and charm quark masses as mq(mq) in the MSbar scheme,
#and the top quark mass as the pole mass. The up,down,and strange quark masses are taken at 2 GeV in the MSbar scheme.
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

#the axes arrays to be used for the contour plot 
n_beta = 40
n_sin_delta = 40
beta_values = np.linspace(1e-1, 1.5, n_beta)
sin_delta_values = np.linspace(1e-4, 1e-1, n_sin_delta)

#The electron EDM values in e cm for contour levels
d_e = [1e-31, 1e-30, 1.1e-29]


def calculate_eEDM(sin_delta, beta):

    tan_beta = np.tan(beta)
    cot_beta = 1.0 / tan_beta

    #the Z7 parameter is directly related to the CP-violating phase sin_delta
    #given \lambda_i = 0, i!=5, and \Re[\lambda_5 e^{2i\xi}] = 0
    z7 = 1j * sin_delta * (m_Heavy**2 / vev**2) 

    coup = {
    'alphaQED': 1/129, 'alphasMZ': 0.1180, 'sw2': 0.23129, #The QED and QCD couplings, and the weak mixing angle (squared)
    'MZ': 91.1880, 'MW': 80.3692, 'MTpole': MTpole, 'mbmb': mbmb, 'mcmc': mcmc, 
    'ms_at_2GeV': ms_at_2GeV, 'md_at_2GeV': md_at_2GeV, 'mu_at_2GeV': mu_at_2GeV,
    'theta12': 0, 'theta13': 0, 'theta23': 0, #The neutral higgs mixing angles
    'melectron': melectron, 'mmuon': mmuon, 'mtau': mtau,
    'Mh1': 125.2, 'Mh2': m_Heavy*0.6, 'Mh3': m_Heavy, 'MHp': m_Heavy*1.6,
    'vev': vev,
    #For Type I 2HDM, the Yukawa couplings are given by:
    'absrhou11': cot_beta * mu_at_2GeV / vev, 'argrhou11': 0.0,
    'absrhou12': 0.0, 'argrhou12': 0.0,
    'absrhou13': 0.0, 'argrhou13': 0.0,
    'absrhou21': 0.0, 'argrhou21': 0.0,
    'absrhou31': 0.0, 'argrhou31': 0.0,
    'absrhou22': cot_beta * mcmc / vev, 'argrhou22': 0.0,
    'absrhou23': 0.0, 'argrhou23': 0.0,
    'absrhou32': 0.0, 'argrhou32': 0.0,
    'absrhou33': cot_beta * thdm.mtmt(MTpole) / vev, 'argrhou33': 0.0,
    'absrhod11': cot_beta * md_at_2GeV / vev, 'argrhod11': 0.0,
    'absrhod12': 0.0, 'argrhod12': 0.0,
    'absrhod13': 0.0, 'argrhod13': 0.0,
    'absrhod21': 0.0, 'argrhod21': 0.0,
    'absrhod31': 0.0, 'argrhod31': 0.0,
    'absrhod22': cot_beta * ms_at_2GeV / vev, 'argrhod22': 0.0,
    'absrhod23': 0.0, 'argrhod23': 0.0,
    'absrhod32': 0.0, 'argrhod32': 0.0,
    'absrhod33': cot_beta * mbmb / vev, 'argrhod33': 0.0,
    'absrhol11': cot_beta * melectron / vev, 'argrhol11': 0.0,
    'absrhol12': 0.0, 'argrhol12': 0.0,
    'absrhol13': 0.0, 'argrhol13': 0.0,
    'absrhol21': 0.0, 'argrhol21': 0.0,
    'absrhol31': 0.0, 'argrhol31': 0.0,
    'absrhol22': cot_beta * mmuon / vev, 'argrhol22': 0.0,
    'absrhol23': 0.0, 'argrhol23': 0.0,
    'absrhol32': 0.0, 'argrhol32': 0.0,
    'absrhol33': cot_beta * mtau / vev, 'argrhol33': 0.0,
    'Z3': 0, 'absZ7': abs(z7), 'argZ7': np.angle(z7),
}
    
    mythdm = thdm.thdm(coup)
    eEDM_cm = mythdm.electron_EDM() * 1.97327e-14 #convert from GeV^-1 to e cm

    return abs(eEDM_cm)

#draws d_e contour lines in the tan(beta)-sin_delta plane
def draw_plot():
    # Grid:
    # X-axis: sin_delta
    # Y-axis: tan(beta)
    SIN_DELTA, TAN_BETA = np.meshgrid(sin_delta_values, np.tan(beta_values))

    # Evaluate eEDM(sin_delta, beta) at every grid point
    Z = np.array([
        [calculate_eEDM(sin_delta, beta) for sin_delta in sin_delta_values]
        for beta in beta_values
    ])

    plt.figure(figsize=(7, 5))

    contours = plt.contour(
        SIN_DELTA,
        TAN_BETA,
        Z,
        levels=d_e,  
    )

    plt.clabel(contours, inline=True, fontsize=8)

    plt.xscale("log")     
    plt.yscale("log") 
    plt.xlabel(r"$\sin\delta$")
    plt.ylabel(r"$\tan\beta$")
    plt.title(r"Contour lines of $\mathrm{d_e}(\sin\delta, \tan\beta)$")

    plt.colorbar(contours, label="eEDM value")
    plt.tight_layout()
    plt.show()



if __name__ == "__main__":
    
    #draw the full plot
    draw_plot()

    #or just sample the eEDM calculation for a single point (uncomment)
    #print("The electron EDM is")
    #print("de = {:.3e} e cm".format(calculate_eEDM(1.0e-3, 1.47)))