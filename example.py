#!/usr/bin/env python3

import sys
sys.path.append("./")
import thdm

#---------------------------#
# Template input dictionary #
#---------------------------#

# All dimensionful input parameters need to be given in units of (powers of) GeV.
# Quark masses mq are MSbar at scale mq, i.e. mq(mq).

# Complex values should be given in polar form, i.e. absolute value and argument.
# E.g. rho(u,11) = absrhou11 * exp(i*argrhou11), etc.

# Adapt to your specific situation... The following (non-SM) values are chosen
# completely at random.

testinput = {'alphaQED': 1/129, 'alphasMZ': 0.1180,\
             'sw2': 0.23129,\
             'MZ': 91.1880, 'MW': 80.3692,\
             'MTpole': 172.4, 'mbmb': 4.183, 'mcmc': 1.2730,\
             'ms_at_2GeV': 93.5e-3, 'md_at_2GeV': 4.7e-3, 'mu_at_2GeV': 2.16e-3,\
             'theta12': 0.2, 'theta13': 0.3, 'theta23': 0.1,\
             'melectron': 511e-5, 'mmuon': 105.6583755e-3, 'mtau': 1.77693,\
             'Mh1': 125.2, 'Mh2': 500, 'Mh3': 700, 'MHp': 800,\
             'vev': 246.2,\
             'absrhou11': 1.3e-3, 'argrhou11': 2.,\
             'absrhou12': 17.7e-3, 'argrhou12': 3.,\
             'absrhou13': 1.8e-3, 'argrhou13': 1.,\
             'absrhou21': 2.3e-3, 'argrhou21': 2.1,\
             'absrhou31': 5.4e-3, 'argrhou31': 2.2,\
             'absrhou22': 6.6e-3, 'argrhou22': 2.5,\
             'absrhou23': 0.9e-3, 'argrhou23': 0.3,\
             'absrhou32': 3.2e-3, 'argrhou32': 2.04,\
             'absrhou33': 4.4e-3, 'argrhou33': 2.8,\
             'absrhod11': 1.3e-3, 'argrhod11': 2.,\
             'absrhod12': 17.7e-3, 'argrhod12': 3.,\
             'absrhod13': 1.8e-3, 'argrhod13': 1.,\
             'absrhod21': 2.3e-3, 'argrhod21': 2.1,\
             'absrhod31': 5.4e-3, 'argrhod31': 2.2,\
             'absrhod22': 6.6e-3, 'argrhod22': 2.5,\
             'absrhod23': 0.9e-3, 'argrhod23': 0.3,\
             'absrhod32': 3.2e-3, 'argrhod32': 2.04,\
             'absrhod33': 4.4e-3, 'argrhod33': 2.8,\
             'absrhol11': 1.3e-3, 'argrhol11': 2.,\
             'absrhol12': 17.7e-3, 'argrhol12': 3.,\
             'absrhol13': 1.8e-3, 'argrhol13': 1.,\
             'absrhol21': 2.3e-3, 'argrhol21': 2.1,\
             'absrhol31': 5.4e-3, 'argrhol31': 2.2,\
             'absrhol22': 6.6e-3, 'argrhol22': 2.5,\
             'absrhol23': 0.9e-3, 'argrhol23': 0.3,\
             'absrhol32': 3.2e-3, 'argrhol32': 2.04,\
             'absrhol33': 4.4e-3, 'argrhol33': 2.8,\
             'Z3': 0.1, 'absZ7': 0.2, 'argZ7': 1.9}


# Load the class with the input dictionary as argument:

mythdm = thdm.thdm(testinput)


# The contribution to the electron EDM:

print("The electron EDM is")
print("de = {:.3e} / GeV".format(mythdm.electron_EDM()))
print("\n")


# The decay rates for mu -> e gamma, tau -> e gamma, tau -> mu gamma:

print("The decay rate for mu -> e gamma is")
print("Gamma(mu -> e gamma) = {:.3e} GeV".format(mythdm.Gamma_l_to_lp_gamma(2,1)))
print("\n")
print("The decay rate for mu -> e gamma is")
print("Gamma(tau -> e gamma) = {:.3e} GeV".format(mythdm.Gamma_l_to_lp_gamma(3,1)))
print("\n")
print("The decay rate for mu -> e gamma is")
print("Gamma(tau -> mu gamma) = {:.3e} GeV".format(mythdm.Gamma_l_to_lp_gamma(3,2)))
print("\n")


# The Wilson coefficients can also be returned,
# e.g., cR and cL for mu -> e gamma

print("The Wilson coefficients for the decay mu -> e gamma are")
print("cR = {:.6f}".format(mythdm.cR_llpg(2,1)))
print("cL = {:.6f}".format(mythdm.cL_llpg(2,1)))
print("\n")


#Calculate the up, down, and strange EDMs at 2GeV:

print("The up-quark EDM at scale mu=2GeV is")
print("du = {:.3e} / GeV".format(mythdm.du_2GeV()))
print("\n")
print("The down-quark EDM at scale mu=2GeV is")
print("dd = {:.3e} / GeV".format(mythdm.dd_2GeV()))
print("\n")
print("The strange-quark EDM at scale mu=2GeV is")
print("ds = {:.3e} / GeV".format(mythdm.ds_2GeV()))
print("\n")


#Calculate the up, down, and strange chromo-EDMs at 2GeV:

print("The up-quark chromo-EDM at scale mu=2GeV is")
print("dtu = {:.3e} / GeV".format(mythdm.dtildeu_2GeV()))
print("\n")
print("The down-quark chromo-EDM at scale mu=2GeV is")
print("dtd = {:.3e} / GeV".format(mythdm.dtilded_2GeV()))
print("\n")
print("The strange-quark chromo-EDM at scale mu=2GeV is")
print("dts = {:.3e} / GeV".format(mythdm.dtildes_2GeV()))
print("\n")


#Calculate the gluon chromo-EDMs at 2GeV:

print("The gluon chromo-EDM at scale mu=2GeV is")
print("dw = {:.3e} / GeV^2".format(mythdm.dw_2GeV()))
print("\n")


# Calculate the effective electron up-quark and electron down-quark interactions at 2 GeV:

print("The Wilson cofficients of the effective electron-quark interactions are")
print("C1eu = {:.3e}".format(mythdm.wc_2GeV()['C1eu']))
print("C1ue = {:.3e}".format(mythdm.wc_2GeV()['C1ue']))
print("C2eu = {:.3e}".format(mythdm.wc_2GeV()['C2eu']))
print("\n")
print("C1ed = {:.3e}".format(mythdm.wc_2GeV()['C1ed']))
print("C1de = {:.3e}".format(mythdm.wc_2GeV()['C1de']))
print("C2ed = {:.3e}".format(mythdm.wc_2GeV()['C2ed']))
print("\n")
print("C1es = {:.3e}".format(mythdm.wc_2GeV()['C1es']))
print("C1se = {:.3e}".format(mythdm.wc_2GeV()['C1se']))
print("C2es = {:.3e}".format(mythdm.wc_2GeV()['C2es']))

sys.exit()
