#!/usr/bin/env python3

import sys
import numpy as np
from scipy.special import spence

#-------------------------------#
# Definitions of loop functions #
#-------------------------------#

# Convert from scipy to my dilog convention, used below
def Li2(x):
    return spence(1-x)

def Cl2(z):
    from scipy import integrate 
    return - integrate.quad(lambda x: np.log(np.absolute(2*np.sin(x/2))), 0, z)[0]

def Phi1(z):
    if z < 1:
        return 4*np.sqrt(z/(1-z)) * Cl2(2*np.arcsin(np.sqrt(z)))
    elif z > 1:
        xi = (1-np.sqrt((z-1)/z))/2
        return np.sqrt(z/(z-1)) * (-4*Li2(xi) + 2*np.log(xi)**2\
               - np.log(4*z)**2 + np.pi**2/3)
    elif z == 1:
        return 5.5451774


def Phi2(x,y):
    def arglam(x,y):
        return (1-x-y)**2 - 4*x*y
    def prePhi1(x,y):
        return (  2*np.log((1+x-y-np.sqrt(arglam(x,y)))/2)\
                   *np.log((1-x+y-np.sqrt(arglam(x,y)))/2)\
                - np.log(x)*np.log(y)\
                - 2*Li2((1+x-y-np.sqrt(arglam(x,y)))/2)\
                - 2*Li2((1-x+y-np.sqrt(arglam(x,y)))/2)\
                + np.pi**2/3)/np.sqrt(arglam(x,y))
    def prePhi2(x,y):
        return 2*(   Cl2(2*np.arccos((x+y-1)/(2*np.sqrt(x*y))))\
                   + Cl2(2*np.arccos((1+x-y)/(2*np.sqrt(x))))\
                   + Cl2(2*np.arccos((1-x+y)/(2*np.sqrt(y)))))/np.sqrt(-arglam(x,y))

    if np.sqrt(x) + np.sqrt(y) < 1:
        if arglam(x,y) > 0:
            return prePhi1(x,y)

    if np.sqrt(x) - np.sqrt(y) > 1:
        if arglam(y/x,1/x) > 0:
            return prePhi1(y/x,1/x)/x

    if np.sqrt(y) - np.sqrt(x) > 1:
        if arglam(x/y,1/y) > 0:
            return prePhi1(x/y,1/y)/y

    if np.sqrt(x) + np.sqrt(y) > 1:
        if arglam(x,y) < 0:
            return prePhi2(x,y)


# The one-loop functions

def g1(x):
    return (x-3)/2/(x-1)**2 + 1/(x-1)**3 * np.log(x)

def g2(x):
    return (x+1)/(x-1)**2 - 2*x/(x-1)**3 * np.log(x)

# The two-loop functions as defined in 2410.17313, 2511.08681

def f1(x):
    return Phi1(1/4/x)

def f2(x):
    return (1-2*x)*f1(x) + 2*(2+np.log(x))

def f3(x,y):
    return y/(x-y)*(f1(x)-f1(y))

def f4(x,y):
    return y/(x-y)*(f2(x)-f2(y))

def f5(x,y):
    def f5t(x):
        return 3*x - (13-6*x)/2 * np.log(x)\
               + (2-x)*(2-3*x)*(Li2(1-1/x) - np.pi**2/6)
    return y/(x-y)*(f5t(x) - f5t(y))

def f6(x,y):
    def f6t(x):
        return -3*x + (1-6*x)/2 * np.log(x)\
               + x*(2-3*x)*(Li2(1-1/x) - np.pi**2/6)
    return y/(x-y)*(f6t(x) - f6t(y))

def f7p(x):
    return (16*x**4 + 4*x**3 - 26*x**2 + (18*x - 3))/(4*x**3) * Phi1(1/4/x)\
           + (8*x**2 - 2*x - 3)/(2*x)\
           - (4*x**5 + 3*x**4 - (1+3)*x**2 + (12*x - 3))/x**3 * Li2(1-x)\
           - (8*x**5 + 6*x**4 - (12*x - 3))/(12*x**3) * np.pi**2\
           - (8*x**5 + 6*x**4 - 8*x**2 + (12*x - 3))/(4*x**3) * np.log(x)**2\
           + (4*x**2 + x + 3)/x * np.log(x)

def f7m(x):
    return (16*x**4 + 4*x**3 + 22*x**2 - (18*x - 3))/(4*x**3) * Phi1(1/4/x)\
           + (8*x**2 - 2*x + 3)/(2*x)\
           - (4*x**5 + 3*x**4 - (1-3)*x**2 - (12*x - 3))/x**3 * Li2(1-x)\
           - (8*x**5 + 6*x**4 + (12*x - 3))/(12*x**3) * np.pi**2\
           - (8*x**5 + 6*x**4 + 4*x**2 - (12*x - 3))/(4*x**3) * np.log(x)**2\
           + (4*x**2 + x - 3)/x * np.log(x)

def f8a(x,y):
    return (1+2*x*y)/(y*(x-1)) * np.log(x)

def f8b(x,y):
    return (12*y**2 - 16*y + 3)/(1-x) * x * Phi1(1/4/y)\
           + (1+10*x*y)/(1-x) * np.log(x)\
           + (12*x**2*y**2 - 16*x*y + 3)/(x-1) * Phi1(1/4/x/y)

def f8c(x):
    return (12*x**2 - 16*x + 3) * Phi1(1/4/x)\
           - 2*(np.log(x) + 2)*(6*x+1)

def f8d(x):
    return (4*x**2 + 3*x) * np.pi**2/9\
           + (8*x**3 + 6*x**2 - 2)/(6*x) * np.log(x)**2\
           - 8*(x+1)/3 * np.log(x)\
           + (8*x**4 + 6*x**3 - 2*x - 3)/(3*x**2) * Li2(1-x)\
           + (2*x**3 - 19*x**2 - 4*x + 3)/(6*x**2) * Phi1(1/4/x)\
           - (8*x - 5)/3

def f8e(x,y):
    return (x**3*y*(3-y) + 3*x**2*y**2 - x*(3*y**2 + 4*y + 1) + y**2 + y)/(2*x**3)\
             * np.log(x)**2\
           + (x**3*(y**3 - 4*y**2 + 3*y) - 3*x**2*y**2*(y-1) + x*y**2*(3*y+1)- y**3)\
             /(2*x**3*(y-1)) * np.log(x) * np.log(y)\
           + (y - x*y - x)/x**2 * np.log(x)\
           + (x**2*(1 - 2*y**2 + 7*y) + x*y*(4*y + 1) - 2*y**2)/(2*x**2*(y-1)) * np.log(y)\
           + ((x**4*(3*y - y**4 + 5*y**3 - 7*y**2) + x**3*(4*y**4 - 8*y**3))/(2*x**4*(y-1))\
              - (x**2*(6*y**4 - y**3 + y**2) - x*(4*y**4 + 2*y**3) + y**4)/(2*x**4*(y-1)))\
             * Phi2(y,y/x)\
           + (x**3*(3*y - y**2) + 3*x**2*y**2 - x*y*(3*y + 4) + y**2 + y)/x**3 * Li2(1-x)\
           + (4*x**3 + 6*x**2 - 6*x + 1)/(2*x**3*(y-1)) * y * Phi1(1/4/x)\
           + (x*y*(2-x) + x - y)/x**2

def f9(x):
    return x * Phi1(1/4/x) - np.log(x) - 2

def f10(x,y):
    return (np.log(y) - x * Phi1(1/4/x) + x/y * Phi1(y/4/x))/(1-y)

def f11(x,y):
    return (y*x - x**2 + 2*x - 1)/(y**2*(y-x)) * np.log(x) * np.log(y)\
           + (2*x - y - 2)/(y*(y-x)) * np.log(y)\
           + (2*x - 1)/(x**2*(x-y)) * np.log(x)**2\
           + (y*x + 2*y - 2*x**2)/(x*y*(y-x)) * np.log(x)\
           + 2*(x - 1)/(x*y)\
           + (2*y*x**2 - y**2*x - x*y - y - x**3 + 3*x**2 - 3*x + 1)/(y**2*x*(y-x))\
             * Phi2(y/x,1/x)\
           + 2*(y - 2*x*y + x**3 - 2*x**2 + x)/(x**2*y**2) * Li2(1-x)\
           + (2*x**2 - 4*x + 1)/(x**2*(x-y)) * Phi1(1/4/x)

def f12a(x,y):
    return   (12*x*y**2 - 16*x*y + 3*x)/(1-x)/(1-y) * Phi1(1/4/y)\
           - (12*x**2*y**2 - 16*x*y + 3)/(1-x)/(1-y) * Phi1(1/4/x/y)\
           + (12*x*y**2 - 2*x*y + 2*y - 1)/(1-x)/(1-y)/y * np.log(x)

def f12b(x):
    return   (4*x**2 + 3*x)/12 * np.pi**2\
           + (4*x**3 + 3*x**2 - 1)/x * np.log(x)**2\
           - (2*x+5) * np.log(x)\
           + (8*x**4 + 6*x**3 - 2*x - 9)/(4*x**2) * Li2(1-x)\
           + (38*x**3 - 49*x**2 - 16*x + 9)/(8*x**2) * Phi1(1/4/x)\
           - (8*x - 11)/4

def f12c(x):
    return   (4*x**2 + 3*x)/6 * np.pi**2\
           + (4*x**3 + 3*x**2 - 1)/2/x * np.log(x)**2\
           - (8*x+11)/2 * np.log(x)\
           + (16*x**4 + 12*x**3 - 4*x - 9)/(4*x**2) * Li2(1-x)\
           + (22*x**3 - 53*x**2 - 14*x + 9)/(8*x**2) * Phi1(1/4/x)\
           - (16*x - 13)/4

def f13(x):
    return   1 - 4*x - (4*x+1) * np.log(x)\
           - (8*x**2 + 2*x - 1)/2/x * Phi1(1/4/x)\
           + (4*x**3 + 3*x**2 - 1)/2/x * (np.log(x)**2 + 2*Li2(1-x))\
           + (4*x**2 + 3*x)/6 * np.pi**2

def f14(x):
    return   (6*x**2 - 5*x - 1)/(4*x-1)**3 * np.log(x)\
           - (2*x - 3)/2/(4*x-1)**2\
           - (6*x**3 - 6*x**2 + 3*x)/(4*x-1)**3 * Phi1(1/4/x)

def f15(x):
    return x/(x-1)**4 * np.log(x) + (x**2 - 5*x - 2)/6/(x-1)**3

def f16(x,y):
    return   x*np.log(x)/(x**2 - x*y - x + y)\
           + y*np.log(y)/(y**2 - x*y + x - y)




#--------------------------------#
# RG for alphas and quark masses #
#--------------------------------#

# All QCD running at one-loop

# https://arxiv.org/abs/hep-ph/0004189

### Running alphas ###
# b0 = 11 - nf*2/3

def as5(asMZ, MZ, mu0):
    b0 = 23/3
    return asMZ/(1 - b0*asMZ/2/np.pi * np.log(MZ/mu0))

def as4(asMZ, MZ, mbmb, mu0):
    as4mb = as5(asMZ, MZ, mbmb)
    b0 = 25/3
    return as4mb/(1 - b0*as4mb/2/np.pi * np.log(mbmb/mu0))

def as3(asMZ, MZ, mbmb, mcmc, mu0):
    as3mc = as4(asMZ, MZ, mbmb, mcmc)
    b0 = 27/3
    return as3mc/(1 - b0*as3mc/2/np.pi * np.log(mcmc/mu0))


### Running quark masses

def mq5(asMZ, MZ, mqmu, mu, mu0):
    b0 = 23/3
    g0 = 8
    return mqmu * (as5(asMZ, MZ, mu0)/as5(asMZ, MZ, mu))**(g0/2/b0)

def mq4(asMZ, MZ, mbmb, mqmu, mu, mu0):
    b0 = 25/3
    g0 = 8
    return mqmu * (as4(asMZ, MZ, mbmb, mu0)/as4(asMZ, MZ, mbmb, mu))**(g0/2/b0)

def mq3(asMZ, MZ, mbmb, mcmc, mqmu, mu, mu0):
    b0 = 27/3
    g0 = 8
    return mqmu * (as3(asMZ, MZ, mbmb, mcmc, mu0)/as3(asMZ, MZ, mbmb, mcmc, mu))**(g0/2/b0)

def mtmt(MT):
    # From On-shell mass to MSbar, fit formula obtained at 3loop with RunDec
    c1 = -1.0627944799720261
    c2 = 0.9474491746680962
    c3 = 0.000018165105823240432
    mt = c1 + c2*MT + c3*MT**2
    return mt



#--------------------------#
# Wilson coefficient class #
#--------------------------#

def dict_to_list(dictionary, order_list):
    """ Create a list from dictionary, according to ordering in order_list """
    #assert sorted(order_list) == sorted(dictionary.keys())
    wc_list = []
    for wc_name in order_list:
        wc_list.append(dictionary[wc_name])
    return wc_list

def list_to_dict(wc_list, order_list):
    """ Create a dictionary from a list wc_list, using keys in order_list """
    #assert len(order_list) == len(wc_list)
    wc_dict = {}
    for wc_ind in range(len(order_list)):
        wc_dict[order_list[wc_ind]] = wc_list[wc_ind]
    return wc_dict



class WC(object):
    def __init__(self, wc_init_dict, input_dict):
        """
        Take a dictionary of initial conditions for the Wilson coefficients at mu = mtmt

        Use QCD and QED anomalous dimension to return LL Wilson coefficient at mu = 2GeV
        through successive running and matching at heavy-quark thresholds

        The possible keys for the (dimensionless) Wilson coefficients are
        (entries that are not specified explicitly will be set to zero):

              'C1u', 'C2u', 'C3u', 'C4u',
              'C1d', 'C2d', 'C3d', 'C4d',
              'C1s', 'C2s', 'C3s', 'C4s',
              'C1c', 'C2c', 'C3c', 'C4c',
              'C1b', 'C2b', 'C3b', 'C4b',
              'Cwbo',
              'C1ud', 'C2ud', 'C1du', 'C2du', 'C3ud', 'C4ud',
              'C1us', 'C2us', 'C1su', 'C2su', 'C3us', 'C4us',
              'C1ds', 'C2ds', 'C1sd', 'C2sd', 'C3ds', 'C4ds',
              'C1uc', 'C2uc', 'C1cu', 'C2cu', 'C3uc', 'C4uc',
              'C1dc', 'C2dc', 'C1cd', 'C2cd', 'C3dc', 'C4dc',
              'C1sc', 'C2sc', 'C1cs', 'C2cs', 'C3sc', 'C4sc',
              'C1ub', 'C2ub', 'C1bu', 'C2bu', 'C3ub', 'C4ub',
              'C1db', 'C2db', 'C1bd', 'C2bd', 'C3db', 'C4db',
              'C1sb', 'C2sb', 'C1bs', 'C2bs', 'C3sb', 'C4sb',
              'C1cb', 'C2cb', 'C1bc', 'C2bc', 'C3cb', 'C4cb',
              'C1eu', 'C1ue', 'C2eu',
              'C1ed', 'C1de', 'C2ed',
              'C1es', 'C1se', 'C2es',
              'C1ec', 'C1ce', 'C2ec',
              'C1eb', 'C1be', 'C2eb',
              'C1muu', 'C1umu', 'C2muu',
              'C1mud', 'C1dmu', 'C2mud',
              'C1mus', 'C1smu', 'C2mus',
              'C1tauu', 'C1utau', 'C2tauu',
              'C1taud', 'C1dtau', 'C2taud',
              'C1taus', 'C1stau', 'C2taus',
              'C5e'

        The possible keys in input_dict for the fermion masses and couplings are
        (all entries must be provided):

         'mu_at_2GeV', 'md_at_2GeV', 'ms_at_2GeV', 'mcmc', 'mbmb', 'MTpole',
         'melectron', 'mmuon', 'mtau',
         'alphasMZ', 'aMZinv', 'MZ', 'vev'
        The masses should be mu(2GeV), md(2GeV), ms(2GeV), mb(mb), mc(mc),
        and the top pole mass.
        """

        self.wc5_name_list = ['C1u', 'C2u', 'C3u', 'C4u', 'C1d', 'C2d', 'C3d', 'C4d',\
                              'C1s', 'C2s', 'C3s', 'C4s', 'C1c', 'C2c', 'C3c', 'C4c',\
                              'C1b', 'C2b', 'C3b', 'C4b', 'Cwbo',\
                              'C1ud', 'C2ud', 'C1du', 'C2du', 'C3ud', 'C4ud',\
                              'C1us', 'C2us', 'C1su', 'C2su', 'C3us', 'C4us',\
                              'C1ds', 'C2ds', 'C1sd', 'C2sd', 'C3ds', 'C4ds',\
                              'C1uc', 'C2uc', 'C1cu', 'C2cu', 'C3uc', 'C4uc',\
                              'C1dc', 'C2dc', 'C1cd', 'C2cd', 'C3dc', 'C4dc',\
                              'C1sc', 'C2sc', 'C1cs', 'C2cs', 'C3sc', 'C4sc',\
                              'C1ub', 'C2ub', 'C1bu', 'C2bu', 'C3ub', 'C4ub',\
                              'C1db', 'C2db', 'C1bd', 'C2bd', 'C3db', 'C4db',\
                              'C1sb', 'C2sb', 'C1bs', 'C2bs', 'C3sb', 'C4sb',\
                              'C1cb', 'C2cb', 'C1bc', 'C2bc', 'C3cb', 'C4cb',\
                              'C1eu', 'C1ue', 'C2eu', 'C1ed', 'C1de', 'C2ed',\
                              'C1es', 'C1se', 'C2es', 'C1ec', 'C1ce', 'C2ec',\
                              'C1eb', 'C1be', 'C2eb', 'C1muu', 'C1umu', 'C2muu',\
                              'C1mud', 'C1dmu', 'C2mud','C1mus', 'C1smu', 'C2mus',\
                              'C1tauu', 'C1utau', 'C2tauu','C1taud', 'C1dtau', 'C2taud',\
                              'C1taus', 'C1stau', 'C2taus','C5e']

        self.wc4_name_list = ['C1u', 'C2u', 'C3u', 'C4u','C1d', 'C2d', 'C3d', 'C4d',\
                              'C1s', 'C2s', 'C3s', 'C4s','C1c', 'C2c', 'C3c', 'C4c', 'Cwbo',\
                              'C1ud', 'C2ud', 'C1du', 'C2du', 'C3ud', 'C4ud',\
                              'C1us', 'C2us', 'C1su', 'C2su', 'C3us', 'C4us',\
                              'C1ds', 'C2ds', 'C1sd', 'C2sd', 'C3ds', 'C4ds',\
                              'C1uc', 'C2uc', 'C1cu', 'C2cu', 'C3uc', 'C4uc',\
                              'C1dc', 'C2dc', 'C1cd', 'C2cd', 'C3dc', 'C4dc',\
                              'C1sc', 'C2sc', 'C1cs', 'C2cs', 'C3sc', 'C4sc',\
                              'C1eu', 'C1ue', 'C2eu', 'C1ed', 'C1de', 'C2ed',\
                              'C1es', 'C1se', 'C2es', 'C1ec', 'C1ce', 'C2ec',\
                              'C1muu', 'C1umu', 'C2muu',\
                              'C1mud', 'C1dmu', 'C2mud', 'C1mus', 'C1smu', 'C2mus',\
                              'C1tauu', 'C1utau', 'C2tauu','C1taud', 'C1dtau', 'C2taud',\
                              'C1taus', 'C1stau', 'C2taus','C5e']

        self.wc3_name_list = ['C1u', 'C2u', 'C3u', 'C4u', 'C1d', 'C2d', 'C3d', 'C4d',\
                              'C1s', 'C2s', 'C3s', 'C4s', 'Cwbo',\
                              'C1ud', 'C2ud', 'C1du', 'C2du', 'C3ud', 'C4ud',\
                              'C1us', 'C2us', 'C1su', 'C2su', 'C3us', 'C4us',\
                              'C1ds', 'C2ds', 'C1sd', 'C2sd', 'C3ds', 'C4ds',\
                              'C1eu', 'C1ue', 'C2eu','C1ed', 'C1de', 'C2ed',\
                              'C1es', 'C1se', 'C2es','C1muu', 'C1umu', 'C2muu',\
                              'C1mud', 'C1dmu', 'C2mud','C1mus', 'C1smu', 'C2mus',\
                              'C1tauu', 'C1utau', 'C2tauu','C1taud', 'C1dtau', 'C2taud',\
                              'C1taus', 'C1stau', 'C2taus','C5e']

        self.wcmt = {}

        # Create the WC dictionary. 

        for wc_name in self.wc5_name_list:
            if wc_name in wc_init_dict.keys():
                self.wcmt[wc_name] = wc_init_dict[wc_name]
            else:
                self.wcmt[wc_name] = 0.

        self.alphasMZ = input_dict['alphasMZ']
        self.alphaMZ = input_dict['alphaQED']
        self.MZ = input_dict['MZ']
        self.vev = input_dict['vev']


        # Masses and mass ratios

        self.mu = input_dict['mu_at_2GeV']
        self.md = input_dict['md_at_2GeV']
        self.ms = input_dict['ms_at_2GeV']

        self.mcmc = input_dict['mcmc']
        self.mbmb = input_dict['mbmb']
        self.MT = input_dict['MTpole']

        self.mtmt = mtmt(self.MT)

        self.mcmb = mq4(self.alphasMZ, self.MZ, self.mbmb, self.mcmc, self.mcmc, self.mbmb)
        self.mcmt = mq5(self.alphasMZ, self.MZ, self.mcmb, self.mbmb, self.mtmt)
        self.mbmt = mq5(self.alphasMZ, self.MZ, self.mbmb, self.mbmb, self.mtmt)

        self.msmc = mq3(self.alphasMZ, self.MZ, self.mbmb, self.mcmc, self.ms, 2, self.mcmc)
        self.msmb = mq4(self.alphasMZ, self.MZ, self.mbmb, self.msmc, self.mcmc, self.mbmb)
        self.msmt = mq5(self.alphasMZ, self.MZ, self.msmb, self.mbmb, self.mtmt)

        self.mdmc = mq3(self.alphasMZ, self.MZ, self.mbmb, self.mcmc, self.md, 2, self.mcmc)
        self.mdmb = mq4(self.alphasMZ, self.MZ, self.mbmb, self.mdmc, self.mcmc, self.mbmb)
        self.mdmt = mq5(self.alphasMZ, self.MZ, self.mdmb, self.mbmb, self.mtmt)

        self.mumc = mq3(self.alphasMZ, self.MZ, self.mbmb, self.mcmc, self.mu, 2, self.mcmc)
        self.mumb = mq4(self.alphasMZ, self.MZ, self.mbmb, self.mumc, self.mcmc, self.mbmb)
        self.mumt = mq5(self.alphasMZ, self.MZ, self.mumb, self.mbmb, self.mtmt)

        self.me = input_dict['melectron']
        self.mmu = input_dict['mmuon']
        self.mtau = input_dict['mtau']


    def run(self, nf=None):

        import adm
        import rge

        if nf is None:
            nf = 3
        elif nf == 3:
            pass
        elif nf == 4:
            pass
        else:
            raise Exception("Number of active quark flavors must be nf=3 or nf=4")

        ### Run from mtop to mbottom. ###
        
        ADM5 = adm.full_ADM_5(self.mumt,self.mdmt,self.msmt,self.mcmt,self.mbmt,\
                              self.me,self.mmu,self.mtau,self.vev)

        wc5_mt_list_0 = dict_to_list(self.wcmt, self.wc5_name_list)

        asmt = as5(self.alphasMZ, self.MZ, self.mtmt)
        asmb = as5(self.alphasMZ, self.MZ, self.mbmb)

        Utb = rge.U(ADM5, asmt/asmb, 2, 3, 3)

        wc5_mb_list_0 = np.real_if_close(np.dot(Utb.run(0), wc5_mt_list_0))
        wc5_mb_list_e = np.real_if_close(self.alphaMZ/asmt * (Utb.be00/Utb.bs00)\
                        * np.dot(Utb.run(1), wc5_mt_list_0))

        wc5_mb_0 = list_to_dict(wc5_mb_list_0, self.wc5_name_list)
        wc5_mb_e = list_to_dict(wc5_mb_list_e, self.wc5_name_list)


        ### Match at mbottom. ###
        
        wc5_mb_0.update(Cwbo = wc5_mb_0['Cwbo'] - asmb/8/np.pi*wc5_mb_0['C4b'])
        wc5_mb_0.update(C5e = wc5_mb_0['C5e'] - wc5_mb_0['C1be'])


        if nf == 3:

            #### Run from mbottom to mcharm. ###
        
            ADM4 = adm.full_ADM_4(self.mumt,self.mdmt,self.msmt,self.mcmt,\
                              self.me,self.mmu,self.mtau,self.vev)

            wc4_mb_list_0 = dict_to_list(wc5_mb_0, self.wc4_name_list)
            wc4_mb_list_e = dict_to_list(wc5_mb_e, self.wc4_name_list)

            asmc = as4(self.alphasMZ, self.MZ, self.mbmb, self.mcmc)

            Ubc = rge.U(ADM4, asmb/asmc, 2, 2, 3)

            wc4_mc_list_0 = np.real_if_close(np.dot(Ubc.run(0), wc4_mb_list_0))
            wc4_mc_list_e = np.real_if_close((np.dot(Ubc.run(0), wc4_mb_list_e)\
                                              + self.alphaMZ/asmb * (Ubc.be00/Ubc.bs00)\
                                              * np.dot(Ubc.run(1), wc4_mb_list_0)))

            wc4_mc_0 = list_to_dict(wc4_mc_list_0, self.wc4_name_list)
            wc4_mc_e = list_to_dict(wc4_mc_list_e, self.wc4_name_list)


            ### Match at mcharm. ###
        
            wc4_mc_0.update(Cwbo = wc4_mc_0['Cwbo'] - asmc/8/np.pi*wc4_mc_0['C4c'])
            wc4_mc_0.update(C5e = wc4_mc_0['C5e'] - wc4_mc_0['C1ce'])


            ### Run from mcharm to 2 GeV. ###
        
            ADM3 = adm.full_ADM_3(self.mumt,self.mdmt,self.msmt,\
                                  self.me,self.mmu,self.mtau,self.vev)

            wc3_mc_list_0 = dict_to_list(wc4_mc_0, self.wc3_name_list)
            wc3_mc_list_e = dict_to_list(wc4_mc_e, self.wc3_name_list)

            as2 = as3(self.alphasMZ, self.MZ, self.mbmb, self.mcmc, 2.)

            Uc2 = rge.U(ADM3, asmc/as2, 1, 2, 3)

            wc3_2GeV_list_0 = np.real_if_close(np.dot(Uc2.run(0), wc3_mc_list_0))
            wc3_2GeV_list_e = np.real_if_close((np.dot(Uc2.run(0), wc3_mc_list_e)\
                                                + self.alphaMZ/asmc * (Uc2.be00/Uc2.bs00)\
                                                * np.dot(Uc2.run(1), wc3_mc_list_0)))




            ### Combine WC: ###
            wc3_2GeV_list = wc3_2GeV_list_0 + wc3_2GeV_list_e
            wc3_2GeV = list_to_dict(wc3_2GeV_list, self.wc3_name_list)

            return wc3_2GeV

        elif nf == 4:

            ### Run from mbottom to 2 GeV. ###
        
            ADM4 = adm.full_ADM_4(self.mumt,self.mdmt,self.msmt,self.mcmt,\
                                  self.me,self.mmu,self.mtau,self.vev)

            wc4_mb_list_0 = dict_to_list(wc5_mb_0, self.wc4_name_list)
            wc4_mb_list_e = dict_to_list(wc5_mb_e, self.wc4_name_list)

            as2 = as4(self.alphasMZ, self.MZ, self.mbmb, 2)

            Ub2 = rge.U(ADM4, asmb/as2, 2, 2, 3)
        
            wc4_2GeV_list_0 = np.real_if_close(np.dot(Ub2.run(0), wc4_mb_list_0))
            wc4_2GeV_list_e = np.real_if_close((np.dot(Ub2.run(0), wc4_mb_list_e)\
                                                + self.alphaMZ/asmb * (Ub2.be00/Ub2.bs00)\
                                                * np.dot(Ub2.run(1), wc4_mb_list_0)))

        
            ### Combine WC: ###
            wc4_2GeV_list = wc4_2GeV_list_0 + wc4_2GeV_list_e
            wc4_2GeV = list_to_dict(wc4_2GeV_list, self.wc4_name_list)

            return wc4_2GeV





#------------------------------------#
# Class with observables in the 2HDM #
#------------------------------------#

class thdm(object):
    def __init__(self, input_dict):

        self.ip = input_dict

        # Charges
        self.Qu = 2/3
        self.Qd = -1/3
        self.Qs = -1/3
        self.Qc = 2/3
        self.Qb = -1/3
        self.Qe = -1
        self.Qmu = -1
        self.Qtau = -1

        # Coupling constants
        self.alphaQED = self.ip['alphaQED']
        self.el = np.sqrt(4*np.pi*self.alphaQED)
        self.alphasMZ = self.ip['alphasMZ']
        self.sw = np.sqrt(self.ip['sw2'])
        self.cw = np.sqrt(1-self.ip['sw2'])
        self.vZu = (1/2 - 2*self.Qu*self.sw**2)/self.sw/self.cw
        self.vZd = (-1/2 - 2*self.Qd*self.sw**2)/self.sw/self.cw
        self.vZe = (-1/2 - 2*self.Qe*self.sw**2)/self.sw/self.cw
        self.aZu = -1/2/self.sw/self.cw
        self.aZd = 1/2/self.sw/self.cw
        self.aZe = 1/2/self.sw/self.cw

        self.me = self.ip['melectron']
        self.mmu = self.ip['mmuon']
        self.mtau = self.ip['mtau']

        # Quark masses
        self.MT = self.ip['MTpole']
        self.mbmb = self.ip['mbmb']
        self.mcmc = self.ip['mcmc']
        self.ms = self.ip['ms_at_2GeV']
        self.md = self.ip['md_at_2GeV']
        self.mu = self.ip['mu_at_2GeV']

        # Higgs masses
        self.Mh1 = self.ip['Mh1']
        self.Mh2 = self.ip['Mh2']
        self.Mh3 = self.ip['Mh3']
        self.MHp = self.ip['MHp']

        # Weak gauge boson masses
        self.MZ = self.ip['MZ']
        self.MW = self.ip['MW']

        # Higgs vev, potential parameters
        self.vev = self.ip['vev']
        self.Z3 = self.ip['Z3']
        self.ReZ7 = self.ip['absZ7'] * np.cos(self.ip['argZ7'])
        self.ImZ7 = self.ip['absZ7'] * np.sin(self.ip['argZ7'])

        # Masses and mass ratios
        self.mt = mtmt(self.MT)
        self.xth1 = self.mt**2/self.Mh1**2
        self.xth2 = self.mt**2/self.Mh2**2
        self.xth3 = self.mt**2/self.Mh3**2
        self.xtH = self.mt**2/self.MHp**2
        self.xtz = self.mt**2/self.MZ**2
        self.xtw = self.mt**2/self.MW**2

        self.mcmb = mq4(self.alphasMZ, self.MZ, self.mbmb, self.mcmc, self.mcmc, self.mbmb)
        self.mc = mq5(self.alphasMZ, self.MZ, self.mcmb, self.mbmb, self.mt)
        self.xcz = self.mc**2/self.MZ**2
        self.xch1 = self.mc**2/self.Mh1**2
        self.xch2 = self.mc**2/self.Mh2**2
        self.xch3 = self.mc**2/self.Mh3**2
        self.xcH = self.mc**2/self.MHp**2
        self.xcw = self.mc**2/self.MW**2

        self.mb = mq5(self.alphasMZ, self.MZ, self.mbmb, self.mbmb, self.mt)
        self.xbz = self.mb**2/self.MZ**2
        self.xbh1 = self.mb**2/self.Mh1**2
        self.xbh2 = self.mb**2/self.Mh2**2
        self.xbh3 = self.mb**2/self.Mh3**2

        self.msmc = mq3(self.alphasMZ, self.MZ, self.mbmb, self.mcmc, self.ms, 2, self.mcmc)
        self.msmb = mq4(self.alphasMZ, self.MZ, self.mbmb, self.msmc, self.mcmc, self.mbmb)
        self.msmt = mq5(self.alphasMZ, self.MZ, self.msmb, self.mbmb, self.mt)

        self.mdmc = mq3(self.alphasMZ, self.MZ, self.mbmb, self.mcmc, self.md, 2, self.mcmc)
        self.mdmb = mq4(self.alphasMZ, self.MZ, self.mbmb, self.mdmc, self.mcmc, self.mbmb)
        self.mdmt = mq5(self.alphasMZ, self.MZ, self.mdmb, self.mbmb, self.mt)

        self.mumc = mq3(self.alphasMZ, self.MZ, self.mbmb, self.mcmc, self.mu, 2, self.mcmc)
        self.mumb = mq4(self.alphasMZ, self.MZ, self.mbmb, self.mumc, self.mcmc, self.mbmb)
        self.mumt = mq5(self.alphasMZ, self.MZ, self.mumb, self.mbmb, self.mt)

        self.xtauz = self.ml(3)**2/self.MZ**2
        self.xtauh1 = self.ml(3)**2/self.Mh1**2
        self.xtauh2 = self.ml(3)**2/self.Mh2**2
        self.xtauh3 = self.ml(3)**2/self.Mh3**2

        self.xwH = self.MW**2/self.MHp**2

        self.xzh1 = self.MZ**2/self.Mh1**2
        self.xzh2 = self.MZ**2/self.Mh2**2
        self.xzh3 = self.MZ**2/self.Mh3**2

        self.xwh1 = self.MW**2/self.Mh1**2
        self.xwh2 = self.MW**2/self.Mh2**2
        self.xwh3 = self.MW**2/self.Mh3**2

        self.xHh1 = self.MHp**2/self.Mh1**2
        self.xHh2 = self.MHp**2/self.Mh2**2
        self.xHh3 = self.MHp**2/self.Mh3**2

        # Running strong coupling
        self.alphas_at_mt = as5(self.alphasMZ, self.MZ, self.mt)
        self.alphas_at_mb = as5(self.alphasMZ, self.MZ, self.mbmb)
        self.alphas_at_mc = as4(self.alphasMZ, self.MZ, self.mbmb, self.mcmc)
        self.alphas_at_2GeV = as3(self.alphasMZ, self.MZ, self.mbmb, self.mcmc, 2.)


    # Lepton masses

    def ml(self,i):
       if i==1:
          return self.me
       elif i==2:
          return self.mmu
       elif i==3:
          return self.mtau


    # Higgs mixing angles

    def q1(self,k):
        if k == 1:
            return np.cos(self.ip['theta12'])*np.cos(self.ip['theta13'])
        if k == 2:
            return np.cos(self.ip['theta13'])*np.sin(self.ip['theta12'])
        if k == 3:
            return np.sin(self.ip['theta13'])

    def Req2(self,k):
        if k == 1:
            return - np.cos(self.ip['theta23'])*np.sin(self.ip['theta12'])\
                   - np.cos(self.ip['theta12'])*np.sin(self.ip['theta13'])\
                     *np.sin(self.ip['theta23'])
        if k == 2:
            return np.cos(self.ip['theta12'])*np.cos(self.ip['theta23'])\
                   - np.sin(self.ip['theta12'])*np.sin(self.ip['theta13'])\
                     *np.sin(self.ip['theta23'])
        if k == 3:
            return np.cos(self.ip['theta13'])*np.sin(self.ip['theta23'])

    def Imq2(self,k):
        if k == 1:
            return - np.cos(self.ip['theta12'])*np.cos(self.ip['theta23'])\
                     *np.sin(self.ip['theta13'])\
                   + np.sin(self.ip['theta12'])*np.sin(self.ip['theta23'])
        if k == 2:
            return - np.cos(self.ip['theta23'])*np.sin(self.ip['theta12'])\
                     *np.sin(self.ip['theta13'])\
                   - np.cos(self.ip['theta12'])*np.sin(self.ip['theta23'])
        if k == 3:
            return np.cos(self.ip['theta13'])*np.cos(self.ip['theta23'])

    def q2(self,k):
        return complex(self.Req2(k), self.Imq2(k))

    def q2s(self,k):
        return np.conjugate(self.q2(k))

    def absq2(self,k):
        return np.abs(self.q2(k))


    # Yukawa couplings

    def Rerhou(self,i1,i2):
        if i1 == 1 and i2 == 1:
            return self.ip['absrhou11'] * np.cos(self.ip['argrhou11'])
        if i1 == 1 and i2 == 2:
            return self.ip['absrhou12'] * np.cos(self.ip['argrhou12'])
        if i1 == 1 and i2 == 3:
            return self.ip['absrhou13'] * np.cos(self.ip['argrhou13'])
        if i1 == 2 and i2 == 1:
            return self.ip['absrhou21'] * np.cos(self.ip['argrhou21'])
        if i1 == 3 and i2 == 1:
            return self.ip['absrhou31'] * np.cos(self.ip['argrhou31'])
        if i1 == 2 and i2 == 2:
            return self.ip['absrhou22'] * np.cos(self.ip['argrhou22'])
        if i1 == 2 and i2 == 3:
            return self.ip['absrhou23'] * np.cos(self.ip['argrhou23'])
        if i1 == 3 and i2 == 2:
            return self.ip['absrhou32'] * np.cos(self.ip['argrhou32'])
        if i1 == 3 and i2 == 3:
            return self.ip['absrhou33'] * np.cos(self.ip['argrhou33'])

    def Imrhou(self,i1,i2):
        if i1 == 1 and i2 == 1:
            return self.ip['absrhou11'] * np.sin(self.ip['argrhou11'])
        if i1 == 1 and i2 == 2:
            return self.ip['absrhou12'] * np.sin(self.ip['argrhou12'])
        if i1 == 1 and i2 == 3:
            return self.ip['absrhou13'] * np.sin(self.ip['argrhou13'])
        if i1 == 2 and i2 == 1:
            return self.ip['absrhou21'] * np.sin(self.ip['argrhou21'])
        if i1 == 3 and i2 == 1:
            return self.ip['absrhou31'] * np.sin(self.ip['argrhou31'])
        if i1 == 2 and i2 == 2:
            return self.ip['absrhou22'] * np.sin(self.ip['argrhou22'])
        if i1 == 2 and i2 == 3:
            return self.ip['absrhou23'] * np.sin(self.ip['argrhou23'])
        if i1 == 3 and i2 == 2:
            return self.ip['absrhou32'] * np.sin(self.ip['argrhou32'])
        if i1 == 3 and i2 == 3:
            return self.ip['absrhou33'] * np.sin(self.ip['argrhou33'])

    def rhou(self,i1,i2):
        return complex(self.Rerhou(i1,i2), self.Imrhou(i1,i2))

    def rhous(self,i1,i2):
        return np.conjugate(self.rhou(i1,i2))

    def absrhou(self,i1,i2):
        return np.abs(self.rhou(i1,i2))


    def Rerhod(self,i1,i2):
        if i1 == 1 and i2 == 1:
            return self.ip['absrhod11'] * np.cos(self.ip['argrhod11'])
        if i1 == 1 and i2 == 2:
            return self.ip['absrhod12'] * np.cos(self.ip['argrhod12'])
        if i1 == 1 and i2 == 3:
            return self.ip['absrhod13'] * np.cos(self.ip['argrhod13'])
        if i1 == 2 and i2 == 1:
            return self.ip['absrhod21'] * np.cos(self.ip['argrhod21'])
        if i1 == 3 and i2 == 1:
            return self.ip['absrhod31'] * np.cos(self.ip['argrhod31'])
        if i1 == 2 and i2 == 2:
            return self.ip['absrhod22'] * np.cos(self.ip['argrhod22'])
        if i1 == 2 and i2 == 3:
            return self.ip['absrhod23'] * np.cos(self.ip['argrhod23'])
        if i1 == 3 and i2 == 2:
            return self.ip['absrhod32'] * np.cos(self.ip['argrhod32'])
        if i1 == 3 and i2 == 3:
            return self.ip['absrhod33'] * np.cos(self.ip['argrhod33'])

    def Imrhod(self,i1,i2):
        if i1 == 1 and i2 == 1:
            return self.ip['absrhod11'] * np.sin(self.ip['argrhod11'])
        if i1 == 1 and i2 == 2:
            return self.ip['absrhod12'] * np.sin(self.ip['argrhod12'])
        if i1 == 1 and i2 == 3:
            return self.ip['absrhod13'] * np.sin(self.ip['argrhod13'])
        if i1 == 2 and i2 == 1:
            return self.ip['absrhod21'] * np.sin(self.ip['argrhod21'])
        if i1 == 3 and i2 == 1:
            return self.ip['absrhod31'] * np.sin(self.ip['argrhod31'])
        if i1 == 2 and i2 == 2:
            return self.ip['absrhod22'] * np.sin(self.ip['argrhod22'])
        if i1 == 2 and i2 == 3:
            return self.ip['absrhod23'] * np.sin(self.ip['argrhod23'])
        if i1 == 3 and i2 == 2:
            return self.ip['absrhod32'] * np.sin(self.ip['argrhod32'])
        if i1 == 3 and i2 == 3:
            return self.ip['absrhod33'] * np.sin(self.ip['argrhod33'])

    def rhod(self,i1,i2):
        return complex(self.Rerhod(i1,i2), self.Imrhod(i1,i2))

    def rhods(self,i1,i2):
        return np.conjugate(self.rhod(i1,i2))

    def absrhod(self,i1,i2):
        return np.abs(self.rhod(i1,i2))


    def Rerhol(self,i1,i2):
        if i1 == 1 and i2 == 1:
            return self.ip['absrhol11'] * np.cos(self.ip['argrhol11'])
        if i1 == 1 and i2 == 2:
            return self.ip['absrhol12'] * np.cos(self.ip['argrhol12'])
        if i1 == 1 and i2 == 3:
            return self.ip['absrhol13'] * np.cos(self.ip['argrhol13'])
        if i1 == 2 and i2 == 1:
            return self.ip['absrhol21'] * np.cos(self.ip['argrhol21'])
        if i1 == 3 and i2 == 1:
            return self.ip['absrhol31'] * np.cos(self.ip['argrhol31'])
        if i1 == 2 and i2 == 2:
            return self.ip['absrhol22'] * np.cos(self.ip['argrhol22'])
        if i1 == 2 and i2 == 3:
            return self.ip['absrhol23'] * np.cos(self.ip['argrhol23'])
        if i1 == 3 and i2 == 2:
            return self.ip['absrhol32'] * np.cos(self.ip['argrhol32'])
        if i1 == 3 and i2 == 3:
            return self.ip['absrhol33'] * np.cos(self.ip['argrhol33'])

    def Imrhol(self,i1,i2):
        if i1 == 1 and i2 == 1:
            return self.ip['absrhol11'] * np.sin(self.ip['argrhol11'])
        if i1 == 1 and i2 == 2:
            return self.ip['absrhol12'] * np.sin(self.ip['argrhol12'])
        if i1 == 1 and i2 == 3:
            return self.ip['absrhol13'] * np.sin(self.ip['argrhol13'])
        if i1 == 2 and i2 == 1:
            return self.ip['absrhol21'] * np.sin(self.ip['argrhol21'])
        if i1 == 3 and i2 == 1:
            return self.ip['absrhol31'] * np.sin(self.ip['argrhol31'])
        if i1 == 2 and i2 == 2:
            return self.ip['absrhol22'] * np.sin(self.ip['argrhol22'])
        if i1 == 2 and i2 == 3:
            return self.ip['absrhol23'] * np.sin(self.ip['argrhol23'])
        if i1 == 3 and i2 == 2:
            return self.ip['absrhol32'] * np.sin(self.ip['argrhol32'])
        if i1 == 3 and i2 == 3:
            return self.ip['absrhol33'] * np.sin(self.ip['argrhol33'])

    def rhol(self,i1,i2):
        return complex(self.Rerhol(i1,i2), self.Imrhol(i1,i2))

    def rhols(self,i1,i2):
        return np.conjugate(self.rhol(i1,i2))

    def absrhol(self,i1,i2):
        return np.abs(self.rhol(i1,i2))

    
    def Imrholsq2(self,i1,i2,k):
        return np.imag(self.rhols(i1,i2) * self.q2(k))

    def Imrhousq2(self,i1,i2,k):
        return np.imag(self.rhous(i1,i2) * self.q2(k))

    def Imrhodsq2(self,i1,i2,k):
        return np.imag(self.rhods(i1,i2) * self.q2(k))


    def Rerholsq2(self,i1,i2,k):
        return np.real(self.rhols(i1,i2) * self.q2(k))

    def Rerhousq2(self,i1,i2,k):
        return np.real(self.rhous(i1,i2) * self.q2(k))

    def Rerhodsq2(self,i1,i2,k):
        return np.real(self.rhods(i1,i2) * self.q2(k))


    def Rerholq2s(self,i1,i2,k):
        return self.Rerholsq2(i1,i2,k)

    def Rerhouq2s(self,i1,i2,k):
        return self.Rerhousq2(i1,i2,k)

    def Rerhodq2s(self,i1,i2,k):
        return self.Rerhodsq2(i1,i2,k)



    def Imrhourhols(self,i1,i2,i3,i4):
        return np.imag(self.rhou(i1,i2) * self.rhols(i3,i4))

    def Imrhourhous(self,i1,i2,i3,i4):
        return np.imag(self.rhou(i1,i2) * self.rhous(i3,i4))

    def Imrhodrhols(self,i1,i2,i3,i4):
        return np.imag(self.rhod(i1,i2) * self.rhols(i3,i4))

    def Imrholrhols(self,i1,i2,i3,i4):
        return np.imag(self.rhol(i1,i2) * self.rhols(i3,i4))

    def Imrhodsrhou(self,i1,i2,i3,i4):
        return np.imag(self.rhods(i1,i2) * self.rhou(i3,i4))

    def Imrholsrhou(self,i1,i2,i3,i4):
        return np.imag(self.rhols(i1,i2) * self.rhou(i3,i4))

    def Imrholsrhod(self,i1,i2,i3,i4):
        return np.imag(self.rhols(i1,i2) * self.rhod(i3,i4))

    def Imrholsrhods(self,i1,i2,i3,i4):
        return np.imag(self.rhols(i1,i2) * self.rhods(i3,i4))

    def Imrholrhods(self,i1,i2,i3,i4):
        return np.imag(self.rhol(i1,i2) * self.rhods(i3,i4))

    def Imrhousrhod(self,i1,i2,i3,i4):
        return np.imag(self.rhous(i1,i2) * self.rhod(i3,i4))

    def Imrhourhods(self,i1,i2,i3,i4):
        return np.imag(self.rhou(i1,i2) * self.rhods(i3,i4))

    def Imrholrhous(self,i1,i2,i3,i4):
        return np.imag(self.rhol(i1,i2) * self.rhous(i3,i4))

    def Imrhodrhods(self,i1,i2,i3,i4):
        return np.imag(self.rhod(i1,i2) * self.rhods(i3,i4))

    def Imrhodsrhods(self,i1,i2,i3,i4):
        return np.imag(self.rhods(i1,i2) * self.rhods(i3,i4))

    def Imrhousrhous(self,i1,i2,i3,i4):
        return np.imag(self.rhous(i1,i2) * self.rhous(i3,i4))



    def Imrholsrholsq2sq(self,i1,i2,i3,i4,k):
        return np.imag(self.rhols(i1,i2) * self.rhols(i3,i4) * self.q2(k)**2)

    def Imrhodsrhodsq2sq(self,i1,i2,i3,i4,k):
        return np.imag(self.rhods(i1,i2) * self.rhods(i3,i4) * self.q2(k)**2)

    def Imrhousrhousq2sq(self,i1,i2,i3,i4,k):
        return np.imag(self.rhous(i1,i2) * self.rhous(i3,i4) * self.q2(k)**2)

    def Imrholsrhodsq2sq(self,i1,i2,i3,i4,k):
        return np.imag(self.rhols(i1,i2) * self.rhods(i3,i4) * self.q2(k)**2)



    def ReZ7q2(self,k):
        return self.ReZ7*self.Req2(k) - self.ImZ7*self.Imq2(k)


    #--------------#
    # electron EDM #
    #--------------#

    def electron_EDM(self):

        de_1loop = self.el/32/np.pi**2\
                   * (   self.ml(1)/self.Mh1**2 * self.Imrholsrholsq2sq(1,1,1,1,1)\
                         * (3 + 2*np.log(self.ml(1)**2/self.Mh1**2))\
                       + self.ml(1)/self.Mh2**2 * self.Imrholsrholsq2sq(1,1,1,1,2)\
                         * (3 + 2*np.log(self.ml(1)**2/self.Mh2**2))\
                       + self.ml(1)/self.Mh3**2 * self.Imrholsrholsq2sq(1,1,1,1,3)\
                         * (3 + 2*np.log(self.ml(1)**2/self.Mh3**2))\

                       + self.ml(2)/self.Mh1**2 * self.Imrholsrholsq2sq(2,1,1,2,1)\
                         * (3 + 2*np.log(self.ml(2)**2/self.Mh1**2))\
                       + self.ml(2)/self.Mh2**2 * self.Imrholsrholsq2sq(2,1,1,2,2)\
                         * (3 + 2*np.log(self.ml(2)**2/self.Mh2**2))\
                       + self.ml(2)/self.Mh3**2 * self.Imrholsrholsq2sq(2,1,1,2,3)\
                         * (3 + 2*np.log(self.ml(2)**2/self.Mh3**2))\

                       + self.ml(3)/self.Mh1**2 * self.Imrholsrholsq2sq(3,1,1,3,1)\
                         * (3 + 2*np.log(self.ml(3)**2/self.Mh1**2))\
                       + self.ml(3)/self.Mh2**2 * self.Imrholsrholsq2sq(3,1,1,3,2)\
                         * (3 + 2*np.log(self.ml(3)**2/self.Mh2**2))\
                       + self.ml(3)/self.Mh3**2 * self.Imrholsrholsq2sq(3,1,1,3,3)\
                         * (3 + 2*np.log(self.ml(3)**2/self.Mh3**2))\

                       + 2*self.ml(1)**2/self.Mh1**2/self.vev\
                         * self.q1(1) * self.Imrholsq2(1,1,1)\
                         * (3 + 2*np.log(self.ml(1)**2/self.Mh1**2))\
                       + 2*self.ml(1)**2/self.Mh2**2/self.vev
                         * self.q1(2) * self.Imrholsq2(1,1,2)\
                         * (3 + 2*np.log(self.ml(1)**2/self.Mh2**2))\
                       + 2*self.ml(1)**2/self.Mh3**2/self.vev
                         * self.q1(3) * self.Imrholsq2(1,1,3)\
                         * (3 + 2*np.log(self.ml(1)**2/self.Mh3**2)))


        # Top-quark contribution

        de_2loop_th = 3*self.Qu*self.el*self.alphaQED/16/np.pi**3 * self.mt\
                      * (   1/self.Mh1**2\
                          * (- (   self.Qu * f1(self.xth1)\
                                 + self.vZu*self.vZe/4 * f3(self.xth1, self.xtz))\
                                   * self.Imrhousq2(3,3,1)\
                                   * (self.ml(1)/self.vev * self.q1(1) + self.Rerholsq2(1,1,1))
                             + (   self.Qu * f2(self.xth1)\
                                 + self.vZu*self.vZe/4 * f4(self.xth1, self.xtz))\
                                   * self.Imrholsq2(1,1,1)\
                                   * (self.mt/self.vev * self.q1(1) + self.Rerhouq2s(3,3,1)))
                          + 1/self.Mh2**2\
                          * (- (   self.Qu * f1(self.xth2)\
                                 + self.vZu*self.vZe/4 * f3(self.xth2, self.xtz))\
                                  * self.Imrhousq2(3,3,2)\
                                  * (self.ml(1)/self.vev * self.q1(2) + self.Rerholsq2(1,1,2))
                             + (   self.Qu * f2(self.xth2)\
                                 + self.vZu*self.vZe/4 * f4(self.xth2, self.xtz))\
                                   * self.Imrholsq2(1,1,2)\
                                   * (self.mt/self.vev * self.q1(2) + self.Rerhouq2s(3,3,2)))
                          + 1/self.Mh3**2\
                          * (- (   self.Qu * f1(self.xth3)\
                                 + self.vZu*self.vZe/4 * f3(self.xth3, self.xtz))\
                                   * self.Imrhousq2(3,3,3)\
                                   * (self.ml(1)/self.vev * self.q1(3) + self.Rerholsq2(1,1,3))
                             + (   self.Qu * f2(self.xth3)\
                                 + self.vZu*self.vZe/4 * f4(self.xth3, self.xtz))\
                                   * self.Imrholsq2(1,1,3)\
                                   * (self.mt/self.vev * self.q1(3) + self.Rerhouq2s(3,3,3)))
                          )

        # Charm-quark contribution

        de_2loop_ch = 3*self.Qu*self.el*self.alphaQED/16/np.pi**3 * self.mc\
                      * (   1/self.Mh1**2\
                          * (- (   self.Qu * f1(self.xch1)\
                                 + self.vZu*self.vZe/4 * f3(self.xch1, self.xcz))\
                                   * self.Imrhousq2(2,2,1)\
                                   * (self.ml(1)/self.vev * self.q1(1) + self.Rerholsq2(1,1,1))
                             + (   self.Qu * f2(self.xch1)\
                                 + self.vZu*self.vZe/4 * f4(self.xch1, self.xcz))\
                                   * self.Imrholsq2(1,1,1)\
                                   * (self.mc/self.vev * self.q1(1) + self.Rerhouq2s(2,2,1)))
                          + 1/self.Mh2**2\
                          * (- (   self.Qu * f1(self.xch2)\
                                 + self.vZu*self.vZe/4 * f3(self.xch2, self.xcz))\
                                   * self.Imrhousq2(2,2,2)\
                                   * (self.ml(1)/self.vev * self.q1(2) + self.Rerholsq2(1,1,2))
                             + (   self.Qu * f2(self.xch2)\
                                 + self.vZu*self.vZe/4 * f4(self.xch2, self.xcz))\
                                   * self.Imrholsq2(1,1,2)\
                                   * (self.mc/self.vev * self.q1(2) + self.Rerhouq2s(2,2,2)))
                          + 1/self.Mh3**2\
                          * (- (   self.Qu * f1(self.xch3)\
                                 + self.vZu*self.vZe/4 * f3(self.xch3, self.xcz))\
                                   * self.Imrhousq2(2,2,3)\
                                   * (self.ml(1)/self.vev * self.q1(3) + self.Rerholsq2(1,1,3))
                             + (   self.Qu * f2(self.xch3)\
                                 + self.vZu*self.vZe/4 * f4(self.xch3, self.xcz))\
                                   * self.Imrholsq2(1,1,3)\
                                   * (self.mc/self.vev * self.q1(3) + self.Rerhouq2s(2,2,3)))
                          )

        # Bottom-quark contribution

        de_2loop_bh = 3*self.Qd*self.el*self.alphaQED/16/np.pi**3 * self.mb\
                      * (   1/self.Mh1**2\
                          * (  (   self.Qd * f1(self.xbh1)\
                                 + self.vZd*self.vZe/4 * f3(self.xbh1, self.xbz))\
                                   * self.Imrhodsq2(3,3,1)\
                                   * (self.ml(1)/self.vev * self.q1(1) + self.Rerholsq2(1,1,1))
                             + (   self.Qd * f2(self.xbh1)\
                                 + self.vZd*self.vZe/4 * f4(self.xbh1, self.xbz))\
                                   * self.Imrholsq2(1,1,1)\
                                   * (self.mb/self.vev * self.q1(1) + self.Rerhodq2s(3,3,1)))
                          + 1/self.Mh2**2\
                          * (  (   self.Qd * f1(self.xbh2)\
                                 + self.vZd*self.vZe/4 * f3(self.xbh2, self.xbz))\
                                   * self.Imrhodsq2(3,3,2)\
                                   * (self.ml(1)/self.vev * self.q1(2) + self.Rerholsq2(1,1,2))
                             + (   self.Qd * f2(self.xbh2)\
                                 + self.vZd*self.vZe/4 * f4(self.xbh2, self.xbz))\
                                   * self.Imrholsq2(1,1,2)\
                                   * (self.mb/self.vev * self.q1(2) + self.Rerhodq2s(3,3,2)))
                          + 1/self.Mh3**2\
                          * (  (   self.Qd * f1(self.xbh3)\
                                 + self.vZd*self.vZe/4 * f3(self.xbh3, self.xbz))\
                                   * self.Imrhodsq2(3,3,3)\
                                   * (self.ml(1)/self.vev * self.q1(3) + self.Rerholsq2(1,1,3))
                             + (   self.Qd * f2(self.xbh3)\
                                 + self.vZd*self.vZe/4 * f4(self.xbh3, self.xbz))\
                                   * self.Imrholsq2(1,1,3)\
                                   * (self.mb/self.vev * self.q1(3) + self.Rerhodq2s(3,3,3)))
                          )

        # Tau contribution

        de_2loop_tauh = self.Qe*self.el*self.alphaQED/16/np.pi**3 * self.ml(3)\
                      * (   1/self.Mh1**2\
                          * (  (   self.Qe * f1(self.xtauh1)\
                                 + self.vZe**2/4 * f3(self.xtauh1, self.xtauz))\
                                   * self.Imrholsq2(3,3,1)\
                                   * (self.ml(1)/self.vev * self.q1(1) + self.Rerholsq2(1,1,1))
                             + (   self.Qe * f2(self.xtauh1)\
                                 + self.vZe**2/4 * f4(self.xtauh1, self.xtauz))\
                                   * self.Imrholsq2(1,1,1)\
                                   * (self.ml(3)/self.vev * self.q1(1) + self.Rerholsq2(3,3,1)))
                          + 1/self.Mh2**2\
                          * (  (   self.Qe * f1(self.xtauh2)\
                                 + self.vZe**2/4 * f3(self.xtauh2, self.xtauz))\
                                   * self.Imrholsq2(3,3,2)\
                                   * (self.ml(1)/self.vev * self.q1(2) + self.Rerholsq2(1,1,2))
                             + (   self.Qe * f2(self.xtauh2)\
                                 + self.vZe**2/4 * f4(self.xtauh2, self.xtauz))\
                                   * self.Imrholsq2(1,1,2)\
                                   * (self.ml(3)/self.vev * self.q1(2) + self.Rerholsq2(3,3,2)))
                          + 1/self.Mh3**2\
                          * (  (   self.Qe * f1(self.xtauh3)\
                                 + self.vZe**2/4 * f3(self.xtauh3, self.xtauz))\
                                   * self.Imrholsq2(3,3,3)\
                                   * (self.ml(1)/self.vev * self.q1(3) + self.Rerholsq2(1,1,3))
                             + (   self.Qe * f2(self.xtauh3)\
                                 + self.vZe**2/4 * f4(self.xtauh3, self.xtauz))\
                                   * self.Imrholsq2(1,1,3)\
                                   * (self.ml(3)/self.vev * self.q1(3) + self.Rerholsq2(3,3,3)))
                          )


        # Charged Higgs and top quark contribution
        de_2loop_tHp = self.el*self.alphaQED/64/np.pi**3/self.sw**2/self.MHp**2\
                          * (   self.mt * self.Imrhourhols(3,3,1,1) * f5(self.xtH, self.xtw)\
                              + self.mb * self.Imrhodrhols(3,3,1,1) * f6(self.xtH, self.xtw))

        # Charged Higgs and charm quark contribution
        de_2loop_cHp = self.el*self.alphaQED/128/np.pi**3/self.sw**2 * self.mc/self.MHp**2\
                          * self.Imrhourhols(2,2,1,1)\
                          * ( 13 + 4*np.log(self.xcH) + 4*np.log(self.xcw))\
                          * np.log(self.xwH)/(1-self.xwH)

        # Charged Higgs and tau contribution
        de_2loop_tauHp = self.el*self.alphaQED/128/np.pi**3/self.sw**2 * self.ml(3)/self.MHp**2\
                            * self.Imrholrhols(3,3,1,1)\
                            * np.log(self.xwH)/(1-self.xwH)


        #-----------------------------#
        # Higgs kinetic contributions #
        #-----------------------------#

        # neutral Higgs and Z, non-Barr-Zee
        de_2loop_hZ = - self.alphaQED**2*self.vZe**2/96/np.pi**2/self.sw/self.cw/self.MZ\
                      * (   self.q1(2) * self.Imrholsq2(1,1,2) * (f7p(self.xzh2) - f7p(self.xzh1))\
                          + self.q1(3) * self.Imrholsq2(1,1,3) * (f7p(self.xzh3) - f7p(self.xzh1)))\
                      - self.alphaQED**2*self.aZe**2/96/np.pi**2/self.sw/self.cw/self.MZ\
                      * (   self.q1(2) * self.Imrholsq2(1,1,2) * (f7m(self.xzh2) - f7m(self.xzh1))\
                          + self.q1(3) * self.Imrholsq2(1,1,3) * (f7m(self.xzh3) - f7m(self.xzh1)))

        # remaining contributions
        de_2loop_kin =   self.alphaQED**2*self.vZe/64/np.pi**2/self.MZ\
                       * (   self.q1(2) * self.Imrholsq2(1,1,2)\
                             * (f8a(self.xzh2,self.cw**2) - f8a(self.xzh1,self.cw**2))\
                           + self.q1(3) * self.Imrholsq2(1,1,3)\
                             * (f8a(self.xzh3,self.cw**2) - f8a(self.xzh1,self.cw**2)))\
                       + self.alphaQED**2*self.vZe/64/np.pi**2/self.sw**2/self.MZ\
                       * (   self.q1(2) * self.Imrholsq2(1,1,2)\
                             * (f8b(self.xzh2,self.cw**2) - f8b(self.xzh1,self.cw**2))\
                           + self.q1(3) * self.Imrholsq2(1,1,3)\
                             * (f8b(self.xzh3,self.cw**2) - f8b(self.xzh1,self.cw**2)))\
                       + self.alphaQED**2/32/np.pi**2/self.sw/self.MW\
                       * (   self.q1(2) * self.Imrholsq2(1,1,2)\
                             * (f8c(self.xwh2) - f8c(self.xwh1))\
                           + self.q1(3) * self.Imrholsq2(1,1,3)\
                             * (f8c(self.xwh3) - f8c(self.xwh1)))\
                       + self.alphaQED**2/64/np.pi**2/self.sw**3/self.MW\
                       * (   self.q1(2) * self.Imrholsq2(1,1,2)\
                             * (f8d(self.xwh2) - f8d(self.xwh1))\
                           + self.q1(3) * self.Imrholsq2(1,1,3)\
                             * (f8d(self.xwh3) - f8d(self.xwh1)))\
                       + self.alphaQED**2/64/np.pi**2/self.sw**3/self.MW\
                       * (   self.q1(2) * self.Imrholsq2(1,1,2)\
                             * (f8e(self.xwh2,self.xwH) - f8e(self.xwh1,self.xwH))\
                           + self.q1(3) * self.Imrholsq2(1,1,3)\
                             * (f8e(self.xwh3,self.xwH) - f8e(self.xwh1,self.xwH)))


        #-------------------------------#
        # Higgs potential contributions #
        #-------------------------------#

        # charged Higgs and photon
        de_2loop_HA = self.alphaQED*self.el/32/np.pi**3*self.vev\
                      * (   self.Imrholsq2(1,1,1) * (self.q1(1) * self.Z3 + self.ReZ7q2(1))\
                            * f9(self.xHh1) / self.Mh1**2\
                          + self.Imrholsq2(1,1,2) * (self.q1(2) * self.Z3 + self.ReZ7q2(2))\
                            * f9(self.xHh2) / self.Mh2**2\
                          + self.Imrholsq2(1,1,3) * (self.q1(3) * self.Z3 + self.ReZ7q2(3))\
                            * f9(self.xHh3) / self.Mh3**2)

        # charged Higgs and Z boson
        de_2loop_HZ = self.alphaQED*self.el*self.vZe/128/np.pi**3*self.vev\
                      * (self.cw**2 - self.sw**2)/self.sw/self.cw\
                      * (   self.Imrholsq2(1,1,1) * (self.q1(1) * self.Z3 + self.ReZ7q2(1))\
                            * f10(self.xHh1,self.xzh1) / self.Mh1**2\
                          + self.Imrholsq2(1,1,2) * (self.q1(2) * self.Z3 + self.ReZ7q2(2))\
                            * f10(self.xHh2,self.xzh2) / self.Mh2**2\
                          + self.Imrholsq2(1,1,3) * (self.q1(3) * self.Z3 + self.ReZ7q2(3))\
                            * f10(self.xHh3,self.xzh3) / self.Mh3**2)

        # charged Higgs and W boson
        de_2loop_HW = self.alphaQED*self.el/256/np.pi**3*self.vev/self.sw**2\
                      * (   self.Imrholsq2(1,1,1) * (self.q1(1) * self.Z3 + self.ReZ7q2(1))\
                            * f11(self.xHh1,self.xwh1) / self.Mh1**2\
                          + self.Imrholsq2(1,1,2) * (self.q1(2) * self.Z3 + self.ReZ7q2(2))\
                            * f11(self.xHh2,self.xwh2) / self.Mh2**2\
                          + self.Imrholsq2(1,1,3) * (self.q1(3) * self.Z3 + self.ReZ7q2(3))\
                            * f11(self.xHh3,self.xwh3) / self.Mh3**2)


        de_2loop =   de_2loop_th + de_2loop_ch + de_2loop_bh + de_2loop_tauh\
                   + de_2loop_tHp + de_2loop_cHp + de_2loop_tauHp\
                   + de_2loop_hZ + de_2loop_kin\
                   + de_2loop_HA + de_2loop_HZ + de_2loop_HW

        return de_1loop + de_2loop


    #---------------#
    # mu -> e gamma #
    #---------------#

    def cR_llpg(self,i,j):

        if i == 1:
             exit("(i,j) can only be (2,1), (3,1), (3,2)")
        if i == 2 and j == 2:
             exit("(i,j) can only be (2,1), (3,1), (3,2)")
        if i == 2 and j == 3:
             exit("(i,j) can only be (2,1), (3,1), (3,2)")
        if i == 3 and j == 3:
             exit("(i,j) can only be (2,1), (3,1), (3,2)")

        cR_llpg_1loop = self.vev**2/4\
            * (   1/self.Mh1**2\
                  * (   self.ml(2)/self.ml(i) * self.rhols(i,2) * self.rhols(2,j)\
                         * self.q2(1)**2\
                         * (3 + 2*np.log(self.ml(2)**2/self.Mh1**2))\
                      + self.ml(3)/self.ml(i) * self.rhols(i,3) * self.rhols(3,j)\
                         * self.q2(1)**2\
                         * (3 + 2*np.log(self.ml(3)**2/self.Mh1**2))\
                      - 1/3 * self.rhol(1,i) * self.rhols(1,j) * self.absq2(1)**2\
                      - 1/3 * self.rhol(2,i) * self.rhols(2,j) * self.absq2(1)**2\
                      - 1/3 * self.rhol(3,i) * self.rhols(3,j) * self.absq2(1)**2\
                      + self.ml(i)/self.vev * self.rhols(i,j) * self.q1(1) * self.q2(1)\
                         * (8/3 + 2*np.log(self.ml(i)**2/self.Mh1**2)))\
                + 1/self.Mh2**2\
                  * (   self.ml(2)/self.ml(i) * self.rhols(i,2) * self.rhols(2,j)\
                         * self.q2(2)**2\
                         * (3 + 2*np.log(self.ml(2)**2/self.Mh2**2))\
                      + self.ml(3)/self.ml(i) * self.rhols(i,3) * self.rhols(3,j)\
                         * self.q2(2)**2\
                         * (3 + 2*np.log(self.ml(3)**2/self.Mh2**2))\
                      - 1/3 * self.rhol(1,i) * self.rhols(1,j) * self.absq2(2)**2\
                      - 1/3 * self.rhol(2,i) * self.rhols(2,j) * self.absq2(2)**2\
                      - 1/3 * self.rhol(3,i) * self.rhols(3,j) * self.absq2(2)**2\
                      + self.ml(i)/self.vev * self.rhols(i,j) * self.q1(2) * self.q2(2)\
                         * (8/3 + 2*np.log(self.ml(i)**2/self.Mh2**2)))\
                + 1/self.Mh3**2\
                  * (   self.ml(2)/self.ml(i) * self.rhols(i,2) * self.rhols(2,j)\
                         * self.q2(3)**2\
                         * (3 + 2*np.log(self.ml(2)**2/self.Mh3**2))\
                      + self.ml(3)/self.ml(i) * self.rhols(i,3) * self.rhols(3,j)\
                         * self.q2(3)**2\
                         * (3 + 2*np.log(self.ml(3)**2/self.Mh3**2))\
                      - 1/3 * self.rhol(1,i) * self.rhols(1,j) * self.absq2(3)**2\
                      - 1/3 * self.rhol(2,i) * self.rhols(2,j) * self.absq2(3)**2\
                      - 1/3 * self.rhol(3,i) * self.rhols(3,j) * self.absq2(3)**2\
                      + self.ml(i)/self.vev * self.rhols(i,j) * self.q1(3) * self.q2(3)
                         * (8/3 + 2*np.log(self.ml(i)**2/self.Mh3**2))))


        # Neutral Higgs and top
        cR_llpg_th = 3*self.alphaQED*self.Qu/(4*np.pi) * self.mt/self.ml(i) * self.vev**2\
            * (   1/self.Mh1**2\
                  * (   (   self.Qu * (f2(self.xth1)+f1(self.xth1))\
                          + self.vZu*self.vZe/4 * (f4(self.xth1, self.xtz)+f3(self.xth1, self.xtz)))\
                        * self.rhols(i,j)*self.rhou(3,3)*self.absq2(1)**2\
                      + (   self.Qu * (f2(self.xth1)-f1(self.xth1))\
                          + self.vZu*self.vZe/4 * (f4(self.xth1, self.xtz)-f3(self.xth1, self.xtz)))\
                        * self.rhols(i,j)*self.rhous(3,3)*self.q2(1)**2\
                      + 2*(   self.Qu * f2(self.xth1)\
                            + self.vZu*self.vZe/4 * f4(self.xth1, self.xtz))\
                        * self.mt/self.vev * self.rhols(i,j) * self.q1(1) * self.q2(1))\
                + 1/self.Mh2**2\
                  * (   (   self.Qu * (f2(self.xth2)+f1(self.xth2))\
                          + self.vZu*self.vZe/4 * (f4(self.xth2, self.xtz)+f3(self.xth2, self.xtz)))\
                        * self.rhols(i,j)*self.rhou(3,3)*self.absq2(2)**2\
                      + (   self.Qu * (f2(self.xth2)-f1(self.xth2))\
                          + self.vZu*self.vZe/4 * (f4(self.xth2, self.xtz)-f3(self.xth2, self.xtz)))\
                        * self.rhols(i,j)*self.rhous(3,3)*self.q2(2)**2\
                      + 2*(   self.Qu * f2(self.xth2)\
                            + self.vZu*self.vZe/4 * f4(self.xth2, self.xtz))\
                        * self.mt/self.vev * self.rhols(i,j) * self.q1(2) * self.q2(2))\
                + 1/self.Mh3**2\
                  * (   (   self.Qu * (f2(self.xth3)+f1(self.xth3))\
                          + self.vZu*self.vZe/4 * (f4(self.xth3, self.xtz)+f3(self.xth3, self.xtz)))\
                        * self.rhols(i,j)*self.rhou(3,3)*self.absq2(3)**2\
                      + (   self.Qu * (f2(self.xth3)-f1(self.xth3))\
                          + self.vZu*self.vZe/4 * (f4(self.xth3, self.xtz)-f3(self.xth3, self.xtz)))\
                        * self.rhols(i,j)*self.rhous(3,3)*self.q2(3)**2\
                      + 2*(   self.Qu * f2(self.xth3)\
                            + self.vZu*self.vZe/4 * f4(self.xth3, self.xtz))\
                        * self.mt/self.vev * self.rhols(i,j) * self.q1(3) * self.q2(3)))

        # Neutral Higgs and charm
        cR_llpg_ch = 3*self.alphaQED*self.Qu/(4*np.pi) * self.mc/self.ml(i) * self.vev**2\
            * (   1/self.Mh1**2\
                  * (   (   self.Qu * (f2(self.xch1)+f1(self.xch1))\
                          + self.vZu*self.vZe/4 * (f4(self.xch1, self.xcz)+f3(self.xch1, self.xcz)))\
                        * self.rhols(i,j)*self.rhou(2,2)*self.absq2(1)**2\
                      + (   self.Qu * (f2(self.xch1)-f1(self.xch1))\
                          + self.vZu*self.vZe/4 * (f4(self.xch1, self.xcz)-f3(self.xch1, self.xcz)))\
                        * self.rhols(i,j)*self.rhous(2,2)*self.q2(1)**2\
                      + 2*(   self.Qu * f2(self.xch1)\
                            + self.vZu*self.vZe/4 * f4(self.xch1, self.xcz))\
                        * self.mc/self.vev * self.rhols(i,j) * self.q1(1) * self.q2(1))\
                + 1/self.Mh2**2\
                  * (   (   self.Qu * (f2(self.xch2)+f1(self.xch2))\
                          + self.vZu*self.vZe/4 * (f4(self.xch2, self.xcz)+f3(self.xch2, self.xcz)))\
                        * self.rhols(i,j)*self.rhou(2,2)*self.absq2(2)**2\
                      + (   self.Qu * (f2(self.xch2)-f1(self.xch2))\
                          + self.vZu*self.vZe/4 * (f4(self.xch2, self.xcz)-f3(self.xch2, self.xcz)))\
                        * self.rhols(i,j)*self.rhous(2,2)*self.q2(2)**2\
                      + 2*(   self.Qu * f2(self.xch2)\
                            + self.vZu*self.vZe/4 * f4(self.xch2, self.xcz))\
                        * self.mc/self.vev * self.rhols(i,j) * self.q1(2) * self.q2(2))\
                + 1/self.Mh3**2\
                  * (   (   self.Qu * (f2(self.xch3)+f1(self.xch3))\
                          + self.vZu*self.vZe/4 * (f4(self.xch3, self.xcz)+f3(self.xch3, self.xcz)))\
                        * self.rhols(i,j)*self.rhou(2,2)*self.absq2(3)**2\
                      + (   self.Qu * (f2(self.xch3)-f1(self.xch3))\
                          + self.vZu*self.vZe/4 * (f4(self.xch3, self.xcz)-f3(self.xch3, self.xcz)))\
                        * self.rhols(i,j)*self.rhous(2,2)*self.q2(3)**2\
                      + 2*(   self.Qu * f2(self.xch3)\
                            + self.vZu*self.vZe/4 * f4(self.xch3, self.xcz))\
                        * self.mc/self.vev * self.rhols(i,j) * self.q1(3) * self.q2(3)))

        # Neutral Higgs and bottom
        cR_llpg_bh = 3*self.alphaQED*self.Qd/(4*np.pi) * self.mb/self.ml(i) * self.vev**2\
            * (   1/self.Mh1**2\
                  * (   (   self.Qd * (f2(self.xbh1)+f1(self.xbh1))\
                          + self.vZd*self.vZe/4 * (f4(self.xbh1, self.xbz)+f3(self.xbh1, self.xbz)))\
                        * self.rhols(i,j)*self.rhods(3,3)*self.q2(1)**2\
                      + (   self.Qd * (f2(self.xbh1)-f1(self.xbh1))\
                          + self.vZd*self.vZe/4 * (f4(self.xbh1, self.xbz)-f3(self.xbh1, self.xbz)))\
                        * self.rhols(i,j)*self.rhod(3,3)*self.absq2(1)**2\
                      + 2*(   self.Qd * f2(self.xbh1)\
                            + self.vZd*self.vZe/4 * f4(self.xbh1, self.xbz))\
                        * self.mb/self.vev * self.rhols(i,j) * self.q1(1) * self.q2(1))\
                + 1/self.Mh2**2\
                  * (   (   self.Qd * (f2(self.xbh2)+f1(self.xbh2))\
                          + self.vZd*self.vZe/4 * (f4(self.xbh2, self.xbz)+f3(self.xbh2, self.xbz)))\
                        * self.rhols(i,j)*self.rhods(3,3)*self.q2(2)**2\
                      + (   self.Qd * (f2(self.xbh2)-f1(self.xbh2))\
                          + self.vZd*self.vZe/4 * (f4(self.xbh2, self.xbz)-f3(self.xbh2, self.xbz)))\
                        * self.rhols(i,j)*self.rhod(3,3)*self.absq2(2)**2\
                      + 2*(   self.Qd * f2(self.xbh2)\
                            + self.vZd*self.vZe/4 * f4(self.xbh2, self.xbz))\
                        * self.mb/self.vev * self.rhols(i,j) * self.q1(2) * self.q2(2))\
                + 1/self.Mh3**2\
                  * (   (   self.Qd * (f2(self.xbh3)+f1(self.xbh3))\
                          + self.vZd*self.vZe/4 * (f4(self.xbh3, self.xbz)+f3(self.xbh3, self.xbz)))\
                        * self.rhols(i,j)*self.rhods(3,3)*self.q2(3)**2\
                      + (   self.Qd * (f2(self.xbh3)-f1(self.xbh3))\
                          + self.vZd*self.vZe/4 * (f4(self.xbh3, self.xbz)-f3(self.xbh3, self.xbz)))\
                        * self.rhols(i,j)*self.rhod(3,3)*self.absq2(3)**2\
                      + 2*(   self.Qd * f2(self.xbh3)\
                            + self.vZd*self.vZe/4 * f4(self.xbh3, self.xbz))\
                        * self.mb/self.vev * self.rhols(i,j) * self.q1(3) * self.q2(3)))

        # Neutral Higgs and tau
        cR_llpg_tauh = self.alphaQED*self.Qe/(4*np.pi) * self.mtau/self.ml(i) * self.vev**2\
            * (   1/self.Mh1**2\
                  * (   (   self.Qe * (f2(self.xtauh1)+f1(self.xtauh1))\
                          + self.vZe*self.vZe/4 * (f4(self.xtauh1, self.xtauz)+f3(self.xtauh1, self.xtauz)))\
                        * self.rhols(i,j)*self.rhols(3,3)*self.q2(1)**2\
                      + (   self.Qe * (f2(self.xtauh1)-f1(self.xtauh1))\
                          + self.vZe*self.vZe/4 * (f4(self.xtauh1, self.xtauz)-f3(self.xtauh1, self.xtauz)))\
                        * self.rhols(i,j)*self.rhol(3,3)*self.absq2(1)**2\
                      + 2*(   self.Qe * f2(self.xtauh1)\
                            + self.vZe*self.vZe/4 * f4(self.xtauh1, self.xtauz))\
                        * self.mtau/self.vev * self.rhols(i,j) * self.q1(1) * self.q2(1))\
                + 1/self.Mh2**2\
                  * (   (   self.Qe * (f2(self.xtauh2)+f1(self.xtauh2))\
                          + self.vZe*self.vZe/4 * (f4(self.xtauh2, self.xtauz)+f3(self.xtauh2, self.xtauz)))\
                        * self.rhols(i,j)*self.rhols(3,3)*self.q2(2)**2\
                      + (   self.Qe * (f2(self.xtauh2)-f1(self.xtauh2))\
                          + self.vZe*self.vZe/4 * (f4(self.xtauh2, self.xtauz)-f3(self.xtauh2, self.xtauz)))\
                        * self.rhols(i,j)*self.rhol(3,3)*self.absq2(2)**2\
                      + 2*(   self.Qe * f2(self.xtauh2)\
                            + self.vZe*self.vZe/4 * f4(self.xtauh2, self.xtauz))\
                        * self.mtau/self.vev * self.rhols(i,j) * self.q1(2) * self.q2(2))\
                + 1/self.Mh3**2\
                  * (   (   self.Qe * (f2(self.xtauh3)+f1(self.xtauh3))\
                          + self.vZe*self.vZe/4 * (f4(self.xtauh3, self.xtauz)+f3(self.xtauh3, self.xtauz)))\
                        * self.rhols(i,j)*self.rhols(3,3)*self.q2(3)**2\
                      + (   self.Qe * (f2(self.xtauh3)-f1(self.xtauh3))\
                          + self.vZe*self.vZe/4 * (f4(self.xtauh3, self.xtauz)-f3(self.xtauh3, self.xtauz)))\
                        * self.rhols(i,j)*self.rhol(3,3)*self.absq2(3)**2\
                      + 2*(   self.Qe * f2(self.xtauh3)\
                            + self.vZe*self.vZe/4 * f4(self.xtauh3, self.xtauz))\
                        * self.mtau/self.vev * self.rhols(i,j) * self.q1(3) * self.q2(3)))


        # Charged Higgs and top quark contribution
        cR_llpg_tHp = self.alphaQED/8/np.pi/self.sw**2 * 1/self.ml(i) * self.vev**2/self.MHp**2\
                      * (   self.mt * self.rhou(3,3)*self.rhols(i,j) * f5(self.xtH, self.xtw)\
                          + self.mb * self.rhod(3,3)*self.rhols(i,j) * f6(self.xtH, self.xtw))

        # Charged Higgs and charm quark contribution
        cR_llpg_cHp =   self.alphaQED/16/np.pi/self.sw**2 * self.mc/self.ml(i) * self.vev**2/self.MHp**2\
                      * self.rhou(2,2)*self.rhols(i,j)\
                      * ( 13 + 4*np.log(self.xcH) + 4*np.log(self.xcw))\
                      * np.log(self.xwH)/(1-self.xwH)

        # Charged Higgs and tau contribution
        cR_llpg_tauHp = self.alphaQED/16/np.pi/self.sw**2 * self.mtau/self.ml(i) * self.vev**2/self.MHp**2\
                        * self.rhol(3,3)*self.rhols(i,j)\
                        * np.log(self.xwH)/(1-self.xwH)


        #-----------------------------#
        # Higgs kinetic contributions #
        #-----------------------------#

        # neutral Higgs and Z, non-Barr-Zee
        cR_llpg_hZ = - self.el*self.alphaQED*self.vZe**2/48/np.pi/self.sw/self.cw\
                       * self.vev**2/self.ml(i)/self.MZ\
                       * (   self.q1(2) * self.q2(2) * self.rhols(i,j) * (f7p(self.xzh2) - f7p(self.xzh1))\
                           + self.q1(3) * self.q2(3) * self.rhols(i,j) * (f7p(self.xzh3) - f7p(self.xzh1)))\
                      - self.el*self.alphaQED*self.aZe**2/48/np.pi/self.sw/self.cw\
                       * self.vev**2/self.ml(i)/self.MZ\
                       * (   self.q1(2) * self.q2(2) * self.rhols(i,j) * (f7m(self.xzh2) - f7m(self.xzh1))\
                           + self.q1(3) * self.q2(3) * self.rhols(i,j) * (f7m(self.xzh3) - f7m(self.xzh1)))

        # remaining contributions
        cR_llpg_kin =   self.el*self.alphaQED*self.vZe/32/np.pi*self.vev**2/self.ml(i)/self.MZ\
                       * (   self.q1(2) * self.q2(2) * self.rhols(i,j)\
                             * (f8a(self.xzh2,self.cw**2) - f8a(self.xzh1,self.cw**2))\
                           + self.q1(3) * self.q2(3) * self.rhols(i,j)\
                             * (f8a(self.xzh3,self.cw**2) - f8a(self.xzh1,self.cw**2)))\
                       + self.el*self.alphaQED*self.vZe/32/np.pi/self.sw**2\
                         * self.vev**2/self.ml(i)/self.MZ\
                       * (   self.q1(2) * self.q2(2) * self.rhols(i,j)\
                             * (f8b(self.xzh2,self.cw**2) - f8b(self.xzh1,self.cw**2))\
                           + self.q1(3) * self.q2(3) * self.rhols(i,j)\
                             * (f8b(self.xzh3,self.cw**2) - f8b(self.xzh1,self.cw**2)))\
                       + self.el*self.alphaQED/16/np.pi/self.sw\
                         * self.vev**2/self.ml(i)/self.MW\
                       * (   self.q1(2) * self.q2(2) * self.rhols(i,j) * (f8c(self.xwh2) - f8c(self.xwh1))\
                           + self.q1(3) * self.q2(3) * self.rhols(i,j) * (f8c(self.xwh3) - f8c(self.xwh1)))\
                       + self.el*self.alphaQED/32/np.pi/self.sw**3\
                         * self.vev**2/self.ml(i)/self.MW\
                       * (   self.q1(2) * self.q2(2) * self.rhols(i,j) * (f8d(self.xwh2) - f8d(self.xwh1))\
                           + self.q1(3) * self.q2(3) * self.rhols(i,j) * (f8d(self.xwh3) - f8d(self.xwh1)))\
                       + self.el*self.alphaQED/32/np.pi/self.sw**3\
                         * self.vev**2/self.ml(i)/self.MW\
                       * (   self.q1(2) * self.q2(2) * self.rhols(i,j)\
                             * (f8e(self.xwh2,self.xwH) - f8e(self.xwh1,self.xwH))\
                           + self.q1(3) * self.q2(3) * self.rhols(i,j)\
                             * (f8e(self.xwh3,self.xwH) - f8e(self.xwh1,self.xwH)))


        #-------------------------------#
        # Higgs potential contributions #
        #-------------------------------#

        # charged Higgs and photon
        cR_llpg_HA = self.alphaQED/4/np.pi*self.vev**3/self.ml(i)\
                      * (   self.q2(1) * self.rhols(i,j) * (self.q1(1) * self.Z3 + self.ReZ7q2(1))\
                            * f9(self.xHh1) / self.Mh1**2\
                          + self.q2(2) * self.rhols(i,j) * (self.q1(2) * self.Z3 + self.ReZ7q2(2))\
                            * f9(self.xHh2) / self.Mh2**2\
                          + self.q2(3) * self.rhols(i,j) * (self.q1(3) * self.Z3 + self.ReZ7q2(3))\
                            * f9(self.xHh3) / self.Mh3**2)

        # charged Higgs and Z boson
        cR_llpg_HZ = self.alphaQED*self.vZe/16/np.pi*self.vev**3/self.ml(i)\
                      * (self.cw**2 - self.sw**2)/self.sw/self.cw\
                      * (   self.q2(1) * self.rhols(i,j) * (self.q1(1) * self.Z3 + self.ReZ7q2(1))\
                            * f10(self.xHh1,self.xzh1) / self.Mh1**2\
                          + self.q2(2) * self.rhols(i,j) * (self.q1(2) * self.Z3 + self.ReZ7q2(2))\
                            * f10(self.xHh2,self.xzh2) / self.Mh2**2\
                          + self.q2(3) * self.rhols(i,j) * (self.q1(3) * self.Z3 + self.ReZ7q2(3))\
                            * f10(self.xHh3,self.xzh3) / self.Mh3**2)

        # charged Higgs and W boson
        cR_llpg_HW = self.alphaQED/32/np.pi*self.vev**3/self.MW**2/self.sw**2/self.ml(i)\
                      * (   self.q2(1) * self.rhols(i,j) * (self.q1(1) * self.Z3 + self.ReZ7q2(1))\
                            * f11(self.xHh1,self.xwh1) / self.Mh1**2\
                          + self.q2(2) * self.rhols(i,j) * (self.q1(2) * self.Z3 + self.ReZ7q2(2))\
                            * f11(self.xHh2,self.xwh2) / self.Mh2**2\
                          + self.q2(3) * self.rhols(i,j) * (self.q1(3) * self.Z3 + self.ReZ7q2(3))\
                            * f11(self.xHh3,self.xwh3) / self.Mh3**2)


        cR = cR_llpg_1loop + cR_llpg_th + cR_llpg_ch + cR_llpg_bh + cR_llpg_tauh\
             + cR_llpg_tHp + cR_llpg_cHp + cR_llpg_tauHp\
             + cR_llpg_hZ + cR_llpg_kin\
             + cR_llpg_HA + cR_llpg_HZ + cR_llpg_HW

        return cR


    def cL_llpg(self,i,j):

        if i == 1:
             exit("(i,j) can only be (2,1), (3,1), (3,2)")
        if i == 2 and j == 2:
             exit("(i,j) can only be (2,1), (3,1), (3,2)")
        if i == 2 and j == 3:
             exit("(i,j) can only be (2,1), (3,1), (3,2)")
        if i == 3 and j == 3:
             exit("(i,j) can only be (2,1), (3,1), (3,2)")

        cL_llpg_1loop = self.vev**2/4\
            * (   1/self.Mh1**2\
                  * (   self.ml(2)/self.ml(i) * self.rhol(j,2) * self.rhol(2,i) * self.q2s(1)**2\
                         * (3 + 2*np.log(self.ml(2)**2/self.Mh1**2))\
                      + self.ml(3)/self.ml(i) * self.rhol(j,3) * self.rhol(3,i) * self.q2s(1)**2\
                         * (3 + 2*np.log(self.ml(3)**2/self.Mh1**2))\
                      - 1/3 * self.rhols(i,1) * self.rhol(j,1) * self.absq2(1)**2\
                      - 1/3 * self.rhols(i,2) * self.rhol(j,2) * self.absq2(1)**2\
                      - 1/3 * self.rhols(i,3) * self.rhol(j,3) * self.absq2(1)**2\
                      + self.ml(i)/self.vev * self.rhol(j,i) * self.q1(1) * self.q2s(1)\
                         * (8/3 + 2*np.log(self.ml(i)**2/self.Mh1**2)))\
                + 1/self.Mh2**2\
                  * (   self.ml(2)/self.ml(i) * self.rhol(j,2) * self.rhol(2,i) * self.q2s(2)**2\
                         * (3 + 2*np.log(self.ml(2)**2/self.Mh2**2))\
                      + self.ml(3)/self.ml(i) * self.rhol(j,3) * self.rhol(3,i) * self.q2s(2)**2\
                         * (3 + 2*np.log(self.ml(3)**2/self.Mh2**2))\
                      - 1/3 * self.rhols(i,1) * self.rhol(j,1) * self.absq2(2)**2\
                      - 1/3 * self.rhols(i,2) * self.rhol(j,2) * self.absq2(2)**2\
                      - 1/3 * self.rhols(i,3) * self.rhol(j,3) * self.absq2(2)**2\
                      + self.ml(i)/self.vev * self.rhol(j,i) * self.q1(2) * self.q2s(2)\
                         * (8/3 + 2*np.log(self.ml(i)**2/self.Mh2**2)))\
                + 1/self.Mh3**2\
                  * (   self.ml(2)/self.ml(i) * self.rhol(j,2) * self.rhol(2,i) * self.q2s(3)**2\
                         * (3 + 2*np.log(self.ml(2)**2/self.Mh3**2))\
                      + self.ml(3)/self.ml(i) * self.rhol(j,3) * self.rhol(3,i) * self.q2s(3)**2\
                         * (3 + 2*np.log(self.ml(3)**2/self.Mh3**2))\
                      - 1/3 * self.rhols(i,1) * self.rhol(j,1) * self.absq2(3)**2\
                      - 1/3 * self.rhols(i,2) * self.rhol(j,2) * self.absq2(3)**2\
                      - 1/3 * self.rhols(i,3) * self.rhol(j,3) * self.absq2(3)**2\
                      + self.ml(i)/self.vev * self.rhol(j,i) * self.q1(3) * self.q2s(3)\
                         * (8/3 + 2*np.log(self.ml(i)**2/self.Mh3**2))))\
                + self.vev**2/12/self.MHp**2\
                  * (   self.rhol(j,1) * self.rhols(i,1)\
                      + self.rhol(j,2) * self.rhols(i,2)\
                      + self.rhol(j,3) * self.rhols(i,3))


        # Neutral Higgs and top
        cL_llpg_th = 3*self.alphaQED*self.Qu/(4*np.pi) * self.mt/self.ml(i) * self.vev**2\
            * (   1/self.Mh1**2\
                  * (   (   self.Qu * (f2(self.xth1)+f1(self.xth1))\
                          + self.vZu*self.vZe/4 * (f4(self.xth1, self.xtz)+f3(self.xth1, self.xtz)))\
                        * self.rhol(j,i)*self.rhous(3,3)*self.absq2(1)**2\
                      + (   self.Qu * (f2(self.xth1)-f1(self.xth1))\
                          + self.vZu*self.vZe/4 * (f4(self.xth1, self.xtz)-f3(self.xth1, self.xtz)))\
                        * self.rhol(j,i)*self.rhou(3,3)*self.q2s(1)**2\
                      + 2*(   self.Qu * f2(self.xth1)\
                            + self.vZu*self.vZe/4 * f4(self.xth1, self.xtz))\
                        * self.mt/self.vev * self.rhol(j,i) * self.q1(1) * self.q2s(1))\
                + 1/self.Mh2**2\
                  * (   (   self.Qu * (f2(self.xth2)+f1(self.xth2))\
                          + self.vZu*self.vZe/4 * (f4(self.xth2, self.xtz)+f3(self.xth2, self.xtz)))\
                        * self.rhol(j,i)*self.rhous(3,3)*self.absq2(2)**2\
                      + (   self.Qu * (f2(self.xth2)-f1(self.xth2))\
                          + self.vZu*self.vZe/4 * (f4(self.xth2, self.xtz)-f3(self.xth2, self.xtz)))\
                        * self.rhol(j,i)*self.rhou(3,3)*self.q2s(2)**2\
                      + 2*(   self.Qu * f2(self.xth2)\
                            + self.vZu*self.vZe/4 * f4(self.xth2, self.xtz))\
                        * self.mt/self.vev * self.rhol(j,i) * self.q1(2) * self.q2s(2))\
                + 1/self.Mh3**2\
                  * (   (   self.Qu * (f2(self.xth3)+f1(self.xth3))\
                          + self.vZu*self.vZe/4 * (f4(self.xth3, self.xtz)+f3(self.xth3, self.xtz)))\
                        * self.rhol(j,i)*self.rhous(3,3)*self.absq2(3)**2\
                      + (   self.Qu * (f2(self.xth3)-f1(self.xth3))\
                          + self.vZu*self.vZe/4 * (f4(self.xth3, self.xtz)-f3(self.xth3, self.xtz)))\
                        * self.rhol(j,i)*self.rhou(3,3)*self.q2s(3)**2\
                      + 2*(   self.Qu * f2(self.xth3)\
                            + self.vZu*self.vZe/4 * f4(self.xth3, self.xtz))\
                        * self.mt/self.vev * self.rhol(j,i) * self.q1(3) * self.q2s(3)))

        # Neutral Higgs and charm
        cL_llpg_ch = 3*self.alphaQED*self.Qu/(4*np.pi) * self.mc/self.ml(i) * self.vev**2\
            * (   1/self.Mh1**2\
                  * (   (   self.Qu * (f2(self.xch1)+f1(self.xch1))\
                          + self.vZu*self.vZe/4 * (f4(self.xch1, self.xcz)+f3(self.xch1, self.xcz)))\
                        * self.rhol(j,i)*self.rhous(2,2)*self.absq2(1)**2\
                      + (   self.Qu * (f2(self.xch1)-f1(self.xch1))\
                          + self.vZu*self.vZe/4 * (f4(self.xch1, self.xcz)-f3(self.xch1, self.xcz)))\
                        * self.rhol(j,i)*self.rhou(2,2)*self.q2s(1)**2\
                      + 2*(   self.Qu * f2(self.xch1)\
                            + self.vZu*self.vZe/4 * f4(self.xch1, self.xcz))\
                        * self.mc/self.vev * self.rhol(j,i) * self.q1(1) * self.q2s(1))\
                + 1/self.Mh2**2\
                  * (   (   self.Qu * (f2(self.xch2)+f1(self.xch2))\
                          + self.vZu*self.vZe/4 * (f4(self.xch2, self.xcz)+f3(self.xch2, self.xcz)))\
                        * self.rhol(j,i)*self.rhous(2,2)*self.absq2(2)**2\
                      + (   self.Qu * (f2(self.xch2)-f1(self.xch2))\
                          + self.vZu*self.vZe/4 * (f4(self.xch2, self.xcz)-f3(self.xch2, self.xcz)))\
                        * self.rhol(j,i)*self.rhou(2,2)*self.q2s(2)**2\
                      + 2*(   self.Qu * f2(self.xch2)\
                            + self.vZu*self.vZe/4 * f4(self.xch2, self.xcz))\
                        * self.mc/self.vev * self.rhol(j,i) * self.q1(2) * self.q2s(2))\
                + 1/self.Mh3**2\
                  * (   (   self.Qu * (f2(self.xch3)+f1(self.xch3))\
                          + self.vZu*self.vZe/4 * (f4(self.xch3, self.xcz)+f3(self.xch3, self.xcz)))\
                        * self.rhol(j,i)*self.rhous(2,2)*self.absq2(3)**2\
                      + (   self.Qu * (f2(self.xch3)-f1(self.xch3))\
                          + self.vZu*self.vZe/4 * (f4(self.xch3, self.xcz)-f3(self.xch3, self.xcz)))\
                        * self.rhol(j,i)*self.rhou(2,2)*self.q2s(3)**2\
                      + 2*(   self.Qu * f2(self.xch3)\
                            + self.vZu*self.vZe/4 * f4(self.xch3, self.xcz))\
                        * self.mc/self.vev * self.rhol(j,i) * self.q1(3) * self.q2s(3)))

        # Neutral Higgs and bottom
        cL_llpg_bh = 3*self.alphaQED*self.Qd/(4*np.pi) * self.mb/self.ml(i) * self.vev**2\
            * (   1/self.Mh1**2\
                  * (   (   self.Qd * (f2(self.xbh1)+f1(self.xbh1))\
                          + self.vZd*self.vZe/4 * (f4(self.xbh1, self.xbz)+f3(self.xbh1, self.xbz)))\
                        * self.rhol(j,i)*self.rhod(3,3)*self.q2s(1)**2\
                      + (   self.Qd * (f2(self.xbh1)-f1(self.xbh1))\
                          + self.vZd*self.vZe/4 * (f4(self.xbh1, self.xbz)-f3(self.xbh1, self.xbz)))\
                        * self.rhol(j,i)*self.rhods(3,3)*self.absq2(1)**2\
                      + 2*(   self.Qd * f2(self.xbh1)\
                            + self.vZd*self.vZe/4 * f4(self.xbh1, self.xbz))\
                        * self.mb/self.vev * self.rhol(j,i) * self.q1(1) * self.q2s(1))\
                + 1/self.Mh2**2\
                  * (   (   self.Qd * (f2(self.xbh2)+f1(self.xbh2))\
                          + self.vZd*self.vZe/4 * (f4(self.xbh2, self.xbz)+f3(self.xbh2, self.xbz)))\
                        * self.rhol(j,i)*self.rhod(3,3)*self.q2s(2)**2\
                      + (   self.Qd * (f2(self.xbh2)-f1(self.xbh2))\
                          + self.vZd*self.vZe/4 * (f4(self.xbh2, self.xbz)-f3(self.xbh2, self.xbz)))\
                        * self.rhol(j,i)*self.rhods(3,3)*self.absq2(2)**2\
                      + 2*(   self.Qd * f2(self.xbh2)\
                            + self.vZd*self.vZe/4 * f4(self.xbh2, self.xbz))\
                        * self.mb/self.vev * self.rhol(j,i) * self.q1(2) * self.q2s(2))\
                + 1/self.Mh3**2\
                  * (   (   self.Qd * (f2(self.xbh3)+f1(self.xbh3))\
                          + self.vZd*self.vZe/4 * (f4(self.xbh3, self.xbz)+f3(self.xbh3, self.xbz)))\
                        * self.rhol(j,i)*self.rhod(3,3)*self.q2s(3)**2\
                      + (   self.Qd * (f2(self.xbh3)-f1(self.xbh3))\
                          + self.vZd*self.vZe/4 * (f4(self.xbh3, self.xbz)-f3(self.xbh3, self.xbz)))\
                        * self.rhol(j,i)*self.rhods(3,3)*self.absq2(3)**2\
                      + 2*(   self.Qd * f2(self.xbh3)\
                            + self.vZd*self.vZe/4 * f4(self.xbh3, self.xbz))\
                        * self.mb/self.vev * self.rhol(j,i) * self.q1(3) * self.q2s(3)))

        # Neutral Higgs and tau
        cL_llpg_tauh = self.alphaQED*self.Qe/(4*np.pi) * self.mtau/self.ml(i) * self.vev**2\
            * (   1/self.Mh1**2\
                  * (   (   self.Qe * (f2(self.xtauh1)+f1(self.xtauh1))\
                          + self.vZe*self.vZe/4 * (f4(self.xtauh1, self.xtauz)+f3(self.xtauh1, self.xtauz)))\
                        * self.rhol(j,i)*self.rhol(3,3)*self.q2s(1)**2\
                      + (   self.Qe * (f2(self.xtauh1)-f1(self.xtauh1))\
                          + self.vZe*self.vZe/4 * (f4(self.xtauh1, self.xtauz)-f3(self.xtauh1, self.xtauz)))\
                        * self.rhol(j,i)*self.rhols(3,3)*self.absq2(1)**2\
                      + 2*(   self.Qe * f2(self.xtauh1)\
                            + self.vZe*self.vZe/4 * f4(self.xtauh1, self.xtauz))\
                        * self.mtau/self.vev * self.rhol(j,i) * self.q1(1) * self.q2s(1))\
                + 1/self.Mh2**2\
                  * (   (   self.Qe * (f2(self.xtauh2)+f1(self.xtauh2))\
                          + self.vZe*self.vZe/4 * (f4(self.xtauh2, self.xtauz)+f3(self.xtauh2, self.xtauz)))\
                        * self.rhol(j,i)*self.rhol(3,3)*self.q2s(2)**2\
                      + (   self.Qe * (f2(self.xtauh2)-f1(self.xtauh2))\
                          + self.vZe*self.vZe/4 * (f4(self.xtauh2, self.xtauz)-f3(self.xtauh2, self.xtauz)))\
                        * self.rhol(j,i)*self.rhols(3,3)*self.absq2(2)**2\
                      + 2*(   self.Qe * f2(self.xtauh2)\
                            + self.vZe*self.vZe/4 * f4(self.xtauh2, self.xtauz))\
                        * self.mtau/self.vev * self.rhol(j,i) * self.q1(2) * self.q2s(2))\
                + 1/self.Mh3**2\
                  * (   (   self.Qe * (f2(self.xtauh3)+f1(self.xtauh3))\
                          + self.vZe*self.vZe/4 * (f4(self.xtauh3, self.xtauz)+f3(self.xtauh3, self.xtauz)))\
                        * self.rhol(j,i)*self.rhol(3,3)*self.q2s(3)**2\
                      + (   self.Qe * (f2(self.xtauh3)-f1(self.xtauh3))\
                          + self.vZe*self.vZe/4 * (f4(self.xtauh3, self.xtauz)-f3(self.xtauh3, self.xtauz)))\
                        * self.rhol(j,i)*self.rhols(3,3)*self.absq2(3)**2\
                      + 2*(   self.Qe * f2(self.xtauh3)\
                            + self.vZe*self.vZe/4 * f4(self.xtauh3, self.xtauz))\
                        * self.mtau/self.vev * self.rhol(j,i) * self.q1(3) * self.q2s(3)))


        # Charged Higgs and top quark contribution
        cL_llpg_tHp = self.alphaQED/8/np.pi/self.sw**2 * 1/self.ml(i) * self.vev**2/self.MHp**2\
                      * (   self.mt * self.rhous(3,3)*self.rhol(j,i) * f5(self.xtH, self.xtw)\
                          + self.mb * self.rhods(3,3)*self.rhol(j,i) * f6(self.xtH, self.xtw))

        # Charged Higgs and charm quark contribution
        cL_llpg_cHp = self.alphaQED/16/np.pi/self.sw**2 * self.mc/self.ml(i) * self.vev**2/self.MHp**2\
                      * self.rhous(2,2)*self.rhol(j,i)\
                      * ( 13 + 4*np.log(self.xcH) + 4*np.log(self.xcw))\
                      * np.log(self.xwH)/(1-self.xwH)

        # Charged Higgs and tau contribution
        cL_llpg_tauHp = self.alphaQED/16/np.pi/self.sw**2 * self.mtau/self.ml(i) * self.vev**2/self.MHp**2\
                        * self.rhols(3,3)*self.rhol(j,i)\
                        * np.log(self.xwH)/(1-self.xwH)


        #-----------------------------#
        # Higgs kinetic contributions #
        #-----------------------------#

        # neutral Higgs and Z, non-Barr-Zee
        cL_llpg_hZ = - self.el*self.alphaQED*self.vZe**2/48/np.pi/self.sw/self.cw\
                       * self.vev**2/self.ml(i)/self.MZ\
                       * (   self.q1(2) * self.q2s(2) * self.rhol(j,i) * (f7p(self.xzh2) - f7p(self.xzh1))\
                           + self.q1(3) * self.q2s(3) * self.rhol(j,i) * (f7p(self.xzh3) - f7p(self.xzh1)))\
                      - self.el*self.alphaQED*self.aZe**2/48/np.pi/self.sw/self.cw\
                       * self.vev**2/self.ml(i)/self.MZ\
                       * (   self.q1(2) * self.q2s(2) * self.rhol(j,i) * (f7m(self.xzh2) - f7m(self.xzh1))\
                           + self.q1(3) * self.q2s(3) * self.rhol(j,i) * (f7m(self.xzh3) - f7m(self.xzh1)))

        # remaining contributions
        cL_llpg_kin =   self.el*self.alphaQED*self.vZe/32/np.pi*self.vev**2/self.ml(i)/self.MZ\
                       * (   self.q1(2) * self.q2s(2) * self.rhol(j,i)\
                             * (f8a(self.xzh2,self.cw**2) - f8a(self.xzh1,self.cw**2))\
                           + self.q1(3) * self.q2s(3) * self.rhol(j,i)\
                             * (f8a(self.xzh3,self.cw**2) - f8a(self.xzh1,self.cw**2)))\
                       + self.el*self.alphaQED*self.vZe/32/np.pi/self.sw**2\
                         * self.vev**2/self.ml(i)/self.MZ\
                       * (   self.q1(2) * self.q2s(2) * self.rhol(j,i)\
                             * (f8b(self.xzh2,self.cw**2) - f8b(self.xzh1,self.cw**2))\
                           + self.q1(3) * self.q2s(3) * self.rhol(j,i)\
                             * (f8b(self.xzh3,self.cw**2) - f8b(self.xzh1,self.cw**2)))\
                       + self.el*self.alphaQED/16/np.pi/self.sw\
                         * self.vev**2/self.ml(i)/self.MW\
                       * (   self.q1(2) * self.q2s(2) * self.rhol(j,i) * (f8c(self.xwh2) - f8c(self.xwh1))\
                           + self.q1(3) * self.q2s(3) * self.rhol(j,i) * (f8c(self.xwh3) - f8c(self.xwh1)))\
                       + self.el*self.alphaQED/32/np.pi/self.sw**3\
                         * self.vev**2/self.ml(i)/self.MW\
                       * (   self.q1(2) * self.q2s(2) * self.rhol(j,i) * (f8d(self.xwh2) - f8d(self.xwh1))\
                           + self.q1(3) * self.q2s(3) * self.rhol(j,i) * (f8d(self.xwh3) - f8d(self.xwh1)))\
                       + self.el*self.alphaQED/32/np.pi/self.sw**3\
                         * self.vev**2/self.ml(i)/self.MW\
                       * (   self.q1(2) * self.q2s(2) * self.rhol(j,i)\
                             * (f8e(self.xwh2,self.xwH) - f8e(self.xwh1,self.xwH))\
                           + self.q1(3) * self.q2s(3) * self.rhol(j,i)\
                             * (f8e(self.xwh3,self.xwH) - f8e(self.xwh1,self.xwH)))


        #-------------------------------#
        # Higgs potential contributions #
        #-------------------------------#

        # charged Higgs and photon
        cL_llpg_HA = self.alphaQED/4/np.pi*self.vev**3/self.ml(i)\
                      * (   self.q2s(1) * self.rhol(j,i) * (self.q1(1) * self.Z3 + self.ReZ7q2(1))\
                            * f9(self.xHh1) / self.Mh1**2\
                          + self.q2s(2) * self.rhol(j,i) * (self.q1(2) * self.Z3 + self.ReZ7q2(2))\
                            * f9(self.xHh2) / self.Mh2**2\
                          + self.q2s(3) * self.rhol(j,i) * (self.q1(3) * self.Z3 + self.ReZ7q2(3))\
                            * f9(self.xHh3) / self.Mh3**2)

        # charged Higgs and Z boson
        cL_llpg_HZ = self.alphaQED*self.vZe/16/np.pi*self.vev**3/self.ml(i)\
                      * (self.cw**2 - self.sw**2)/self.sw/self.cw\
                      * (   self.q2s(1) * self.rhol(j,i) * (self.q1(1) * self.Z3 + self.ReZ7q2(1))\
                            * f10(self.xHh1,self.xzh1) / self.Mh1**2\
                          + self.q2s(2) * self.rhol(j,i) * (self.q1(2) * self.Z3 + self.ReZ7q2(2))\
                            * f10(self.xHh2,self.xzh2) / self.Mh2**2\
                          + self.q2s(3) * self.rhol(j,i) * (self.q1(3) * self.Z3 + self.ReZ7q2(3))\
                            * f10(self.xHh3,self.xzh3) / self.Mh3**2)

        # charged Higgs and W boson
        cL_llpg_HW = self.alphaQED/32/np.pi*self.vev**3/self.MW**2/self.sw**2/self.ml(i)\
                      * (   self.q2s(1) * self.rhol(j,i) * (self.q1(1) * self.Z3 + self.ReZ7q2(1))\
                            * f11(self.xHh1,self.xwh1) / self.Mh1**2\
                          + self.q2s(2) * self.rhol(j,i) * (self.q1(2) * self.Z3 + self.ReZ7q2(2))\
                            * f11(self.xHh2,self.xwh2) / self.Mh2**2\
                          + self.q2s(3) * self.rhol(j,i) * (self.q1(3) * self.Z3 + self.ReZ7q2(3))\
                            * f11(self.xHh3,self.xwh3) / self.Mh3**2)



        cL = cL_llpg_1loop + cL_llpg_th + cL_llpg_ch + cL_llpg_bh + cL_llpg_tauh\
             + cL_llpg_tHp + cL_llpg_cHp + cL_llpg_tauHp\
             + cL_llpg_hZ + cL_llpg_kin\
             + cL_llpg_HA + cL_llpg_HZ + cL_llpg_HW

        return cL


    def Gamma_l_to_lp_gamma(self,i,j):

        if i == 1:
             exit("(i,j) can only be (2,1), (3,1), (3,2)")
        if i == 2 and j == 2:
             exit("(i,j) can only be (2,1), (3,1), (3,2)")
        if i == 2 and j == 3:
             exit("(i,j) can only be (2,1), (3,1), (3,2)")
        if i == 3 and j == 3:
             exit("(i,j) can only be (2,1), (3,1), (3,2)")

        return self.ml(i)**5 * self.alphaQED\
               /(256*np.pi**4*self.vev**4)\
               * (abs(self.cR_llpg(i,j))**2 + abs(self.cL_llpg(i,j))**2)




    #----------------------------------------------------#
    # The hadronic and semi-leptonic Wilson coefficients #
    #----------------------------------------------------#

    # We first define the initial conditions of the coefficients at mu = mt,
    # and then use the WC class to run them down to 2 GeV.

    def wc_2GeV(self):

        # As a preliminary step, we define the two-loop contributions.

        # Top-quark contribution to quark EDMs
        C3u_2loop_th = 3*self.Qu*self.alphaQED*self.alphas_at_mt/4/np.pi**2\
                       * self.mt/self.mumt * self.vev**2\
                       * (   1/self.Mh1**2\
                           * (  (   self.Qu * f1(self.xth1)\
                                  - self.vZu*self.vZu/4/self.Qu * f3(self.xth1, self.xtz))\
                                    * self.Imrhousq2(3,3,1)\
                                    * (self.mumt/self.vev * self.q1(1) + self.Rerhousq2(1,1,1))
                              + (   self.Qu * f2(self.xth1)\
                                  - self.vZu*self.vZu/4/self.Qu * f4(self.xth1, self.xtz))\
                                    * self.Imrhousq2(1,1,1)\
                                    * (self.mt/self.vev * self.q1(1) + self.Rerhouq2s(3,3,1)))
                           + 1/self.Mh2**2\
                           * (  (   self.Qu * f1(self.xth2)\
                                  - self.vZu*self.vZu/4/self.Qu * f3(self.xth2, self.xtz))\
                                   * self.Imrhousq2(3,3,2)\
                                   * (self.mumt/self.vev * self.q1(2) + self.Rerhousq2(1,1,2))
                              + (   self.Qu * f2(self.xth2)\
                                  - self.vZu*self.vZu/4/self.Qu * f4(self.xth2, self.xtz))\
                                    * self.Imrhousq2(1,1,2)\
                                    * (self.mt/self.vev * self.q1(2) + self.Rerhouq2s(3,3,2)))
                           + 1/self.Mh3**2\
                           * (  (   self.Qu * f1(self.xth3)\
                                  - self.vZu*self.vZu/4/self.Qu * f3(self.xth3, self.xtz))\
                                    * self.Imrhousq2(3,3,3)\
                                    * (self.mumt/self.vev * self.q1(3) + self.Rerhousq2(1,1,3))
                              + (   self.Qu * f2(self.xth3)\
                                  - self.vZu*self.vZu/4/self.Qu * f4(self.xth3, self.xtz))\
                                    * self.Imrhousq2(1,1,3)\
                                    * (self.mt/self.vev * self.q1(3) + self.Rerhouq2s(3,3,3)))
                        )

        C3u_tH = - self.alphaQED*self.alphas_at_mt/16/np.pi**2/self.sw**2/self.Qu\
                   * self.mt*self.vev**2 / self.mumt/self.MHp**2\
                   * self.Imrhourhous(3,3,1,1) * f6(self.xtH, self.xtw)

        C3u_cH = - self.alphaQED*self.alphas_at_mt/32/np.pi**2/self.sw**2/self.Qu\
                   * self.mc*self.vev**2 / self.mumt/self.MHp**2\
                   * self.Imrhourhous(2,2,1,1) * np.log(self.xwH)/(self.xwH-1)

        C3d_2loop_th = 3*self.Qu*self.alphaQED*self.alphas_at_mt/4/np.pi**2\
                       * self.mt/self.mdmt * self.vev**2\
                       * (   1/self.Mh1**2\
                           * (  (   self.Qu * f1(self.xth1)\
                                  - self.vZu*self.vZd/4/self.Qd * f3(self.xth1, self.xtz))\
                                    * self.Imrhousq2(3,3,1)\
                                    * (self.mdmt/self.vev * self.q1(1) + self.Rerhodsq2(1,1,1))
                              - (   self.Qu * f2(self.xth1)\
                                  - self.vZu*self.vZd/4/self.Qd * f4(self.xth1, self.xtz))\
                                    * self.Imrhodsq2(1,1,1)\
                                    * (self.mt/self.vev * self.q1(1) + self.Rerhouq2s(3,3,1)))
                           + 1/self.Mh2**2\
                           * (  (   self.Qu * f1(self.xth2)\
                                  - self.vZu*self.vZd/4/self.Qd * f3(self.xth2, self.xtz))\
                                   * self.Imrhousq2(3,3,2)\
                                   * (self.mdmt/self.vev * self.q1(2) + self.Rerhodsq2(1,1,2))
                              - (   self.Qu * f2(self.xth2)\
                                  - self.vZu*self.vZd/4/self.Qd * f4(self.xth2, self.xtz))\
                                    * self.Imrhodsq2(1,1,2)\
                                    * (self.mt/self.vev * self.q1(2) + self.Rerhouq2s(3,3,2)))
                           + 1/self.Mh3**2\
                           * (  (   self.Qu * f1(self.xth3)\
                                  - self.vZu*self.vZd/4/self.Qd * f3(self.xth3, self.xtz))\
                                    * self.Imrhousq2(3,3,3)\
                                    * (self.mdmt/self.vev * self.q1(3) + self.Rerhodsq2(1,1,3))
                              - (   self.Qu * f2(self.xth3)\
                                  - self.vZu*self.vZd/4/self.Qd * f4(self.xth3, self.xtz))\
                                    * self.Imrhodsq2(1,1,3)\
                                    * (self.mt/self.vev * self.q1(3) + self.Rerhouq2s(3,3,3)))
                        )

        C3s_2loop_th = 3*self.Qu*self.alphaQED*self.alphas_at_mt/4/np.pi**2\
                       * self.mt/self.msmt * self.vev**2\
                       * (   1/self.Mh1**2\
                           * (  (   self.Qu * f1(self.xth1)\
                                  - self.vZu*self.vZd/4/self.Qd * f3(self.xth1, self.xtz))\
                                    * self.Imrhousq2(3,3,1)\
                                    * (self.msmt/self.vev * self.q1(1) + self.Rerhodsq2(2,2,1))
                              - (   self.Qu * f2(self.xth1)\
                                  - self.vZu*self.vZd/4/self.Qd * f4(self.xth1, self.xtz))\
                                    * self.Imrhodsq2(2,2,1)\
                                    * (self.mt/self.vev * self.q1(1) + self.Rerhouq2s(3,3,1)))
                           + 1/self.Mh2**2\
                           * (  (   self.Qu * f1(self.xth2)\
                                  - self.vZu*self.vZd/4/self.Qd * f3(self.xth2, self.xtz))\
                                   * self.Imrhousq2(3,3,2)\
                                   * (self.msmt/self.vev * self.q1(2) + self.Rerhodsq2(2,2,2))
                              - (   self.Qu * f2(self.xth2)\
                                  - self.vZu*self.vZd/4/self.Qd * f4(self.xth2, self.xtz))\
                                    * self.Imrhodsq2(2,2,2)\
                                    * (self.mt/self.vev * self.q1(2) + self.Rerhouq2s(3,3,2)))
                           + 1/self.Mh3**2\
                           * (  (   self.Qu * f1(self.xth3)\
                                  - self.vZu*self.vZd/4/self.Qd * f3(self.xth3, self.xtz))\
                                    * self.Imrhousq2(3,3,3)\
                                    * (self.msmt/self.vev * self.q1(3) + self.Rerhodsq2(2,2,3))
                              - (   self.Qu * f2(self.xth3)\
                                  - self.vZu*self.vZd/4/self.Qd * f4(self.xth3, self.xtz))\
                                    * self.Imrhodsq2(2,2,3)\
                                    * (self.mt/self.vev * self.q1(3) + self.Rerhouq2s(3,3,3)))
                        )

        C3c_2loop_th = 3*self.Qu*self.alphaQED*self.alphas_at_mt/4/np.pi**2\
                       * self.mt/self.mc * self.vev**2\
                       * (   1/self.Mh1**2\
                           * (  (   self.Qu * f1(self.xth1)\
                                  - self.vZu*self.vZu/4/self.Qu * f3(self.xth1, self.xtz))\
                                    * self.Imrhousq2(3,3,1)\
                                    * (self.mc/self.vev * self.q1(1) + self.Rerhousq2(2,2,1))
                              + (   self.Qu * f2(self.xth1)\
                                  - self.vZu*self.vZu/4/self.Qu * f4(self.xth1, self.xtz))\
                                    * self.Imrhousq2(2,2,1)\
                                    * (self.mt/self.vev * self.q1(1) + self.Rerhouq2s(3,3,1)))
                           + 1/self.Mh2**2\
                           * (  (   self.Qu * f1(self.xth2)\
                                  - self.vZu*self.vZu/4/self.Qu * f3(self.xth2, self.xtz))\
                                   * self.Imrhousq2(3,3,2)\
                                   * (self.mc/self.vev * self.q1(2) + self.Rerhousq2(2,2,2))
                              + (   self.Qu * f2(self.xth2)\
                                  - self.vZu*self.vZu/4/self.Qu * f4(self.xth2, self.xtz))\
                                    * self.Imrhousq2(2,2,2)\
                                    * (self.mt/self.vev * self.q1(2) + self.Rerhouq2s(3,3,2)))
                           + 1/self.Mh3**2\
                           * (  (   self.Qu * f1(self.xth3)\
                                  - self.vZu*self.vZu/4/self.Qu * f3(self.xth3, self.xtz))\
                                    * self.Imrhousq2(3,3,3)\
                                    * (self.mc/self.vev * self.q1(3) + self.Rerhousq2(2,2,3))
                              + (   self.Qu * f2(self.xth3)\
                                  - self.vZu*self.vZu/4/self.Qu * f4(self.xth3, self.xtz))\
                                    * self.Imrhousq2(2,2,3)\
                                    * (self.mt/self.vev * self.q1(3) + self.Rerhouq2s(3,3,3)))
                        )

        C3b_2loop_th = 3*self.Qu*self.alphaQED*self.alphas_at_mt/4/np.pi**2\
                       * self.mt/self.mb * self.vev**2\
                       * (   1/self.Mh1**2\
                           * (  (   self.Qu * f1(self.xth1)\
                                  - self.vZu*self.vZd/4/self.Qd * f3(self.xth1, self.xtz))\
                                    * self.Imrhousq2(3,3,1)\
                                    * (self.mb/self.vev * self.q1(1) + self.Rerhodsq2(3,3,1))
                              - (   self.Qu * f2(self.xth1)\
                                  - self.vZu*self.vZd/4/self.Qd * f4(self.xth1, self.xtz))\
                                    * self.Imrhodsq2(3,3,1)\
                                    * (self.mt/self.vev * self.q1(1) + self.Rerhouq2s(3,3,1)))
                           + 1/self.Mh2**2\
                           * (  (   self.Qu * f1(self.xth2)\
                                  - self.vZu*self.vZd/4/self.Qd * f3(self.xth2, self.xtz))\
                                   * self.Imrhousq2(3,3,2)\
                                   * (self.mb/self.vev * self.q1(2) + self.Rerhodsq2(3,3,2))
                              - (   self.Qu * f2(self.xth2)\
                                  - self.vZu*self.vZd/4/self.Qd * f4(self.xth2, self.xtz))\
                                    * self.Imrhodsq2(3,3,2)\
                                    * (self.mt/self.vev * self.q1(2) + self.Rerhouq2s(3,3,2)))
                           + 1/self.Mh3**2\
                           * (  (   self.Qu * f1(self.xth3)\
                                  - self.vZu*self.vZd/4/self.Qd * f3(self.xth3, self.xtz))\
                                    * self.Imrhousq2(3,3,3)\
                                    * (self.mb/self.vev * self.q1(3) + self.Rerhodsq2(3,3,3))
                              - (   self.Qu * f2(self.xth3)\
                                  - self.vZu*self.vZd/4/self.Qd * f4(self.xth3, self.xtz))\
                                    * self.Imrhodsq2(3,3,3)\
                                    * (self.mt/self.vev * self.q1(3) + self.Rerhouq2s(3,3,3)))
                        )


        # Charged Higgs and top quark contribution
        C3d_2loop_tHp = self.alphaQED*self.alphas_at_mt/16/np.pi**2/self.sw**2/self.Qd\
                        * 1/self.mdmt * self.vev**2/self.MHp**2\
                          * (   self.mt * self.Imrhourhods(3,3,1,1) * f5(self.xtH, self.xtw)\
                              + self.mb * self.Imrhodrhods(3,3,1,1) * f6(self.xtH, self.xtw))

        C3s_2loop_tHp = self.alphaQED*self.alphas_at_mt/16/np.pi**2/self.sw**2/self.Qd\
                        * 1/self.msmt * self.vev**2/self.MHp**2\
                          * (   self.mt * self.Imrhourhods(3,3,2,2) * f5(self.xtH, self.xtw)\
                              + self.mb * self.Imrhodrhods(3,3,2,2) * f6(self.xtH, self.xtw))

        C3b_2loop_tHp = self.alphaQED*self.alphas_at_mt/16/np.pi**2/self.sw**2/self.Qd\
                        * 1/self.mb * self.vev**2/self.MHp**2\
                          * (   self.mt * self.Imrhourhods(3,3,3,3) * f5(self.xtH, self.xtw)\
                              + self.mb * self.Imrhodrhods(3,3,3,3) * f6(self.xtH, self.xtw))

        # Charged Higgs and lepton contribution
        C3d_2loop_lHp =   self.alphaQED*self.alphas_at_mt/32/np.pi**2/self.sw**2/self.Qd\
                          * self.ml(1)/self.mdmt * self.vev**2/self.MHp**2\
                            * self.Imrholrhods(1,1,1,1)\
                            * np.log(self.xwH)/(1-self.xwH)\
                        + self.alphaQED*self.alphas_at_mt/32/np.pi**2/self.sw**2/self.Qd\
                          * self.ml(2)/self.mdmt * self.vev**2/self.MHp**2\
                            * self.Imrholrhods(2,2,1,1)\
                            * np.log(self.xwH)/(1-self.xwH)\
                        + self.alphaQED*self.alphas_at_mt/32/np.pi**2/self.sw**2/self.Qd\
                          * self.ml(3)/self.mdmt * self.vev**2/self.MHp**2\
                            * self.Imrholrhods(3,3,1,1)\
                            * np.log(self.xwH)/(1-self.xwH)

        C3s_2loop_lHp =   self.alphaQED*self.alphas_at_mt/32/np.pi**2/self.sw**2/self.Qd\
                          * self.ml(1)/self.msmt * self.vev**2/self.MHp**2\
                            * self.Imrholrhods(1,1,2,2)\
                            * np.log(self.xwH)/(1-self.xwH)\
                        + self.alphaQED*self.alphas_at_mt/32/np.pi**2/self.sw**2/self.Qd\
                          * self.ml(2)/self.msmt * self.vev**2/self.MHp**2\
                            * self.Imrholrhods(2,2,2,2)\
                            * np.log(self.xwH)/(1-self.xwH)\
                        + self.alphaQED*self.alphas_at_mt/32/np.pi**2/self.sw**2/self.Qd\
                          * self.ml(3)/self.msmt * self.vev**2/self.MHp**2\
                            * self.Imrholrhods(3,3,2,2)\
                            * np.log(self.xwH)/(1-self.xwH)

        C3b_2loop_lHp =   self.alphaQED*self.alphas_at_mt/32/np.pi**2/self.sw**2/self.Qd\
                          * self.ml(1)/self.mb * self.vev**2/self.MHp**2\
                            * self.Imrholrhods(1,1,3,3)\
                            * np.log(self.xwH)/(1-self.xwH)\
                        + self.alphaQED*self.alphas_at_mt/32/np.pi**2/self.sw**2/self.Qd\
                          * self.ml(2)/self.mb * self.vev**2/self.MHp**2\
                            * self.Imrholrhods(2,2,3,3)\
                            * np.log(self.xwH)/(1-self.xwH)\
                        + self.alphaQED*self.alphas_at_mt/32/np.pi**2/self.sw**2/self.Qd\
                          * self.ml(3)/self.mb * self.vev**2/self.MHp**2\
                            * self.Imrholrhods(3,3,3,3)\
                            * np.log(self.xwH)/(1-self.xwH)


        # Higgs kinetic contributions:

        # neutral Higgs and Z, non-Barr-Zee
        C3u_2loop_hZ = - self.el*self.alphaQED*self.alphas_at_mt * self.vev**2/self.mumt\
                         * self.vZu**2/96/np.pi**2/self.sw/self.cw/self.MZ\
                         * (   self.q1(2) * self.Imrhousq2(1,1,2)\
                               * (f7p(self.xzh2) - f7p(self.xzh1))\
                             + self.q1(3) * self.Imrhousq2(1,1,3)\
                               * (f7p(self.xzh3) - f7p(self.xzh1)))\
                       - self.el*self.alphaQED*self.alphas_at_mt * self.vev**2/self.mumt\
                         * self.aZu**2/96/np.pi**2/self.sw/self.cw/self.MZ\
                         * (   self.q1(2) * self.Imrhousq2(1,1,2)\
                               * (f7m(self.xzh2) - f7m(self.xzh1))\
                             + self.q1(3) * self.Imrhousq2(1,1,3)\
                               * (f7m(self.xzh3) - f7m(self.xzh1)))

        C3d_2loop_hZ =   self.el*self.alphaQED*self.alphas_at_mt * self.vev**2/self.mdmt\
                         * self.vZd**2/96/np.pi**2/self.sw/self.cw/self.MZ\
                         * (   self.q1(2) * self.Imrhodsq2(1,1,2)\
                               * (f7p(self.xzh2) - f7p(self.xzh1))\
                             + self.q1(3) * self.Imrhodsq2(1,1,3)\
                               * (f7p(self.xzh3) - f7p(self.xzh1)))\
                       + self.el*self.alphaQED*self.alphas_at_mt * self.vev**2/self.mdmt\
                         * self.aZd**2/96/np.pi**2/self.sw/self.cw/self.MZ\
                         * (   self.q1(2) * self.Imrhodsq2(1,1,2)\
                               * (f7m(self.xzh2) - f7m(self.xzh1))\
                             + self.q1(3) * self.Imrhodsq2(1,1,3)\
                               * (f7m(self.xzh3) - f7m(self.xzh1)))

        C3s_2loop_hZ =   self.el*self.alphaQED*self.alphas_at_mt * self.vev**2/self.msmt\
                         * self.vZd**2/96/np.pi**2/self.sw/self.cw/self.MZ\
                         * (   self.q1(2) * self.Imrhodsq2(2,2,2)\
                               * (f7p(self.xzh2) - f7p(self.xzh1))\
                             + self.q1(3) * self.Imrhodsq2(2,2,3)\
                               * (f7p(self.xzh3) - f7p(self.xzh1)))\
                       + self.el*self.alphaQED*self.alphas_at_mt * self.vev**2/self.msmt\
                         * self.aZd**2/96/np.pi**2/self.sw/self.cw/self.MZ\
                         * (   self.q1(2) * self.Imrhodsq2(2,2,2)\
                               * (f7m(self.xzh2) - f7m(self.xzh1))\
                             + self.q1(3) * self.Imrhodsq2(2,2,3)\
                               * (f7m(self.xzh3) - f7m(self.xzh1)))

        # Needed for chromo-EDM
        C3c_2loop_hZ = - self.el*self.alphaQED*self.alphas_at_mt * self.vev**2/self.mc\
                         * self.vZu**2/96/np.pi**2/self.sw/self.cw/self.MZ\
                         * (   self.q1(2) * self.Imrhousq2(2,2,2)\
                               * (f7p(self.xzh2) - f7p(self.xzh1))\
                             + self.q1(3) * self.Imrhousq2(2,2,3)\
                               * (f7p(self.xzh3) - f7p(self.xzh1)))\
                       - self.el*self.alphaQED*self.alphas_at_mt * self.vev**2/self.mc\
                         * self.aZu**2/96/np.pi**2/self.sw/self.cw/self.MZ\
                         * (   self.q1(2) * self.Imrhousq2(2,2,2)\
                               * (f7m(self.xzh2) - f7m(self.xzh1))\
                             + self.q1(3) * self.Imrhousq2(2,2,3)\
                               * (f7m(self.xzh3) - f7m(self.xzh1)))

        # Needed for chromo-EDM
        C3b_2loop_hZ =   self.el*self.alphaQED*self.alphas_at_mt * self.vev**2/self.mb\
                         * self.vZd**2/96/np.pi**2/self.sw/self.cw/self.MZ\
                         * (   self.q1(2) * self.Imrhodsq2(3,3,2)\
                               * (f7p(self.xzh2) - f7p(self.xzh1))\
                             + self.q1(3) * self.Imrhodsq2(3,3,3)\
                               * (f7p(self.xzh3) - f7p(self.xzh1)))\
                       + self.el*self.alphaQED*self.alphas_at_mt * self.vev**2/self.mb\
                         * self.aZd**2/96/np.pi**2/self.sw/self.cw/self.MZ\
                         * (   self.q1(2) * self.Imrhodsq2(3,3,2)\
                               * (f7m(self.xzh2) - f7m(self.xzh1))\
                             + self.q1(3) * self.Imrhodsq2(3,3,3)\
                               * (f7m(self.xzh3) - f7m(self.xzh1)))

        # remaining contributions
        C3u_2loop_kin = - self.el*self.alphaQED*self.alphas_at_mt*self.vZu/64/np.pi**2/self.Qu\
                          * self.vev**2/self.mumt/self.MZ\
                          * (   self.q1(2) * self.Imrhousq2(1,1,2)\
                              * (f12a(self.xzh2,self.cw**2) - f12a(self.xzh1,self.cw**2))\
                              + self.q1(3) * self.Imrhousq2(1,1,3)\
                              * (f12a(self.xzh3,self.cw**2) - f12a(self.xzh1,self.cw**2)))\
                       + self.el*self.alphaQED*self.alphas_at_mt/32/np.pi**2/self.sw\
                         * self.vev**2/self.mumt/self.MW\
                         * (   self.q1(2) * self.Imrhousq2(1,1,2)\
                               * (f8c(self.xwh2) - f8c(self.xwh1))\
                             + self.q1(3) * self.Imrhousq2(1,1,3)\
                               * (f8c(self.xwh3) - f8c(self.xwh1)))\
                       + self.el*self.alphaQED*self.alphas_at_mt/144/np.pi**2\
                         /self.Qu/self.sw**3\
                         * self.vev**2/self.mumt/self.MW\
                         * (   self.q1(2) * self.Imrhousq2(1,1,2)\
                               * (f12c(self.xwh2) - f12c(self.xwh1))\
                             + self.q1(3) * self.Imrhousq2(1,1,3)\
                               * (f12c(self.xwh3) - f12c(self.xwh1)))\
                       + self.el*self.alphaQED*self.alphas_at_mt/64/np.pi**2\
                         /self.Qu/self.sw**3\
                         * self.vev**2/self.mumt/self.MW\
                         * (   self.q1(2) * self.Imrhousq2(1,1,2)\
                               * (f8e(self.xwh2,self.xwH) - f8e(self.xwh1,self.xwH))\
                             + self.q1(3) * self.Imrhousq2(1,1,3)\
                               * (f8e(self.xwh3,self.xwH) - f8e(self.xwh1,self.xwH)))

        C3d_2loop_kin =   self.el*self.alphaQED*self.alphas_at_mt*self.vZd/64/np.pi**2/self.Qd\
                          * self.vev**2/self.mdmt/self.MZ\
                          * (   self.q1(2) * self.Imrhodsq2(1,1,2)\
                              * (f12a(self.xzh2,self.cw**2) - f12a(self.xzh1,self.cw**2))\
                              + self.q1(3) * self.Imrhodsq2(1,1,3)\
                              * (f12a(self.xzh3,self.cw**2) - f12a(self.xzh1,self.cw**2)))\
                       - self.el*self.alphaQED*self.alphas_at_mt/32/np.pi**2/self.sw\
                         * self.vev**2/self.mdmt/self.MW\
                         * (   self.q1(2) * self.Imrhodsq2(1,1,2)\
                               * (f8c(self.xwh2) - f8c(self.xwh1))\
                             + self.q1(3) * self.Imrhodsq2(1,1,3)\
                               * (f8c(self.xwh3) - f8c(self.xwh1)))\
                       + self.el*self.alphaQED*self.alphas_at_mt/144/np.pi**2\
                         /self.Qd/self.sw**3\
                         * self.vev**2/self.mdmt/self.MW\
                         * (   self.q1(2) * self.Imrhodsq2(1,1,2)\
                               * (f12b(self.xwh2) - f12b(self.xwh1))\
                             + self.q1(3) * self.Imrhodsq2(1,1,3)\
                               * (f12b(self.xwh3) - f12b(self.xwh1)))\
                       + self.el*self.alphaQED*self.alphas_at_mt/64/np.pi**2/self.Qd/self.sw**3\
                         * self.vev**2/self.mdmt/self.MW\
                         * (   self.q1(2) * self.Imrhodsq2(1,1,2)\
                               * (f8e(self.xwh2,self.xwH) - f8e(self.xwh1,self.xwH))\
                             + self.q1(3) * self.Imrhodsq2(1,1,3)\
                               * (f8e(self.xwh3,self.xwH) - f8e(self.xwh1,self.xwH)))

        C3s_2loop_kin =   self.el*self.alphaQED*self.alphas_at_mt*self.vZd/64/np.pi**2/self.Qd\
                          * self.vev**2/self.msmt/self.MZ\
                          * (   self.q1(2) * self.Imrhodsq2(2,2,2)\
                              * (f12a(self.xzh2,self.cw**2) - f12a(self.xzh1,self.cw**2))\
                              + self.q1(3) * self.Imrhodsq2(2,2,3)\
                              * (f12a(self.xzh3,self.cw**2) - f12a(self.xzh1,self.cw**2)))\
                       - self.el*self.alphaQED*self.alphas_at_mt/32/np.pi**2/self.sw\
                         * self.vev**2/self.msmt/self.MW\
                         * (   self.q1(2) * self.Imrhodsq2(2,2,2)\
                               * (f8c(self.xwh2) - f8c(self.xwh1))\
                             + self.q1(3) * self.Imrhodsq2(2,2,3)\
                               * (f8c(self.xwh3) - f8c(self.xwh1)))\
                       + self.el*self.alphaQED*self.alphas_at_mt/144/np.pi**2\
                         /self.Qd/self.sw**3\
                         * self.vev**2/self.msmt/self.MW\
                         * (   self.q1(2) * self.Imrhodsq2(2,2,2)\
                               * (f12b(self.xwh2) - f12b(self.xwh1))\
                             + self.q1(3) * self.Imrhodsq2(2,2,3)\
                               * (f12b(self.xwh3) - f12b(self.xwh1)))\
                       + self.el*self.alphaQED*self.alphas_at_mt/64/np.pi**2/self.Qd/self.sw**3\
                         * self.vev**2/self.msmt/self.MW\
                         * (   self.q1(2) * self.Imrhodsq2(2,2,2)\
                               * (f8e(self.xwh2,self.xwH) - f8e(self.xwh1,self.xwH))\
                             + self.q1(3) * self.Imrhodsq2(2,2,3)\
                               * (f8e(self.xwh3,self.xwH) - f8e(self.xwh1,self.xwH)))


        # Higgs potential contributions:

        # charged Higgs and photon
        C3u_2loop_HA = self.alphaQED*self.alphas_at_mt/8/np.pi**2*self.vev**3/self.mumt\
                      * (   self.Imrhousq2(1,1,1) * (self.q1(1) * self.Z3 + self.ReZ7q2(1))\
                            * f9(self.xHh1) / self.Mh1**2\
                          + self.Imrhousq2(1,1,2) * (self.q1(2) * self.Z3 + self.ReZ7q2(2))\
                            * f9(self.xHh2) / self.Mh2**2\
                          + self.Imrhousq2(1,1,3) * (self.q1(3) * self.Z3 + self.ReZ7q2(3))\
                            * f9(self.xHh3) / self.Mh3**2)

        C3d_2loop_HA = - self.alphaQED*self.alphas_at_mt/8/np.pi**2*self.vev**3/self.mdmt\
                      * (   self.Imrhodsq2(1,1,1) * (self.q1(1) * self.Z3 + self.ReZ7q2(1))\
                            * f9(self.xHh1) / self.Mh1**2\
                          + self.Imrhodsq2(1,1,2) * (self.q1(2) * self.Z3 + self.ReZ7q2(2))\
                            * f9(self.xHh2) / self.Mh2**2\
                          + self.Imrhodsq2(1,1,3) * (self.q1(3) * self.Z3 + self.ReZ7q2(3))\
                            * f9(self.xHh3) / self.Mh3**2)

        C3s_2loop_HA = - self.alphaQED*self.alphas_at_mt/8/np.pi**2*self.vev**3/self.msmt\
                      * (   self.Imrhodsq2(2,2,1) * (self.q1(1) * self.Z3 + self.ReZ7q2(1))\
                            * f9(self.xHh1) / self.Mh1**2\
                          + self.Imrhodsq2(2,2,2) * (self.q1(2) * self.Z3 + self.ReZ7q2(2))\
                            * f9(self.xHh2) / self.Mh2**2\
                          + self.Imrhodsq2(2,2,3) * (self.q1(3) * self.Z3 + self.ReZ7q2(3))\
                            * f9(self.xHh3) / self.Mh3**2)

        # charged Higgs and Z boson
        C3u_2loop_HZ = - self.alphaQED*self.alphas_at_mt*self.vZu/32/np.pi**2\
                         *self.vev**3/self.mumt\
                      * (self.cw**2 - self.sw**2)/self.sw/self.cw/self.Qu\
                      * (   self.Imrhousq2(1,1,1) * (self.q1(1) * self.Z3 + self.ReZ7q2(1))\
                            * f10(self.xHh1,self.xzh1) / self.Mh1**2\
                          + self.Imrhousq2(1,1,2) * (self.q1(2) * self.Z3 + self.ReZ7q2(2))\
                            * f10(self.xHh2,self.xzh2) / self.Mh2**2\
                          + self.Imrhousq2(1,1,3) * (self.q1(3) * self.Z3 + self.ReZ7q2(3))\
                            * f10(self.xHh3,self.xzh3) / self.Mh3**2)

        C3d_2loop_HZ = self.alphaQED*self.alphas_at_mt*self.vZd/32/np.pi**2\
                       *self.vev**3/self.mdmt\
                      * (self.cw**2 - self.sw**2)/self.sw/self.cw/self.Qd\
                      * (   self.Imrhodsq2(1,1,1) * (self.q1(1) * self.Z3 + self.ReZ7q2(1))\
                            * f10(self.xHh1,self.xzh1) / self.Mh1**2\
                          + self.Imrhodsq2(1,1,2) * (self.q1(2) * self.Z3 + self.ReZ7q2(2))\
                            * f10(self.xHh2,self.xzh2) / self.Mh2**2\
                          + self.Imrhodsq2(1,1,3) * (self.q1(3) * self.Z3 + self.ReZ7q2(3))\
                            * f10(self.xHh3,self.xzh3) / self.Mh3**2)

        C3s_2loop_HZ = self.alphaQED*self.alphas_at_mt*self.vZd/32/np.pi**2\
                       *self.vev**3/self.msmt\
                      * (self.cw**2 - self.sw**2)/self.sw/self.cw/self.Qd\
                      * (   self.Imrhodsq2(2,2,1) * (self.q1(1) * self.Z3 + self.ReZ7q2(1))\
                            * f10(self.xHh1,self.xzh1) / self.Mh1**2\
                          + self.Imrhodsq2(2,2,2) * (self.q1(2) * self.Z3 + self.ReZ7q2(2))\
                            * f10(self.xHh2,self.xzh2) / self.Mh2**2\
                          + self.Imrhodsq2(2,2,3) * (self.q1(3) * self.Z3 + self.ReZ7q2(3))\
                            * f10(self.xHh3,self.xzh3) / self.Mh3**2)

        # charged Higgs and W boson
        C3u_2loop_HW = self.alphaQED*self.alphas_at_mt/64/np.pi**2/self.sw**2\
                       /self.Qu*self.vev**3/self.mumt\
                      * (   self.Imrhousq2(1,1,1) * (self.q1(1) * self.Z3 + self.ReZ7q2(1))\
                            * f11(self.xHh1,self.xwh1) / self.Mh1**2\
                          + self.Imrhousq2(1,1,2) * (self.q1(2) * self.Z3 + self.ReZ7q2(2))\
                            * f11(self.xHh2,self.xwh2) / self.Mh2**2\
                          + self.Imrhousq2(1,1,3) * (self.q1(3) * self.Z3 + self.ReZ7q2(3))\
                            * f11(self.xHh3,self.xwh3) / self.Mh3**2)

        C3d_2loop_HW = self.alphaQED*self.alphas_at_mt/64/np.pi**2/self.sw**2\
                       /self.Qd*self.vev**3/self.mdmt\
                      * (   self.Imrhodsq2(1,1,1) * (self.q1(1) * self.Z3 + self.ReZ7q2(1))\
                            * f11(self.xHh1,self.xwh1) / self.Mh1**2\
                          + self.Imrhodsq2(1,1,2) * (self.q1(2) * self.Z3 + self.ReZ7q2(2))\
                            * f11(self.xHh2,self.xwh2) / self.Mh2**2\
                          + self.Imrhodsq2(1,1,3) * (self.q1(3) * self.Z3 + self.ReZ7q2(3))\
                            * f11(self.xHh3,self.xwh3) / self.Mh3**2)

        C3s_2loop_HW = self.alphaQED*self.alphas_at_mt/64/np.pi**2/self.sw**2\
                       /self.Qd*self.vev**3/self.msmt\
                      * (   self.Imrhodsq2(2,2,1) * (self.q1(1) * self.Z3 + self.ReZ7q2(1))\
                            * f11(self.xHh1,self.xwh1) / self.Mh1**2\
                          + self.Imrhodsq2(2,2,2) * (self.q1(2) * self.Z3 + self.ReZ7q2(2))\
                            * f11(self.xHh2,self.xwh2) / self.Mh2**2\
                          + self.Imrhodsq2(2,2,3) * (self.q1(3) * self.Z3 + self.ReZ7q2(3))\
                            * f11(self.xHh3,self.xwh3) / self.Mh3**2)

        #-------------#
        # chromo-EDMs #
        #-------------#

        # Top-quark contribution 
        C4u_2loop_th = - self.alphas_at_mt**2/8/np.pi**2 * self.mt/self.mumt * self.vev**2\
                       * (   1/self.Mh1**2\
                           * (   f1(self.xth1) * self.Imrhousq2(3,3,1)\
                               * (self.mumt/self.vev * self.q1(1) + self.Rerhousq2(1,1,1))
                               + f2(self.xth1) * self.Imrhousq2(1,1,1)\
                               * (self.mt/self.vev * self.q1(1) + self.Rerhouq2s(3,3,1)))
                           + 1/self.Mh2**2\
                           * (   f1(self.xth2) * self.Imrhousq2(3,3,2)\
                               * (self.mumt/self.vev * self.q1(2) + self.Rerhousq2(1,1,2))
                               + f2(self.xth2) * self.Imrhousq2(1,1,2)\
                               * (self.mt/self.vev * self.q1(2) + self.Rerhouq2s(3,3,2)))
                           + 1/self.Mh3**2\
                           * (   f1(self.xth3) * self.Imrhousq2(3,3,3)\
                               * (self.mumt/self.vev * self.q1(3) + self.Rerhousq2(1,1,3))
                               + f2(self.xth3) * self.Imrhousq2(1,1,3)\
                               * (self.mt/self.vev * self.q1(3) + self.Rerhouq2s(3,3,3)))
                         )

        C4d_2loop_th = - self.alphas_at_mt**2/8/np.pi**2 * self.mt/self.mdmt * self.vev**2\
                       * (   1/self.Mh1**2\
                           * (   f1(self.xth1) * self.Imrhousq2(3,3,1)\
                               * (self.mdmt/self.vev * self.q1(1) + self.Rerhodsq2(1,1,1))
                               - f2(self.xth1) * self.Imrhodsq2(1,1,1)\
                               * (self.mt/self.vev * self.q1(1) + self.Rerhouq2s(3,3,1)))
                           + 1/self.Mh2**2\
                           * (   f1(self.xth2) * self.Imrhousq2(3,3,2)\
                               * (self.mdmt/self.vev * self.q1(2) + self.Rerhodsq2(1,1,2))
                               - f2(self.xth2) * self.Imrhodsq2(1,1,2)\
                               * (self.mt/self.vev * self.q1(2) + self.Rerhouq2s(3,3,2)))
                           + 1/self.Mh3**2\
                           * (   f1(self.xth3) * self.Imrhousq2(3,3,3)\
                               * (self.mdmt/self.vev * self.q1(3) + self.Rerhodsq2(1,1,3))
                               - f2(self.xth3) * self.Imrhodsq2(1,1,3)\
                               * (self.mt/self.vev * self.q1(3) + self.Rerhouq2s(3,3,3)))
                         )

        C4s_2loop_th = - self.alphas_at_mt**2/8/np.pi**2 * self.mt/self.msmt * self.vev**2\
                       * (   1/self.Mh1**2\
                           * (   f1(self.xth1) * self.Imrhousq2(3,3,1)\
                               * (self.msmt/self.vev * self.q1(1) + self.Rerhodsq2(2,2,1))
                               - f2(self.xth1) * self.Imrhodsq2(2,2,1)\
                               * (self.mt/self.vev * self.q1(1) + self.Rerhouq2s(3,3,1)))
                           + 1/self.Mh2**2\
                           * (   f1(self.xth2) * self.Imrhousq2(3,3,2)\
                               * (self.msmt/self.vev * self.q1(2) + self.Rerhodsq2(2,2,2))
                               - f2(self.xth2) * self.Imrhodsq2(2,2,2)\
                               * (self.mt/self.vev * self.q1(2) + self.Rerhouq2s(3,3,2)))
                           + 1/self.Mh3**2\
                           * (   f1(self.xth3) * self.Imrhousq2(3,3,3)\
                               * (self.msmt/self.vev * self.q1(3) + self.Rerhodsq2(2,2,3))
                               - f2(self.xth3) * self.Imrhodsq2(2,2,3)\
                               * (self.mt/self.vev * self.q1(3) + self.Rerhouq2s(3,3,3)))
                         )

        C4c_2loop_th = - self.alphas_at_mt**2/8/np.pi**2 * self.mt/self.mc * self.vev**2\
                       * (   1/self.Mh1**2\
                           * (   f1(self.xth1) * self.Imrhousq2(3,3,1)\
                               * (self.mc/self.vev * self.q1(1) + self.Rerhousq2(2,2,1))
                               + f2(self.xth1) * self.Imrhousq2(2,2,1)\
                               * (self.mt/self.vev * self.q1(1) + self.Rerhouq2s(3,3,1)))
                           + 1/self.Mh2**2\
                           * (   f1(self.xth2) * self.Imrhousq2(3,3,2)\
                               * (self.mc/self.vev * self.q1(2) + self.Rerhousq2(2,2,2))
                               + f2(self.xth2) * self.Imrhousq2(2,2,2)\
                               * (self.mt/self.vev * self.q1(2) + self.Rerhouq2s(3,3,2)))
                           + 1/self.Mh3**2\
                           * (   f1(self.xth3) * self.Imrhousq2(3,3,3)\
                               * (self.mc/self.vev * self.q1(3) + self.Rerhousq2(2,2,3))
                               + f2(self.xth3) * self.Imrhousq2(2,2,3)\
                               * (self.mt/self.vev * self.q1(3) + self.Rerhouq2s(3,3,3)))
                         )

        C4b_2loop_th = - self.alphas_at_mt**2/8/np.pi**2 * self.mt/self.mb * self.vev**2\
                       * (   1/self.Mh1**2\
                           * (   f1(self.xth1) * self.Imrhousq2(3,3,1)\
                               * (self.mb/self.vev * self.q1(1) + self.Rerhodsq2(3,3,1))
                               - f2(self.xth1) * self.Imrhodsq2(3,3,1)\
                               * (self.mt/self.vev * self.q1(1) + self.Rerhouq2s(3,3,1)))
                           + 1/self.Mh2**2\
                           * (   f1(self.xth2) * self.Imrhousq2(3,3,2)\
                               * (self.mb/self.vev * self.q1(2) + self.Rerhodsq2(3,3,2))
                               - f2(self.xth2) * self.Imrhodsq2(3,3,2)\
                               * (self.mt/self.vev * self.q1(2) + self.Rerhouq2s(3,3,2)))
                           + 1/self.Mh3**2\
                           * (   f1(self.xth3) * self.Imrhousq2(3,3,3)\
                               * (self.mb/self.vev * self.q1(3) + self.Rerhodsq2(3,3,3))
                               - f2(self.xth3) * self.Imrhodsq2(3,3,3)\
                               * (self.mt/self.vev * self.q1(3) + self.Rerhouq2s(3,3,3)))
                         )



        # Higgs kinetic contributions
        C4u_2loop_kin = - self.el*self.alphaQED*self.alphas_at_mt/96/np.pi**2/self.sw**3\
                         * self.vev**2/self.mumt/self.MW\
                         * (   self.q1(2) * self.Imrhousq2(1,1,2)\
                               * (f13(self.xwh2) - f13(self.xwh1))\
                             + self.q1(3) * self.Imrhousq2(1,1,3)\
                               * (f13(self.xwh3) - f13(self.xwh1)))\
                         - C3u_2loop_hZ

        C4d_2loop_kin =  self.el*self.alphaQED*self.alphas_at_mt/96/np.pi**2/self.sw**3\
                         * self.vev**2/self.mdmt/self.MW\
                         * (   self.q1(2) * self.Imrhodsq2(1,1,2)\
                               * (f13(self.xwh2) - f13(self.xwh1))\
                             + self.q1(3) * self.Imrhodsq2(1,1,3)\
                               * (f13(self.xwh3) - f13(self.xwh1)))\
                         - C3d_2loop_hZ

        C4s_2loop_kin =  self.el*self.alphaQED*self.alphas_at_mt/96/np.pi**2/self.sw**3\
                         * self.vev**2/self.msmt/self.MW\
                         * (   self.q1(2) * self.Imrhodsq2(2,2,2)\
                               * (f13(self.xwh2) - f13(self.xwh1))\
                             + self.q1(3) * self.Imrhodsq2(2,2,3)\
                               * (f13(self.xwh3) - f13(self.xwh1)))\
                         - C3s_2loop_hZ

        C4c_2loop_kin = - self.el*self.alphaQED*self.alphas_at_mt/96/np.pi**2/self.sw**3\
                         * self.vev**2/self.mc/self.MW\
                         * (   self.q1(2) * self.Imrhousq2(2,2,2)\
                               * (f13(self.xwh2) - f13(self.xwh1))\
                             + self.q1(3) * self.Imrhousq2(2,2,3)\
                               * (f13(self.xwh3) - f13(self.xwh1)))\
                         - C3c_2loop_hZ

        C4b_2loop_kin =  self.el*self.alphaQED*self.alphas_at_mt/96/np.pi**2/self.sw**3\
                         * self.vev**2/self.mb/self.MW\
                         * (   self.q1(2) * self.Imrhodsq2(3,3,2)\
                               * (f13(self.xwh2) - f13(self.xwh1))\
                             + self.q1(3) * self.Imrhodsq2(3,3,3)\
                               * (f13(self.xwh3) - f13(self.xwh1)))\
                         - C3b_2loop_hZ


        #-------------------#
        # Weinberg operator #
        #-------------------#

        Cwbo_2loop = - self.alphas_at_mt**2/32/np.pi**2 * self.vev**2\
                       * (   (self.Imrhousrhousq2sq(3,3,3,3,1)\
                              + 2*self.q1(1)*self.mt/self.vev*self.Imrhousq2(3,3,1))\
                              * f14(self.xth1)/self.Mh1**2\
                           + (self.Imrhousrhousq2sq(3,3,3,3,2)\
                              + 2*self.q1(2)*self.mt/self.vev*self.Imrhousq2(3,3,2))\
                              * f14(self.xth2)/self.Mh2**2\
                           + (self.Imrhousrhousq2sq(3,3,3,3,3)\
                              + 2*self.q1(3)*self.mt/self.vev*self.Imrhousq2(3,3,3))\
                              * f14(self.xth3)/self.Mh3**2)\
                     - self.alphas_at_mt**2/32/np.pi**2 * self.vev**2\
                       * (   (self.Imrhousrhousq2sq(1,3,3,1,1)\
                              + self.q1(1)*self.mt/self.vev*self.Imrhousq2(1,3,1))\
                              * f15(self.xth1)/self.Mh1**2\
                           + (self.Imrhousrhousq2sq(1,3,3,1,2)\
                              + self.q1(2)*self.mt/self.vev*self.Imrhousq2(1,3,2))\
                              * f15(self.xth2)/self.Mh2**2\
                           + (self.Imrhousrhousq2sq(1,3,3,1,3)\
                              + self.q1(3)*self.mt/self.vev*self.Imrhousq2(1,3,3))\
                              * f15(self.xth3)/self.Mh3**2)\
                     - self.alphas_at_mt**2/32/np.pi**2 * self.vev**2\
                       * (   (self.Imrhousrhousq2sq(2,3,3,2,1)\
                              + self.q1(1)*self.mt/self.vev*self.Imrhousq2(2,3,1))\
                              * f15(self.xth1)/self.Mh1**2\
                           + (self.Imrhousrhousq2sq(2,3,3,2,2)\
                              + self.q1(2)*self.mt/self.vev*self.Imrhousq2(2,3,2))\
                              * f15(self.xth2)/self.Mh2**2\
                           + (self.Imrhousrhousq2sq(2,3,3,2,3)\
                              + self.q1(3)*self.mt/self.vev*self.Imrhousq2(2,3,3))\
                              * f15(self.xth3)/self.Mh3**2)\
                     - self.alphas_at_mt**2/16/np.pi**2 * self.vev**2/self.MHp**2\
                       * (   self.Imrhodsrhou(1,3,1,3)\
                           + self.Imrhodsrhou(2,3,2,3)\
                           + self.Imrhodsrhou(3,3,3,3))*f15(self.xtH)


        #------------------------------------------------#
        # One-loop neutral and charged box contributions #
        #------------------------------------------------#

        C3cd_Hp = self.alphaQED/16/np.pi/self.sw**2 * self.vev**2/self.MHp**2\
                  * self.Imrhourhods(2,2,1,1) * np.log(self.xwH)/(self.xwH-1)
        C3cd_h = - self.alphaQED/16/np.pi * self.vZu * self.vZd\
                 * (   self.vev**2/self.Mh1**2\
                     * np.log(self.xzh1)/(self.xzh1-1)\
                     * (   self.Imrhourhods(2,2,1,1)*self.absq2(1)**2
                         - self.mdmt/self.vev * self.q1(1) * self.Imrhousq2(2,2,1)
                         + self.mc/self.vev * self.q1(1) * self.Imrhodsq2(1,1,1))
                     + self.vev**2/self.Mh2**2\
                     * np.log(self.xzh2)/(self.xzh2-1)\
                     * (   self.Imrhourhods(2,2,1,1)*self.absq2(2)**2
                         - self.mdmt/self.vev * self.q1(2) * self.Imrhousq2(2,2,2)
                         + self.mc/self.vev * self.q1(2) * self.Imrhodsq2(1,1,2))
                     + self.vev**2/self.Mh3**2\
                     * np.log(self.xzh3)/(self.xzh3-1)\
                     * (   self.Imrhourhods(2,2,1,1)*self.absq2(3)**2
                         - self.mdmt/self.vev * self.q1(3) * self.Imrhousq2(2,2,3)
                         + self.mc/self.vev * self.q1(3) * self.Imrhodsq2(1,1,3)) )

        C3cs_Hp = self.alphaQED/16/np.pi/self.sw**2 * self.vev**2/self.MHp**2\
                  * self.Imrhourhods(2,2,2,2) * np.log(self.xwH)/(self.xwH-1)
        C3cs_h = - self.alphaQED/16/np.pi * self.vZu * self.vZd\
                 * (   self.vev**2/self.Mh1**2\
                     * np.log(self.xzh1)/(self.xzh1-1)\
                     * (   self.Imrhourhods(2,2,2,2)*self.absq2(1)**2
                         - self.msmt/self.vev * self.q1(1) * self.Imrhousq2(2,2,1)
                         + self.mc/self.vev * self.q1(1) * self.Imrhodsq2(2,2,1))
                     + self.vev**2/self.Mh2**2\
                     * np.log(self.xzh2)/(self.xzh2-1)\
                     * (   self.Imrhourhods(2,2,2,2)*self.absq2(2)**2
                         - self.msmt/self.vev * self.q1(2) * self.Imrhousq2(2,2,2)
                         + self.mc/self.vev * self.q1(2) * self.Imrhodsq2(2,2,2))
                     + self.vev**2/self.Mh3**2\
                     * np.log(self.xzh3)/(self.xzh3-1)\
                     * (   self.Imrhourhods(2,2,2,2)*self.absq2(3)**2
                         - self.msmt/self.vev * self.q1(3) * self.Imrhousq2(2,2,3)
                         + self.mc/self.vev * self.q1(3) * self.Imrhodsq2(2,2,3)) )

        C3ud_Hp = self.alphaQED/16/np.pi/self.sw**2 * self.vev**2/self.MHp**2\
                  * self.Imrhourhods(1,1,1,1) * np.log(self.xwH)/(self.xwH-1)
        C3ud_h = - self.alphaQED/16/np.pi * self.vZu * self.vZd\
                 * (   self.vev**2/self.Mh1**2\
                     * np.log(self.xzh1)/(self.xzh1-1)\
                     * (   self.Imrhourhods(1,1,1,1)*self.absq2(1)**2
                         - self.mdmt/self.vev * self.q1(1) * self.Imrhousq2(1,1,1)
                         + self.mumt/self.vev * self.q1(1) * self.Imrhodsq2(1,1,1))
                     + self.vev**2/self.Mh2**2\
                     * np.log(self.xzh2)/(self.xzh2-1)\
                     * (   self.Imrhourhods(1,1,1,1)*self.absq2(2)**2
                         - self.mdmt/self.vev * self.q1(2) * self.Imrhousq2(1,1,2)
                         + self.mumt/self.vev * self.q1(2) * self.Imrhodsq2(1,1,2))
                     + self.vev**2/self.Mh3**2\
                     * np.log(self.xzh3)/(self.xzh3-1)\
                     * (   self.Imrhourhods(1,1,1,1)*self.absq2(3)**2
                         - self.mdmt/self.vev * self.q1(3) * self.Imrhousq2(1,1,3)
                         + self.mumt/self.vev * self.q1(3) * self.Imrhodsq2(1,1,3)) )

        C3us_Hp = self.alphaQED/16/np.pi/self.sw**2 * self.vev**2/self.MHp**2\
                  * self.Imrhourhods(1,1,2,2) * np.log(self.xwH)/(self.xwH-1)
        C3us_h = - self.alphaQED/16/np.pi * self.vZu * self.vZd\
                 * (   self.vev**2/self.Mh1**2\
                     * np.log(self.xzh1)/(self.xzh1-1)\
                     * (   self.Imrhourhods(1,1,2,2)*self.absq2(1)**2
                         - self.msmt/self.vev * self.q1(1) * self.Imrhousq2(1,1,1)
                         + self.mumt/self.vev * self.q1(1) * self.Imrhodsq2(2,2,1))
                     + self.vev**2/self.Mh2**2\
                     * np.log(self.xzh2)/(self.xzh2-1)\
                     * (   self.Imrhourhods(1,1,2,2)*self.absq2(2)**2
                         - self.msmt/self.vev * self.q1(2) * self.Imrhousq2(1,1,2)
                         + self.mumt/self.vev * self.q1(2) * self.Imrhodsq2(2,2,2))
                     + self.vev**2/self.Mh3**2\
                     * np.log(self.xzh3)/(self.xzh3-1)\
                     * (   self.Imrhourhods(1,1,2,2)*self.absq2(3)**2
                         - self.msmt/self.vev * self.q1(3) * self.Imrhousq2(1,1,3)
                         + self.mumt/self.vev * self.q1(3) * self.Imrhodsq2(2,2,3)) )

        C3ub_Hp = self.alphaQED/16/np.pi/self.sw**2 * self.vev**2/self.MHp**2\
                  * self.Imrhourhods(1,1,3,3) * f16(self.xwH, self.xtH)
        C3ub_h = - self.alphaQED/16/np.pi * self.vZu * self.vZd\
                 * (   self.vev**2/self.Mh1**2\
                     * np.log(self.xzh1)/(self.xzh1-1)\
                     * (   self.Imrhourhods(1,1,3,3)*self.absq2(1)**2
                         - self.mb/self.vev * self.q1(1) * self.Imrhousq2(1,1,1)
                         + self.mumt/self.vev * self.q1(1) * self.Imrhodsq2(3,3,1))
                     + self.vev**2/self.Mh2**2\
                     * np.log(self.xzh2)/(self.xzh2-1)\
                     * (   self.Imrhourhods(1,1,3,3)*self.absq2(2)**2
                         - self.mb/self.vev * self.q1(2) * self.Imrhousq2(1,1,2)
                         + self.mumt/self.vev * self.q1(2) * self.Imrhodsq2(3,3,2))
                     + self.vev**2/self.Mh3**2\
                     * np.log(self.xzh3)/(self.xzh3-1)\
                     * (   self.Imrhourhods(1,1,3,3)*self.absq2(3)**2
                         - self.mb/self.vev * self.q1(3) * self.Imrhousq2(1,1,3)
                         + self.mumt/self.vev * self.q1(3) * self.Imrhodsq2(3,3,3)) )

        C3cb_Hp = self.alphaQED/16/np.pi/self.sw**2 * self.vev**2/self.MHp**2\
                  * self.Imrhourhods(2,2,3,3) * f16(self.xwH, self.xtH)
        C3cb_h = - self.alphaQED/16/np.pi * self.vZu * self.vZd\
                 * (   self.vev**2/self.Mh1**2\
                     * np.log(self.xzh1)/(self.xzh1-1)\
                     * (   self.Imrhourhods(2,2,3,3)*self.absq2(1)**2
                         - self.mb/self.vev * self.q1(1) * self.Imrhousq2(2,2,1)
                         + self.mc/self.vev * self.q1(1) * self.Imrhodsq2(3,3,1))
                     + self.vev**2/self.Mh2**2\
                     * np.log(self.xzh2)/(self.xzh2-1)\
                     * (   self.Imrhourhods(2,2,3,3)*self.absq2(2)**2
                         - self.mb/self.vev * self.q1(2) * self.Imrhousq2(2,2,2)
                         + self.mc/self.vev * self.q1(2) * self.Imrhodsq2(3,3,2))
                     + self.vev**2/self.Mh3**2\
                     * np.log(self.xzh3)/(self.xzh3-1)\
                     * (   self.Imrhourhods(2,2,3,3)*self.absq2(3)**2
                         - self.mb/self.vev * self.q1(3) * self.Imrhousq2(2,2,3)
                         + self.mc/self.vev * self.q1(3) * self.Imrhodsq2(3,3,3)) )

        C3ds_h = - self.alphaQED/16/np.pi * self.vZd**2\
                 * (   self.vev**2/self.Mh1**2\
                     * np.log(self.xzh1)/(self.xzh1-1)\
                     * (   self.Imrhodsrhods(1,1,2,2)*self.absq2(1)**2
                         + self.msmt/self.vev * self.q1(1) * self.Imrhodsq2(1,1,1)
                         + self.mdmt/self.vev * self.q1(1) * self.Imrhodsq2(2,2,1))
                     + self.vev**2/self.Mh2**2\
                     * np.log(self.xzh2)/(self.xzh2-1)\
                     * (   self.Imrhodsrhods(1,1,2,2)*self.absq2(2)**2
                         + self.msmt/self.vev * self.q1(2) * self.Imrhodsq2(1,1,2)
                         + self.mdmt/self.vev * self.q1(2) * self.Imrhodsq2(2,2,2))
                     + self.vev**2/self.Mh3**2\
                     * np.log(self.xzh3)/(self.xzh3-1)\
                     * (   self.Imrhodsrhods(1,1,2,2)*self.absq2(3)**2
                         + self.msmt/self.vev * self.q1(3) * self.Imrhodsq2(1,1,3)
                         + self.mdmt/self.vev * self.q1(3) * self.Imrhodsq2(2,2,3)) )

        C3db_h = - self.alphaQED/16/np.pi * self.vZd**2\
                 * (   self.vev**2/self.Mh1**2\
                     * np.log(self.xzh1)/(self.xzh1-1)\
                     * (   self.Imrhodsrhods(1,1,3,3)*self.absq2(1)**2
                         + self.mb/self.vev * self.q1(1) * self.Imrhodsq2(1,1,1)
                         + self.mdmt/self.vev * self.q1(1) * self.Imrhodsq2(3,3,1))
                     + self.vev**2/self.Mh2**2\
                     * np.log(self.xzh2)/(self.xzh2-1)\
                     * (   self.Imrhodsrhods(1,1,3,3)*self.absq2(2)**2
                         + self.mb/self.vev * self.q1(2) * self.Imrhodsq2(1,1,2)
                         + self.mdmt/self.vev * self.q1(2) * self.Imrhodsq2(3,3,2))
                     + self.vev**2/self.Mh3**2\
                     * np.log(self.xzh3)/(self.xzh3-1)\
                     * (   self.Imrhodsrhods(1,1,3,3)*self.absq2(3)**2
                         + self.mb/self.vev * self.q1(3) * self.Imrhodsq2(1,1,3)
                         + self.mdmt/self.vev * self.q1(3) * self.Imrhodsq2(3,3,3)) )

        C3sb_h = - self.alphaQED/16/np.pi * self.vZd**2\
                 * (   self.vev**2/self.Mh1**2\
                     * np.log(self.xzh1)/(self.xzh1-1)\
                     * (   self.Imrhodsrhods(2,2,3,3)*self.absq2(1)**2
                         + self.mb/self.vev * self.q1(1) * self.Imrhodsq2(2,2,1)
                         + self.msmt/self.vev * self.q1(1) * self.Imrhodsq2(3,3,1))
                     + self.vev**2/self.Mh2**2\
                     * np.log(self.xzh2)/(self.xzh2-1)\
                     * (   self.Imrhodsrhods(2,2,3,3)*self.absq2(2)**2
                         + self.mb/self.vev * self.q1(2) * self.Imrhodsq2(2,2,2)
                         + self.msmt/self.vev * self.q1(2) * self.Imrhodsq2(3,3,2))
                     + self.vev**2/self.Mh3**2\
                     * np.log(self.xzh3)/(self.xzh3-1)\
                     * (   self.Imrhodsrhods(2,2,3,3)*self.absq2(3)**2
                         + self.mb/self.vev * self.q1(3) * self.Imrhodsq2(2,2,3)
                         + self.msmt/self.vev * self.q1(3) * self.Imrhodsq2(3,3,3)) )

        C3uc_h = self.alphaQED/16/np.pi * self.vZu**2\
                 * (   self.vev**2/self.Mh1**2\
                     * np.log(self.xzh1)/(self.xzh1-1)\
                     * (   self.Imrhousrhous(1,1,2,2)*self.absq2(1)**2
                         + self.mc/self.vev * self.q1(1) * self.Imrhousq2(1,1,1)
                         + self.mumt/self.vev * self.q1(1) * self.Imrhousq2(2,2,1))
                     + self.vev**2/self.Mh2**2\
                     * np.log(self.xzh2)/(self.xzh2-1)\
                     * (   self.Imrhousrhous(1,1,2,2)*self.absq2(2)**2
                         + self.mc/self.vev * self.q1(2) * self.Imrhousq2(1,1,2)
                         + self.mumt/self.vev * self.q1(2) * self.Imrhousq2(2,2,2))
                     + self.vev**2/self.Mh3**2\
                     * np.log(self.xzh3)/(self.xzh3-1)\
                     * (   self.Imrhousrhous(1,1,2,2)*self.absq2(3)**2
                         + self.mc/self.vev * self.q1(3) * self.Imrhousq2(1,1,3)
                         + self.mumt/self.vev * self.q1(3) * self.Imrhousq2(2,2,3)) )

        # Semileptonic boxes

        # Tau
        C2tauu_Hp = self.alphaQED/16/np.pi/self.sw**2\
                    * self.vev**3/self.MHp**2/self.mumt\
                    * self.Imrholrhous(3,3,1,1)\
                    * np.log(self.xwH)/(1 - self.xwH)

        C2tauu_h = - self.alphaQED/16/np.pi * self.vZu * self.vZe\
                 * (   self.vev**3/self.Mh1**2/self.mumt\
                     * np.log(self.xzh1)/(self.xzh1-1)\
                     * (   self.Imrholsrhou(3,3,1,1)*self.absq2(1)**2
                         - self.mtau/self.vev * self.q1(1) * self.Imrhousq2(1,1,1)
                         + self.mumt/self.vev * self.q1(1) * self.Imrholsq2(3,3,1))
                     + self.vev**3/self.Mh2**2/self.mumt\
                     * np.log(self.xzh2)/(self.xzh2-1)\
                     * (   self.Imrholsrhou(3,3,1,1)*self.absq2(2)**2
                         - self.mtau/self.vev * self.q1(2) * self.Imrhousq2(1,1,2)
                         + self.mumt/self.vev * self.q1(2) * self.Imrholsq2(3,3,2))
                     + self.vev**3/self.Mh3**2/self.mumt\
                     * np.log(self.xzh3)/(self.xzh3-1)\
                     * (   self.Imrholsrhou(3,3,1,1)*self.absq2(3)**2
                         - self.mtau/self.vev * self.q1(3) * self.Imrhousq2(1,1,3)
                         + self.mumt/self.vev * self.q1(3) * self.Imrholsq2(3,3,3)) )

        C2taud_h = - self.alphaQED/16/np.pi * self.vZd * self.vZe\
                 * (   self.vev**3/self.Mh1**2/self.mdmt\
                     * np.log(self.xzh1)/(self.xzh1-1)\
                     * (   self.Imrholsrhodsq2sq(3,3,1,1,1)
                         + self.mtau/self.vev * self.q1(1) * self.Imrhodsq2(1,1,1)
                         + self.mdmt/self.vev * self.q1(1) * self.Imrholsq2(3,3,1))
                     + self.vev**3/self.Mh2**2/self.mdmt\
                     * np.log(self.xzh2)/(self.xzh2-1)\
                     * (   self.Imrholsrhodsq2sq(3,3,1,1,2)
                         + self.mtau/self.vev * self.q1(2) * self.Imrhodsq2(1,1,2)
                         + self.mdmt/self.vev * self.q1(2) * self.Imrholsq2(3,3,2))
                     + self.vev**3/self.Mh3**2/self.mdmt\
                     * np.log(self.xzh3)/(self.xzh3-1)\
                     * (   self.Imrholsrhodsq2sq(3,3,1,1,3)
                         + self.mtau/self.vev * self.q1(3) * self.Imrhodsq2(1,1,3)
                         + self.mdmt/self.vev * self.q1(3) * self.Imrholsq2(3,3,3)) )

        C2taus_h = - self.alphaQED/16/np.pi * self.vZd * self.vZe\
                 * (   self.vev**3/self.Mh1**2/self.msmt\
                     * np.log(self.xzh1)/(self.xzh1-1)\
                     * (   self.Imrholsrhodsq2sq(3,3,2,2,1)
                         + self.mtau/self.vev * self.q1(1) * self.Imrhodsq2(2,2,1)
                         + self.msmt/self.vev * self.q1(1) * self.Imrholsq2(3,3,1))
                     + self.vev**3/self.Mh2**2/self.msmt\
                     * np.log(self.xzh2)/(self.xzh2-1)\
                     * (   self.Imrholsrhodsq2sq(3,3,2,2,2)
                         + self.mtau/self.vev * self.q1(2) * self.Imrhodsq2(2,2,2)
                         + self.msmt/self.vev * self.q1(2) * self.Imrholsq2(3,3,2))
                     + self.vev**3/self.Mh3**2/self.msmt\
                     * np.log(self.xzh3)/(self.xzh3-1)\
                     * (   self.Imrholsrhodsq2sq(3,3,2,2,3)
                         + self.mtau/self.vev * self.q1(3) * self.Imrhodsq2(2,2,3)
                         + self.msmt/self.vev * self.q1(3) * self.Imrholsq2(3,3,3)) )


        # Mu
        C2muu_Hp = self.alphaQED/16/np.pi/self.sw**2\
                    * self.vev**3/self.MHp**2/self.mumt\
                    * self.Imrholrhous(2,2,1,1)\
                    * np.log(self.xwH)/(1 - self.xwH)

        C2muu_h = - self.alphaQED/16/np.pi * self.vZu * self.vZe\
                 * (   self.vev**3/self.Mh1**2/self.mumt\
                     * np.log(self.xzh1)/(self.xzh1-1)\
                     * (   self.Imrholsrhou(2,2,1,1)*self.absq2(1)**2
                         - self.mmu/self.vev * self.q1(1) * self.Imrhousq2(1,1,1)
                         + self.mumt/self.vev * self.q1(1) * self.Imrholsq2(2,2,1))
                     + self.vev**3/self.Mh2**2/self.mumt\
                     * np.log(self.xzh2)/(self.xzh2-1)\
                     * (   self.Imrholsrhou(2,2,1,1)*self.absq2(2)**2
                         - self.mmu/self.vev * self.q1(2) * self.Imrhousq2(1,1,2)
                         + self.mumt/self.vev * self.q1(2) * self.Imrholsq2(2,2,2))
                     + self.vev**3/self.Mh3**2/self.mumt\
                     * np.log(self.xzh3)/(self.xzh3-1)\
                     * (   self.Imrholsrhou(2,2,1,1)*self.absq2(3)**2
                         - self.mmu/self.vev * self.q1(3) * self.Imrhousq2(1,1,3)
                         + self.mumt/self.vev * self.q1(3) * self.Imrholsq2(2,2,3)) )

        C2mud_h = - self.alphaQED/16/np.pi * self.vZd * self.vZe\
                 * (   self.vev**3/self.Mh1**2/self.mdmt\
                     * np.log(self.xzh1)/(self.xzh1-1)\
                     * (   self.Imrholsrhodsq2sq(2,2,1,1,1)
                         + self.mmu/self.vev * self.q1(1) * self.Imrhodsq2(1,1,1)
                         + self.mdmt/self.vev * self.q1(1) * self.Imrholsq2(2,2,1))
                     + self.vev**3/self.Mh2**2/self.mdmt\
                     * np.log(self.xzh2)/(self.xzh2-1)\
                     * (   self.Imrholsrhodsq2sq(2,2,1,1,2)
                         + self.mmu/self.vev * self.q1(2) * self.Imrhodsq2(1,1,2)
                         + self.mdmt/self.vev * self.q1(2) * self.Imrholsq2(2,2,2))
                     + self.vev**3/self.Mh3**2/self.mdmt\
                     * np.log(self.xzh3)/(self.xzh3-1)\
                     * (   self.Imrholsrhodsq2sq(2,2,1,1,3)
                         + self.mmu/self.vev * self.q1(3) * self.Imrhodsq2(1,1,3)
                         + self.mdmt/self.vev * self.q1(3) * self.Imrholsq2(2,2,3)) )

        C2mus_h = - self.alphaQED/16/np.pi * self.vZd * self.vZe\
                 * (   self.vev**3/self.Mh1**2/self.msmt\
                     * np.log(self.xzh1)/(self.xzh1-1)\
                     * (   self.Imrholsrhodsq2sq(2,2,2,2,1)
                         + self.mmu/self.vev * self.q1(1) * self.Imrhodsq2(2,2,1)
                         + self.msmt/self.vev * self.q1(1) * self.Imrholsq2(2,2,1))
                     + self.vev**3/self.Mh2**2/self.msmt\
                     * np.log(self.xzh2)/(self.xzh2-1)\
                     * (   self.Imrholsrhodsq2sq(2,2,2,2,2)
                         + self.mmu/self.vev * self.q1(2) * self.Imrhodsq2(2,2,2)
                         + self.msmt/self.vev * self.q1(2) * self.Imrholsq2(2,2,2))
                     + self.vev**3/self.Mh3**2/self.msmt\
                     * np.log(self.xzh3)/(self.xzh3-1)\
                     * (   self.Imrholsrhodsq2sq(2,2,2,2,3)
                         + self.mmu/self.vev * self.q1(3) * self.Imrhodsq2(2,2,3)
                         + self.msmt/self.vev * self.q1(3) * self.Imrholsq2(2,2,3)) )


        # Electron
        C2eu_Hp = self.alphaQED/16/np.pi/self.sw**2\
                    * self.vev**3/self.MHp**2/self.mumt\
                    * self.Imrholrhous(1,1,1,1)\
                    * np.log(self.xwH)/(1 - self.xwH)

        C2eu_h = - self.alphaQED/16/np.pi * self.vZu * self.vZe\
                 * (   self.vev**3/self.Mh1**2/self.mumt\
                     * np.log(self.xzh1)/(self.xzh1-1)\
                     * (   self.Imrholsrhou(1,1,1,1)*self.absq2(1)**2
                         - self.me/self.vev * self.q1(1) * self.Imrhousq2(1,1,1)
                         + self.mumt/self.vev * self.q1(1) * self.Imrholsq2(1,1,1))
                     + self.vev**3/self.Mh2**2/self.mumt\
                     * np.log(self.xzh2)/(self.xzh2-1)\
                     * (   self.Imrholsrhou(1,1,1,1)*self.absq2(2)**2
                         - self.me/self.vev * self.q1(2) * self.Imrhousq2(1,1,2)
                         + self.mumt/self.vev * self.q1(2) * self.Imrholsq2(1,1,2))
                     + self.vev**3/self.Mh3**2/self.mumt\
                     * np.log(self.xzh3)/(self.xzh3-1)\
                     * (   self.Imrholsrhou(1,1,1,1)*self.absq2(3)**2
                         - self.me/self.vev * self.q1(3) * self.Imrhousq2(1,1,3)
                         + self.mumt/self.vev * self.q1(3) * self.Imrholsq2(1,1,3)) )

        C2ed_h = - self.alphaQED/16/np.pi * self.vZd * self.vZe\
                 * (   self.vev**3/self.Mh1**2/self.mdmt\
                     * np.log(self.xzh1)/(self.xzh1-1)\
                     * (   self.Imrholsrhodsq2sq(1,1,1,1,1)
                         + self.me/self.vev * self.q1(1) * self.Imrhodsq2(1,1,1)
                         + self.mdmt/self.vev * self.q1(1) * self.Imrholsq2(1,1,1))
                     + self.vev**3/self.Mh2**2/self.mdmt\
                     * np.log(self.xzh2)/(self.xzh2-1)\
                     * (   self.Imrholsrhodsq2sq(1,1,1,1,2)
                         + self.me/self.vev * self.q1(2) * self.Imrhodsq2(1,1,2)
                         + self.mdmt/self.vev * self.q1(2) * self.Imrholsq2(1,1,2))
                     + self.vev**3/self.Mh3**2/self.mdmt\
                     * np.log(self.xzh3)/(self.xzh3-1)\
                     * (   self.Imrholsrhodsq2sq(1,1,1,1,3)
                         + self.me/self.vev * self.q1(3) * self.Imrhodsq2(1,1,3)
                         + self.mdmt/self.vev * self.q1(3) * self.Imrholsq2(1,1,3)) )

        C2es_h = - self.alphaQED/16/np.pi * self.vZd * self.vZe\
                 * (   self.vev**3/self.Mh1**2/self.msmt\
                     * np.log(self.xzh1)/(self.xzh1-1)\
                     * (   self.Imrholsrhodsq2sq(1,1,2,2,1)
                         + self.me/self.vev * self.q1(1) * self.Imrhodsq2(2,2,1)
                         + self.msmt/self.vev * self.q1(1) * self.Imrholsq2(1,1,1))
                     + self.vev**3/self.Mh2**2/self.msmt\
                     * np.log(self.xzh2)/(self.xzh2-1)\
                     * (   self.Imrholsrhodsq2sq(1,1,2,2,2)
                         + self.me/self.vev * self.q1(2) * self.Imrhodsq2(2,2,2)
                         + self.msmt/self.vev * self.q1(2) * self.Imrholsq2(1,1,2))
                     + self.vev**3/self.Mh3**2/self.msmt\
                     * np.log(self.xzh3)/(self.xzh3-1)\
                     * (   self.Imrholsrhodsq2sq(1,1,2,2,3)
                         + self.me/self.vev * self.q1(3) * self.Imrhodsq2(2,2,3)
                         + self.msmt/self.vev * self.q1(3) * self.Imrholsq2(1,1,3)) )

        C2ec_Hp = self.alphaQED/16/np.pi/self.sw**2\
                    * self.vev**3/self.MHp**2/self.mc\
                    * self.Imrholrhous(1,1,2,2)\
                    * np.log(self.xwH)/(1 - self.xwH)

        C2ec_h = - self.alphaQED/16/np.pi * self.vZu * self.vZe\
                 * (   self.vev**3/self.Mh1**2/self.mc\
                     * np.log(self.xzh1)/(self.xzh1-1)\
                     * (   self.Imrholsrhou(1,1,2,2)*self.absq2(1)**2
                         - self.me/self.vev * self.q1(1) * self.Imrhousq2(2,2,1)
                         + self.mc/self.vev * self.q1(1) * self.Imrholsq2(1,1,1))
                     + self.vev**3/self.Mh2**2/self.mc\
                     * np.log(self.xzh2)/(self.xzh2-1)\
                     * (   self.Imrholsrhou(1,1,2,2)*self.absq2(2)**2
                         - self.me/self.vev * self.q1(2) * self.Imrhousq2(2,2,2)
                         + self.mc/self.vev * self.q1(2) * self.Imrholsq2(1,1,2))
                     + self.vev**3/self.Mh3**2/self.mc\
                     * np.log(self.xzh3)/(self.xzh3-1)\
                     * (   self.Imrholsrhou(1,1,2,2)*self.absq2(3)**2
                         - self.me/self.vev * self.q1(3) * self.Imrhousq2(2,2,3)
                         + self.mc/self.vev * self.q1(3) * self.Imrholsq2(1,1,3)) )

        C2eb_h = - self.alphaQED/16/np.pi * self.vZd * self.vZe\
                 * (   self.vev**3/self.Mh1**2/self.mb\
                     * np.log(self.xzh1)/(self.xzh1-1)\
                     * (   self.Imrholsrhodsq2sq(1,1,3,3,1)
                         + self.me/self.vev * self.q1(1) * self.Imrhodsq2(3,3,1)
                         + self.mb/self.vev * self.q1(1) * self.Imrholsq2(1,1,1))
                     + self.vev**3/self.Mh2**2/self.mb\
                     * np.log(self.xzh2)/(self.xzh2-1)\
                     * (   self.Imrholsrhodsq2sq(1,1,3,3,2)
                         + self.me/self.vev * self.q1(2) * self.Imrhodsq2(3,3,2)
                         + self.mb/self.vev * self.q1(2) * self.Imrholsq2(1,1,2))
                     + self.vev**3/self.Mh3**2/self.mb\
                     * np.log(self.xzh3)/(self.xzh3-1)\
                     * (   self.Imrholsrhodsq2sq(1,1,3,3,3)
                         + self.me/self.vev * self.q1(3) * self.Imrhodsq2(3,3,3)
                         + self.mb/self.vev * self.q1(3) * self.Imrholsq2(1,1,3)) )



        #----------------------------------#
        # Wilson coefficients at mu = mtop #
        #----------------------------------#

        # Unit CKM

        wc_mt = {}

        wc_mt['C1u'] =   self.vev**2/self.Mh1**2\
                         * (self.mumt/self.vev*self.q1(1) + self.Rerhousq2(1,1,1))\
                           *self.Imrhousq2(1,1,1)\
                       + self.vev**2/self.Mh2**2\
                         * (self.mumt/self.vev*self.q1(2) + self.Rerhousq2(1,1,2))\
                           *self.Imrhousq2(1,1,2)\
                       + self.vev**2/self.Mh3**2\
                         * (self.mumt/self.vev*self.q1(3) + self.Rerhousq2(1,1,3))\
                           *self.Imrhousq2(1,1,3)
        wc_mt['C2u'] = 0.
        wc_mt['C3u'] = - self.alphas_at_mt/4/np.pi * self.mt/self.mumt * self.vev**2\
                    * (   1/self.Mh1**2 * g1(self.xth1) * self.Imrhousrhousq2sq(3,1,1,3,1)\
                        + 1/self.Mh2**2 * g1(self.xth2) * self.Imrhousrhousq2sq(3,1,1,3,2)\
                        + 1/self.Mh3**2 * g1(self.xth3) * self.Imrhousrhousq2sq(3,1,1,3,3))\
                    + C3u_2loop_th + C3u_tH + C3u_cH + C3u_2loop_hZ + C3u_2loop_kin\
                    + C3u_2loop_HA + C3u_2loop_HZ + C3u_2loop_HW
        wc_mt['C4u'] = - self.alphas_at_mt/4/np.pi * self.mt/self.mumt * self.vev**2\
                    * (   1/self.Mh1**2 * g1(self.xth1) * self.Imrhousrhousq2sq(3,1,1,3,1)\
                        + 1/self.Mh2**2 * g1(self.xth2) * self.Imrhousrhousq2sq(3,1,1,3,2)\
                        + 1/self.Mh3**2 * g1(self.xth3) * self.Imrhousrhousq2sq(3,1,1,3,3))\
                    + C4u_2loop_th + C4u_2loop_kin

        wc_mt['C1d'] = - self.vev**2/self.Mh1**2\
                         * (self.mdmt/self.vev*self.q1(1) + self.Rerhodsq2(1,1,1))\
                           *self.Imrhodsq2(1,1,1)\
                       - self.vev**2/self.Mh2**2\
                         * (self.mdmt/self.vev*self.q1(2) + self.Rerhodsq2(1,1,2))\
                           *self.Imrhodsq2(1,1,2)\
                       - self.vev**2/self.Mh3**2\
                         * (self.mdmt/self.vev*self.q1(3) + self.Rerhodsq2(1,1,3))\
                           *self.Imrhodsq2(1,1,3)
        wc_mt['C2d'] = 0.
        wc_mt['C3d'] = -   self.alphas_at_mt/4/np.pi * self.mt/self.mdmt\
                         * self.vev**2/self.MHp**2 * (4*g1(self.xtH) + 3*g2(self.xtH))\
                         * self.Imrhousrhod(1,3,1,3)\
                       + C3d_2loop_th + C3d_2loop_tHp + C3d_2loop_lHp\
                       + C3d_2loop_hZ + C3d_2loop_kin\
                       + C3d_2loop_HA + C3d_2loop_HZ + C3d_2loop_HW
        wc_mt['C4d'] = self.alphas_at_mt/2/np.pi * self.mt/self.mdmt\
                       * self.vev**2/self.MHp**2 * g1(self.xtH) * self.Imrhousrhod(1,3,1,3)\
                       + C4d_2loop_th + C4d_2loop_kin

        wc_mt['C1s'] = - self.vev**2/self.Mh1**2\
                         * (self.msmt/self.vev*self.q1(1) + self.Rerhodsq2(2,2,1))\
                           *self.Imrhodsq2(2,2,1)\
                       - self.vev**2/self.Mh2**2\
                         * (self.msmt/self.vev*self.q1(2) + self.Rerhodsq2(2,2,2))\
                           *self.Imrhodsq2(2,2,2)\
                       - self.vev**2/self.Mh3**2\
                         * (self.msmt/self.vev*self.q1(3) + self.Rerhodsq2(2,2,3))\
                           *self.Imrhodsq2(2,2,3)
        wc_mt['C2s'] = 0.
        wc_mt['C3s'] = - self.alphas_at_mt/4/np.pi * self.mt/self.msmt\
                         * self.vev**2/self.MHp**2 * (4*g1(self.xtH) + 3*g2(self.xtH))\
                         * self.Imrhousrhod(2,3,2,3)\
                       + C3s_2loop_th + C3s_2loop_tHp + C3s_2loop_lHp\
                       + C3s_2loop_hZ + C3s_2loop_kin\
                       + C3s_2loop_HA + C3s_2loop_HZ + C3s_2loop_HW
        wc_mt['C4s'] = self.alphas_at_mt/2/np.pi * self.mt/self.msmt\
                       * self.vev**2/self.MHp**2 * g1(self.xtH) * self.Imrhousrhod(2,3,2,3)\
                       + C4s_2loop_th + C4s_2loop_kin

        wc_mt['C1c'] =   self.vev**2/self.Mh1**2\
                         * (self.mc/self.vev*self.q1(1) + self.Rerhousq2(2,2,1))\
                           *self.Imrhousq2(2,2,1)\
                       + self.vev**2/self.Mh2**2\
                         * (self.mc/self.vev*self.q1(2) + self.Rerhousq2(2,2,2))\
                           *self.Imrhousq2(2,2,2)\
                       + self.vev**2/self.Mh3**2\
                         * (self.mc/self.vev*self.q1(3) + self.Rerhousq2(2,2,3))\
                           *self.Imrhousq2(2,2,3)
        wc_mt['C2c'] = 0.
        wc_mt['C3c'] = 0.
        wc_mt['C4c'] = - self.alphas_at_mt/4/np.pi * self.mt/self.mc * self.vev**2\
                    * (   1/self.Mh1**2 * g1(self.xth1) * self.Imrhousrhousq2sq(3,2,2,3,1)\
                        + 1/self.Mh2**2 * g1(self.xth2) * self.Imrhousrhousq2sq(3,2,2,3,2)\
                        + 1/self.Mh3**2 * g1(self.xth3) * self.Imrhousrhousq2sq(3,2,2,3,3))\
                    + C4c_2loop_th + C4c_2loop_kin

        wc_mt['C1b'] = - self.vev**2/self.Mh1**2\
                         * (self.mb/self.vev*self.q1(1) + self.Rerhodsq2(3,3,1))\
                           *self.Imrhodsq2(3,3,1)\
                       - self.vev**2/self.Mh2**2\
                         * (self.mb/self.vev*self.q1(2) + self.Rerhodsq2(3,3,2))\
                           *self.Imrhodsq2(3,3,2)\
                       - self.vev**2/self.Mh3**2\
                         * (self.mb/self.vev*self.q1(3) + self.Rerhodsq2(3,3,3))\
                           *self.Imrhodsq2(3,3,3)
        wc_mt['C2b'] = 0.
        wc_mt['C3b'] = 0.
        wc_mt['C4b'] = self.alphas_at_mt/2/np.pi * self.mt/self.mb\
                       * self.vev**2/self.MHp**2 * g1(self.xtH) * self.Imrhousrhod(3,3,3,3)\
                       + C4b_2loop_th + C4b_2loop_kin

        wc_mt['Cwbo'] = Cwbo_2loop

        wc_mt['C1ud'] = - (  self.vev**2/self.Mh1**2\
                             * (self.mumt/self.vev*self.q1(1) + self.Rerhousq2(1,1,1))\
                               *self.Imrhodsq2(1,1,1)\
                           + self.vev**2/self.Mh2**2\
                             * (self.mumt/self.vev*self.q1(2) + self.Rerhousq2(1,1,2))\
                               *self.Imrhodsq2(1,1,2)\
                           + self.vev**2/self.Mh3**2\
                             * (self.mumt/self.vev*self.q1(3) + self.Rerhousq2(1,1,3))\
                               *self.Imrhodsq2(1,1,3))\
                        - self.vev**2/6/self.MHp**2 * self.Imrhodsrhou(1,1,1,1)
        wc_mt['C2ud'] = - self.vev**2/self.MHp**2 * self.Imrhodsrhou(1,1,1,1)
        wc_mt['C1du'] = (  self.vev**2/self.Mh1**2\
                           * (self.mdmt/self.vev*self.q1(1) + self.Rerhodsq2(1,1,1))\
                             *self.Imrhousq2(1,1,1)\
                         + self.vev**2/self.Mh2**2\
                           * (self.mdmt/self.vev*self.q1(2) + self.Rerhodsq2(1,1,2))\
                             *self.Imrhousq2(1,1,2)\
                         + self.vev**2/self.Mh3**2\
                           * (self.mdmt/self.vev*self.q1(3) + self.Rerhodsq2(1,1,3))\
                             *self.Imrhousq2(1,1,3))\
                        - self.vev**2/6/self.MHp**2 * self.Imrhodsrhou(1,1,1,1)
        wc_mt['C2du'] = wc_mt['C2ud']
        wc_mt['C3ud'] = wc_mt['C2ud']/12 + C3ud_h + C3ud_Hp
        wc_mt['C4ud'] = wc_mt['C2ud']/2

        wc_mt['C1us'] = - (  self.vev**2/self.Mh1**2\
                             * (self.mumt/self.vev*self.q1(1) + self.Rerhousq2(1,1,1))\
                               *self.Imrhodsq2(2,2,1)\
                           + self.vev**2/self.Mh2**2\
                             * (self.mumt/self.vev*self.q1(2) + self.Rerhousq2(1,1,2))\
                               *self.Imrhodsq2(2,2,2)\
                           + self.vev**2/self.Mh3**2\
                             * (self.mumt/self.vev*self.q1(3) + self.Rerhousq2(1,1,3))\
                               *self.Imrhodsq2(2,2,3))\
                        - self.vev**2/6/self.MHp**2 * self.Imrhodsrhou(2,1,2,1)
        wc_mt['C2us'] = - self.vev**2/self.MHp**2 * self.Imrhodsrhou(2,1,2,1)
        wc_mt['C1su'] = (  self.vev**2/self.Mh1**2\
                           * (self.msmt/self.vev*self.q1(1) + self.Rerhodsq2(2,2,1))\
                             *self.Imrhousq2(1,1,1)\
                         + self.vev**2/self.Mh2**2\
                           * (self.msmt/self.vev*self.q1(2) + self.Rerhodsq2(2,2,2))\
                             *self.Imrhousq2(1,1,2)\
                         + self.vev**2/self.Mh3**2\
                           * (self.msmt/self.vev*self.q1(3) + self.Rerhodsq2(2,2,3))\
                             *self.Imrhousq2(1,1,3))\
                        - self.vev**2/6/self.MHp**2 * self.Imrhodsrhou(2,1,2,1)
        wc_mt['C2su'] = wc_mt['C2us']
        wc_mt['C3us'] = wc_mt['C2us']/12 + C3us_h + C3us_Hp
        wc_mt['C4us'] = wc_mt['C2us']/2

        wc_mt['C1ds'] = - (  self.vev**2/self.Mh1**2\
                             * (( self.mdmt/self.vev*self.q1(1) + self.Rerhodsq2(1,1,1))\
                                  *self.Imrhodsq2(2,2,1)\
                                 + self.Imrhodsrhodsq2sq(1,2,2,1,1)/12)\
                           + self.vev**2/self.Mh2**2\
                             * ((self.mdmt/self.vev*self.q1(2) + self.Rerhodsq2(1,1,2))
                                 *self.Imrhodsq2(2,2,2)\
                                + self.Imrhodsrhodsq2sq(1,2,2,1,2)/12)\
                           + self.vev**2/self.Mh3**2\
                             * ((self.mdmt/self.vev*self.q1(3) + self.Rerhodsq2(1,1,3))\
                                 *self.Imrhodsq2(2,2,3)\
                                + self.Imrhodsrhodsq2sq(1,2,2,1,3)/12))
        wc_mt['C2ds'] =   self.vev**2/2/self.Mh1**2 * self.Imrhodsrhodsq2sq(1,2,2,1,1)\
                        + self.vev**2/2/self.Mh2**2 * self.Imrhodsrhodsq2sq(1,2,2,1,2)\
                        + self.vev**2/2/self.Mh3**2 * self.Imrhodsrhodsq2sq(1,2,2,1,3)
        wc_mt['C1sd'] = - (  self.vev**2/self.Mh1**2\
                             * ((self.msmt/self.vev*self.q1(1) + self.Rerhodsq2(2,2,1))
                                 *self.Imrhodsq2(1,1,1)\
                                + self.Imrhodsrhodsq2sq(2,1,1,2,1)/12)\
                           + self.vev**2/self.Mh2**2\
                             * ((self.msmt/self.vev*self.q1(2) + self.Rerhodsq2(2,2,2))\
                                 *self.Imrhodsq2(1,1,2)\
                                + self.Imrhodsrhodsq2sq(2,1,1,2,2)/12)\
                           + self.vev**2/self.Mh3**2\
                             * ((self.msmt/self.vev*self.q1(3) + self.Rerhodsq2(2,2,3))\
                                 *self.Imrhodsq2(1,1,3)\
                                + self.Imrhodsrhodsq2sq(2,1,1,2,3)/12))
        wc_mt['C2sd'] = wc_mt['C2ds']
        wc_mt['C3ds'] = wc_mt['C2ds']/12 + C3ds_h
        wc_mt['C4ds'] = wc_mt['C2ds']/2

        wc_mt['C1uc'] =    self.vev**2/self.Mh1**2\
                           * ((self.mumt/self.vev*self.q1(1) + self.Rerhousq2(1,1,1))\
                               *self.Imrhousq2(2,2,1)\
                             + self.Imrhousrhousq2sq(1,2,2,1,1)/12)\
                         + self.vev**2/self.Mh2**2\
                           * ((self.mumt/self.vev*self.q1(2) + self.Rerhousq2(1,1,2))\
                               *self.Imrhousq2(2,2,2)\
                             + self.Imrhousrhousq2sq(1,2,2,1,2)/12)\
                         + self.vev**2/self.Mh3**2\
                           * ((self.mumt/self.vev*self.q1(3) + self.Rerhousq2(1,1,3))\
                               *self.Imrhousq2(2,2,3)\
                             + self.Imrhousrhousq2sq(1,2,2,1,3)/12)
        wc_mt['C2uc'] = - self.vev**2/2/self.Mh1**2 * self.Imrhousrhousq2sq(1,2,2,1,1)\
                        - self.vev**2/2/self.Mh2**2 * self.Imrhousrhousq2sq(1,2,2,1,2)\
                        - self.vev**2/2/self.Mh3**2 * self.Imrhousrhousq2sq(1,2,2,1,3)
        wc_mt['C1cu'] =    self.vev**2/self.Mh1**2\
                           * ((self.mc/self.vev*self.q1(1) + self.Rerhousq2(2,2,1))\
                               *self.Imrhousq2(1,1,1)\
                             + self.Imrhousrhousq2sq(2,1,1,2,1)/12)\
                         + self.vev**2/self.Mh2**2\
                           * ((self.mc/self.vev*self.q1(2) + self.Rerhousq2(2,2,2))\
                               *self.Imrhousq2(1,1,2)\
                             + self.Imrhousrhousq2sq(2,1,1,2,2)/12)\
                         + self.vev**2/self.Mh3**2\
                           * ((self.mc/self.vev*self.q1(3) + self.Rerhousq2(2,2,3))\
                               *self.Imrhousq2(1,1,3)\
                             + self.Imrhousrhousq2sq(2,1,1,2,3)/12)
        wc_mt['C2cu'] = wc_mt['C2uc']
        wc_mt['C3uc'] = wc_mt['C2uc']/12 + C3uc_h
        wc_mt['C4uc'] = wc_mt['C2uc']/2

        wc_mt['C1dc'] = (  self.vev**2/self.Mh1**2\
                           * (self.mdmt/self.vev*self.q1(1) + self.Rerhodsq2(1,1,1))\
                              *self.Imrhousq2(2,2,1)\
                         + self.vev**2/self.Mh2**2\
                           * (self.mdmt/self.vev*self.q1(2) + self.Rerhodsq2(1,1,2))\
                              *self.Imrhousq2(2,2,2)\
                         + self.vev**2/self.Mh3**2\
                           * (self.mdmt/self.vev*self.q1(3) + self.Rerhodsq2(1,1,3))\
                             *self.Imrhousq2(2,2,3))\
                        - self.vev**2/6/self.MHp**2 * self.Imrhodsrhou(1,2,1,2)
        wc_mt['C2dc'] = - self.vev**2/self.MHp**2 * self.Imrhodsrhou(1,2,1,2)
        wc_mt['C1cd'] = - (  self.vev**2/self.Mh1**2\
                             * (self.mc/self.vev*self.q1(1) + self.Rerhousq2(2,2,1))\
                                *self.Imrhodsq2(1,1,1)\
                           + self.vev**2/self.Mh2**2\
                             * (self.mc/self.vev*self.q1(2) + self.Rerhousq2(2,2,2))\
                                *self.Imrhodsq2(1,1,2)\
                           + self.vev**2/self.Mh3**2\
                             * (self.mc/self.vev*self.q1(3) + self.Rerhousq2(2,2,3))\
                               *self.Imrhodsq2(1,1,3))\
                        - self.vev**2/6/self.MHp**2 * self.Imrhodsrhou(1,2,1,2)
        wc_mt['C2cd'] = wc_mt['C2dc']
        wc_mt['C3dc'] = wc_mt['C2dc']/12 + C3cd_h + C3cd_Hp
        wc_mt['C4dc'] = wc_mt['C2dc']/2

        wc_mt['C1sc'] = (  self.vev**2/self.Mh1**2\
                           * (self.msmt/self.vev*self.q1(1) + self.Rerhodsq2(2,2,1))\
                              *self.Imrhousq2(2,2,1)\
                         + self.vev**2/self.Mh2**2\
                           * (self.msmt/self.vev*self.q1(2) + self.Rerhodsq2(2,2,2))\
                              *self.Imrhousq2(2,2,2)\
                         + self.vev**2/self.Mh3**2\
                           * (self.msmt/self.vev*self.q1(3) + self.Rerhodsq2(2,2,3))\
                              *self.Imrhousq2(2,2,3))\
                        - self.vev**2/6/self.MHp**2 * self.Imrhodsrhou(2,2,2,2)
        wc_mt['C2sc'] = - self.vev**2/self.MHp**2 * self.Imrhodsrhou(2,2,2,2)
        wc_mt['C1cs'] = - (  self.vev**2/self.Mh1**2\
                             * (self.mc/self.vev*self.q1(1) + self.Rerhousq2(2,2,1))\
                                *self.Imrhodsq2(2,2,1)\
                           + self.vev**2/self.Mh2**2\
                             * (self.mc/self.vev*self.q1(2) + self.Rerhousq2(2,2,2))\
                                *self.Imrhodsq2(2,2,2)\
                           + self.vev**2/self.Mh3**2\
                             * (self.mc/self.vev*self.q1(3) + self.Rerhousq2(2,2,3))\
                                *self.Imrhodsq2(2,2,3))\
                        - self.vev**2/6/self.MHp**2 * self.Imrhodsrhou(2,2,2,2)
        wc_mt['C2cs'] = wc_mt['C2sc']
        wc_mt['C3sc'] = wc_mt['C2sc']/12 + C3cs_h + C3cs_Hp
        wc_mt['C4sc'] = wc_mt['C2sc']/2

        wc_mt['C1ub'] = - (  self.vev**2/self.Mh1**2\
                             * (self.mumt/self.vev*self.q1(1) + self.Rerhousq2(1,1,1))
                                *self.Imrhodsq2(3,3,1)\
                           + self.vev**2/self.Mh2**2\
                             * (self.mumt/self.vev*self.q1(2) + self.Rerhousq2(1,1,2))\
                                *self.Imrhodsq2(3,3,2)\
                           + self.vev**2/self.Mh3**2\
                             * (self.mumt/self.vev*self.q1(3) + self.Rerhousq2(1,1,3))\
                                *self.Imrhodsq2(3,3,3))\
                        - self.vev**2/6/self.MHp**2 * self.Imrhodsrhou(3,1,3,1)
        wc_mt['C2ub'] = - self.vev**2/self.MHp**2 * self.Imrhodsrhou(3,1,3,1)
        wc_mt['C1bu'] = (  self.vev**2/self.Mh1**2\
                           * (self.mb/self.vev*self.q1(1) + self.Rerhodsq2(3,3,1))\
                              *self.Imrhousq2(1,1,1)\
                         + self.vev**2/self.Mh2**2\
                           * (self.mb/self.vev*self.q1(2) + self.Rerhodsq2(3,3,2))\
                              *self.Imrhousq2(1,1,2)\
                         + self.vev**2/self.Mh3**2\
                           * (self.mb/self.vev*self.q1(3) + self.Rerhodsq2(3,3,3))\
                              *self.Imrhousq2(1,1,3))\
                        - self.vev**2/6/self.MHp**2 * self.Imrhodsrhou(3,1,3,1)
        wc_mt['C2bu'] = wc_mt['C2ub']
        wc_mt['C3ub'] = wc_mt['C2ub']/12 + C3ub_h + C3ub_Hp
        wc_mt['C4ub'] = wc_mt['C2ub']/2

        wc_mt['C1db'] = - (  self.vev**2/self.Mh1**2\
                             * ((self.mdmt/self.vev*self.q1(1) + self.Rerhodsq2(1,1,1))\
                                 *self.Imrhodsq2(3,3,1)\
                               + self.Imrhodsrhodsq2sq(1,3,3,1,1)/12)\
                           + self.vev**2/self.Mh2**2\
                             * ((self.mdmt/self.vev*self.q1(2) + self.Rerhodsq2(1,1,2))\
                                 *self.Imrhodsq2(3,3,2)\
                               + self.Imrhodsrhodsq2sq(1,3,3,1,2)/12)\
                           + self.vev**2/self.Mh3**2\
                             * ((self.mdmt/self.vev*self.q1(3) + self.Rerhodsq2(1,1,3))\
                                 *self.Imrhodsq2(3,3,3)\
                        + self.Imrhodsrhodsq2sq(1,3,3,1,3)/12))
        wc_mt['C2db'] =   self.vev**2/2/self.Mh1**2 * self.Imrhodsrhodsq2sq(1,3,3,1,1)\
                        + self.vev**2/2/self.Mh2**2 * self.Imrhodsrhodsq2sq(1,3,3,1,2)\
                        + self.vev**2/2/self.Mh3**2 * self.Imrhodsrhodsq2sq(1,3,3,1,3)
        wc_mt['C1bd'] = - (  self.vev**2/self.Mh1**2\
                             * ((self.mb/self.vev*self.q1(1) + self.Rerhodsq2(3,3,1))\
                                 *self.Imrhodsq2(1,1,1)\
                               + self.Imrhodsrhodsq2sq(3,1,1,3,1)/12)\
                           + self.vev**2/self.Mh2**2\
                             * ((self.mb/self.vev*self.q1(2) + self.Rerhodsq2(3,3,2))\
                                 *self.Imrhodsq2(1,1,2)\
                               + self.Imrhodsrhodsq2sq(3,1,1,3,2)/12)\
                           + self.vev**2/self.Mh3**2\
                             * ((self.mb/self.vev*self.q1(3) + self.Rerhodsq2(3,3,3))\
                                 *self.Imrhodsq2(1,1,3)\
                               + self.Imrhodsrhodsq2sq(3,1,1,3,3)/12))
        wc_mt['C2bd'] = wc_mt['C2db']
        wc_mt['C3db'] = wc_mt['C2db']/12 + C3db_h
        wc_mt['C4db'] = wc_mt['C2db']/2

        wc_mt['C1sb'] = - (  self.vev**2/self.Mh1**2\
                             * ((self.msmt/self.vev*self.q1(1) + self.Rerhodsq2(2,2,1))\
                                 *self.Imrhodsq2(3,3,1)\
                               + self.Imrhodsrhodsq2sq(2,3,3,2,1)/12)\
                           + self.vev**2/self.Mh2**2\
                             * ((self.msmt/self.vev*self.q1(2) + self.Rerhodsq2(2,2,2))\
                                 *self.Imrhodsq2(3,3,2)\
                               + self.Imrhodsrhodsq2sq(2,3,3,2,2)/12)\
                           + self.vev**2/self.Mh3**2\
                             * ((self.msmt/self.vev*self.q1(3) + self.Rerhodsq2(2,2,3))\
                                 *self.Imrhodsq2(3,3,3)\
                               + self.Imrhodsrhodsq2sq(2,3,3,2,3)/12))
        wc_mt['C2sb'] =   self.vev**2/2/self.Mh1**2 * self.Imrhodsrhodsq2sq(2,3,3,2,1)\
                        + self.vev**2/2/self.Mh2**2 * self.Imrhodsrhodsq2sq(2,3,3,2,2)\
                        + self.vev**2/2/self.Mh3**2 * self.Imrhodsrhodsq2sq(2,3,3,2,3)
        wc_mt['C1bs'] = - (  self.vev**2/self.Mh1**2\
                             * ((self.mb/self.vev*self.q1(1) + self.Rerhodsq2(3,3,1))\
                                 *self.Imrhodsq2(2,2,1)\
                               + self.Imrhodsrhodsq2sq(3,2,2,3,1)/12)\
                           + self.vev**2/self.Mh2**2\
                             * ((self.mb/self.vev*self.q1(2) + self.Rerhodsq2(3,3,2))\
                                 *self.Imrhodsq2(2,2,2)\
                               + self.Imrhodsrhodsq2sq(3,2,2,3,2)/12)\
                           + self.vev**2/self.Mh3**2\
                             * ((self.mb/self.vev*self.q1(3) + self.Rerhodsq2(3,3,3))\
                                 *self.Imrhodsq2(2,2,3)\
                               + self.Imrhodsrhodsq2sq(3,2,2,3,3)/12))
        wc_mt['C2bs'] = wc_mt['C2sb']
        wc_mt['C3sb'] = wc_mt['C2sb']/12 + C3sb_h
        wc_mt['C4sb'] = wc_mt['C2sb']/2

        wc_mt['C1cb'] = - (  self.vev**2/self.Mh1**2\
                             * (self.mc/self.vev*self.q1(1) + self.Rerhousq2(2,2,1))\
                                *self.Imrhodsq2(3,3,1)\
                           + self.vev**2/self.Mh2**2\
                             * (self.mc/self.vev*self.q1(2) + self.Rerhousq2(2,2,2))\
                                *self.Imrhodsq2(3,3,2)\
                           + self.vev**2/self.Mh3**2\
                             * (self.mc/self.vev*self.q1(3) + self.Rerhousq2(2,2,3))\
                                *self.Imrhodsq2(3,3,3))\
                        - self.vev**2/6/self.MHp**2 * self.Imrhodsrhou(3,2,3,2)
        wc_mt['C2cb'] = - self.vev**2/self.MHp**2 * self.Imrhodsrhou(3,2,3,2)
        wc_mt['C1bc'] = (  self.vev**2/self.Mh1**2\
                           * (self.mb/self.vev*self.q1(1) + self.Rerhodsq2(3,3,1))\
                              *self.Imrhousq2(2,2,1)\
                         + self.vev**2/self.Mh2**2\
                           * (self.mb/self.vev*self.q1(2) + self.Rerhodsq2(3,3,2))\
                              *self.Imrhousq2(2,2,2)\
                         + self.vev**2/self.Mh3**2\
                           * (self.mb/self.vev*self.q1(3) + self.Rerhodsq2(3,3,3))\
                              *self.Imrhousq2(2,2,3))\
                        - self.vev**2/6/self.MHp**2 * self.Imrhodsrhou(3,2,3,2)
        wc_mt['C2bc'] = wc_mt['C2cb']
        wc_mt['C3cb'] = wc_mt['C2cb']/12 + C3cb_h + C3cb_Hp
        wc_mt['C4cb'] = wc_mt['C2cb']/2


        wc_mt['C1eu'] =   (   self.vev**2/self.Mh1**2 * self.me/self.mumt * self.q1(1)\
                            + self.vev**3/self.Mh1**2/self.mumt * self.Rerholsq2(1,1,1))\
                          * self.Imrhousq2(1,1,1)\
                        + (   self.vev**2/self.Mh2**2 * self.me/self.mumt * self.q1(2)\
                            + self.vev**3/self.Mh2**2/self.mumt * self.Rerholsq2(1,1,2))\
                          * self.Imrhousq2(1,1,2)\
                        + (   self.vev**2/self.Mh3**2 * self.me/self.mumt * self.q1(3)\
                            + self.vev**3/self.Mh3**2/self.mumt * self.Rerholsq2(1,1,3))\
                          * self.Imrhousq2(1,1,3)
        wc_mt['C1ue'] = - (   self.vev**2/self.Mh1**2 * self.q1(1)\
                            + self.vev**3/self.Mh1**2/self.mumt * self.Rerhousq2(1,1,1))\
                          * self.Imrholsq2(1,1,1)\
                        - (   self.vev**2/self.Mh2**2 * self.q1(2)\
                            + self.vev**3/self.Mh2**2/self.mumt * self.Rerhousq2(1,1,2))\
                          * self.Imrholsq2(1,1,2)\
                        - (   self.vev**2/self.Mh3**2 * self.q1(3)\
                            + self.vev**3/self.Mh3**2/self.mumt * self.Rerhousq2(1,1,3))\
                          * self.Imrholsq2(1,1,3)
        wc_mt['C2eu'] = C2eu_h + C2eu_Hp

        wc_mt['C1ed'] = - (   self.vev**2/self.Mh1**2 * self.me/self.mdmt * self.q1(1)\
                            + self.vev**3/self.Mh1**2/self.mdmt * self.Rerholsq2(1,1,1))\
                          * self.Imrhodsq2(1,1,1)\
                        - (   self.vev**2/self.Mh2**2 * self.me/self.mdmt * self.q1(2)\
                            + self.vev**3/self.Mh2**2/self.mdmt * self.Rerholsq2(1,1,2))\
                          * self.Imrhodsq2(1,1,2)\
                        - (   self.vev**2/self.Mh3**2 * self.me/self.mdmt * self.q1(3)\
                            + self.vev**3/self.Mh3**2/self.mdmt * self.Rerholsq2(1,1,3))\
                          * self.Imrhodsq2(1,1,3)
        wc_mt['C1de'] = - (   self.vev**2/self.Mh1**2 * self.q1(1)\
                            + self.vev**3/self.Mh1**2/self.mdmt * self.Rerhodsq2(1,1,1))\
                          * self.Imrholsq2(1,1,1)\
                        - (   self.vev**2/self.Mh2**2 * self.q1(2)\
                            + self.vev**3/self.Mh2**2/self.mdmt * self.Rerhodsq2(1,1,2))\
                          * self.Imrholsq2(1,1,2)\
                        - (   self.vev**2/self.Mh3**2 * self.q1(3)\
                            + self.vev**3/self.Mh3**2/self.mdmt * self.Rerhodsq2(1,1,3))\
                          * self.Imrholsq2(1,1,3)
        wc_mt['C2ed'] = C2ed_h

        wc_mt['C1es'] = - (   self.vev**2/self.Mh1**2 * self.me/self.msmt * self.q1(1)\
                            + self.vev**3/self.Mh1**2/self.msmt * self.Rerholsq2(1,1,1))\
                          * self.Imrhodsq2(2,2,1)\
                        - (   self.vev**2/self.Mh2**2 * self.me/self.msmt * self.q1(2)\
                            + self.vev**3/self.Mh2**2/self.msmt * self.Rerholsq2(1,1,2))\
                          * self.Imrhodsq2(2,2,2)\
                        - (   self.vev**2/self.Mh3**2 * self.me/self.msmt * self.q1(3)\
                            + self.vev**3/self.Mh3**2/self.msmt * self.Rerholsq2(1,1,3))\
                          * self.Imrhodsq2(2,2,3)
        wc_mt['C1se'] = - (   self.vev**2/self.Mh1**2 * self.q1(1)\
                            + self.vev**3/self.Mh1**2/self.msmt * self.Rerhodsq2(2,2,1))\
                          * self.Imrholsq2(1,1,1)\
                        - (   self.vev**2/self.Mh2**2 * self.q1(2)\
                            + self.vev**3/self.Mh2**2/self.msmt * self.Rerhodsq2(2,2,2))\
                          * self.Imrholsq2(1,1,2)\
                        - (   self.vev**2/self.Mh3**2 * self.q1(3)\
                            + self.vev**3/self.Mh3**2/self.msmt * self.Rerhodsq2(2,2,3))\
                          * self.Imrholsq2(1,1,3)
        wc_mt['C2es'] = C2es_h

        wc_mt['C1ec'] =   (   self.vev**2/self.Mh1**2 * self.me/self.mc * self.q1(1)\
                            + self.vev**3/self.Mh1**2/self.mc * self.Rerholsq2(1,1,1))\
                          * self.Imrhousq2(2,2,1)\
                        + (   self.vev**2/self.Mh2**2 * self.me/self.mc * self.q1(2)\
                            + self.vev**3/self.Mh2**2/self.mc * self.Rerholsq2(1,1,2))\
                          * self.Imrhousq2(2,2,2)\
                        + (   self.vev**2/self.Mh3**2 * self.me/self.mc * self.q1(3)\
                            + self.vev**3/self.Mh3**2/self.mc * self.Rerholsq2(1,1,3))\
                          * self.Imrhousq2(2,2,3)
        wc_mt['C1ce'] = - (   self.vev**2/self.Mh1**2 * self.q1(1)\
                            + self.vev**3/self.Mh1**2/self.mc * self.Rerhousq2(2,2,1))\
                          * self.Imrholsq2(1,1,1)\
                        - (   self.vev**2/self.Mh2**2 * self.q1(2)\
                            + self.vev**3/self.Mh2**2/self.mc * self.Rerhousq2(2,2,2))\
                          * self.Imrholsq2(1,1,2)\
                        - (   self.vev**2/self.Mh3**2 * self.q1(3)\
                            + self.vev**3/self.Mh3**2/self.mc * self.Rerhousq2(2,2,3))\
                          * self.Imrholsq2(1,1,3)
        wc_mt['C2ec'] = C2ec_h + C2ec_Hp


        wc_mt['C1eb'] = - (   self.vev**2/self.Mh1**2 * self.me/self.mb * self.q1(1)\
                            + self.vev**3/self.Mh1**2/self.mb * self.Rerholsq2(1,1,1))\
                          * self.Imrhodsq2(3,3,1)\
                        - (   self.vev**2/self.Mh2**2 * self.me/self.mb * self.q1(2)\
                            + self.vev**3/self.Mh2**2/self.mb * self.Rerholsq2(1,1,2))\
                          * self.Imrhodsq2(3,3,2)\
                        - (   self.vev**2/self.Mh3**2 * self.me/self.mb * self.q1(3)\
                            + self.vev**3/self.Mh3**2/self.mb * self.Rerholsq2(1,1,3))\
                          * self.Imrhodsq2(3,3,3)
        wc_mt['C1be'] = - (   self.vev**2/self.Mh1**2 * self.q1(1)\
                            + self.vev**3/self.Mh1**2/self.mb * self.Rerhodsq2(3,3,1))\
                          * self.Imrholsq2(1,1,1)\
                        - (   self.vev**2/self.Mh2**2 * self.q1(2)\
                            + self.vev**3/self.Mh2**2/self.mb * self.Rerhodsq2(3,3,2))\
                          * self.Imrholsq2(1,1,2)\
                        - (   self.vev**2/self.Mh3**2 * self.q1(3)\
                            + self.vev**3/self.Mh3**2/self.mb * self.Rerhodsq2(3,3,3))\
                          * self.Imrholsq2(1,1,3)
        wc_mt['C2eb'] = C2eb_h

        wc_mt['C1muu'] =   (   self.vev**2/self.Mh1**2 * self.mmu/self.mumt * self.q1(1)\
                            + self.vev**3/self.Mh1**2/self.mumt * self.Rerholsq2(2,2,1))\
                          * self.Imrhousq2(1,1,1)\
                        + (   self.vev**2/self.Mh2**2 * self.mmu/self.mumt * self.q1(2)\
                            + self.vev**3/self.Mh2**2/self.mumt * self.Rerholsq2(2,2,2))\
                          * self.Imrhousq2(1,1,2)\
                        + (   self.vev**2/self.Mh3**2 * self.mmu/self.mumt * self.q1(3)\
                            + self.vev**3/self.Mh3**2/self.mumt * self.Rerholsq2(2,2,3))\
                          * self.Imrhousq2(1,1,3)
        wc_mt['C1umu'] = - (   self.vev**2/self.Mh1**2 * self.q1(1)\
                            + self.vev**3/self.Mh1**2/self.mumt * self.Rerhousq2(1,1,1))\
                          * self.Imrholsq2(2,2,1)\
                        - (   self.vev**2/self.Mh2**2 * self.q1(2)\
                            + self.vev**3/self.Mh2**2/self.mumt * self.Rerhousq2(1,1,2))\
                          * self.Imrholsq2(2,2,2)\
                        - (   self.vev**2/self.Mh3**2 * self.q1(3)\
                            + self.vev**3/self.Mh3**2/self.mumt * self.Rerhousq2(1,1,3))\
                          * self.Imrholsq2(2,2,3)
        wc_mt['C2muu'] = C2muu_h + C2muu_Hp

        wc_mt['C1mud'] = - (   self.vev**2/self.Mh1**2 * self.mmu/self.mdmt * self.q1(1)\
                            + self.vev**3/self.Mh1**2/self.mdmt * self.Rerholsq2(2,2,1))\
                          * self.Imrhodsq2(1,1,1)\
                        - (   self.vev**2/self.Mh2**2 * self.mmu/self.mdmt * self.q1(2)\
                            + self.vev**3/self.Mh2**2/self.mdmt * self.Rerholsq2(2,2,2))\
                          * self.Imrhodsq2(1,1,2)\
                        - (   self.vev**2/self.Mh3**2 * self.mmu/self.mdmt * self.q1(3)\
                            + self.vev**3/self.Mh3**2/self.mdmt * self.Rerholsq2(2,2,3))\
                          * self.Imrhodsq2(1,1,3)
        wc_mt['C1dmu'] = - (   self.vev**2/self.Mh1**2 * self.q1(1)\
                            + self.vev**3/self.Mh1**2/self.mdmt * self.Rerhodsq2(1,1,1))\
                          * self.Imrholsq2(2,2,1)\
                        - (   self.vev**2/self.Mh2**2 * self.q1(2)\
                            + self.vev**3/self.Mh2**2/self.mdmt * self.Rerhodsq2(1,1,2))\
                          * self.Imrholsq2(2,2,2)\
                        - (   self.vev**2/self.Mh3**2 * self.q1(3)\
                            + self.vev**3/self.Mh3**2/self.mdmt * self.Rerhodsq2(1,1,3))\
                          * self.Imrholsq2(2,2,3)
        wc_mt['C2mud'] = C2mud_h

        wc_mt['C1mus'] = - (   self.vev**2/self.Mh1**2 * self.mmu/self.msmt * self.q1(1)\
                            + self.vev**3/self.Mh1**2/self.msmt * self.Rerholsq2(2,2,1))\
                          * self.Imrhodsq2(2,2,1)\
                        - (   self.vev**2/self.Mh2**2 * self.mmu/self.msmt * self.q1(2)\
                            + self.vev**3/self.Mh2**2/self.msmt * self.Rerholsq2(2,2,2))\
                          * self.Imrhodsq2(2,2,2)\
                        - (   self.vev**2/self.Mh3**2 * self.mmu/self.msmt * self.q1(3)\
                            + self.vev**3/self.Mh3**2/self.msmt * self.Rerholsq2(2,2,3))\
                          * self.Imrhodsq2(2,2,3)
        wc_mt['C1smu'] = - (   self.vev**2/self.Mh1**2 * self.q1(1)\
                            + self.vev**3/self.Mh1**2/self.msmt * self.Rerhodsq2(2,2,1))\
                          * self.Imrholsq2(2,2,1)\
                        - (   self.vev**2/self.Mh2**2 * self.q1(2)\
                            + self.vev**3/self.Mh2**2/self.msmt * self.Rerhodsq2(2,2,2))\
                          * self.Imrholsq2(2,2,2)\
                        - (   self.vev**2/self.Mh3**2 * self.q1(3)\
                            + self.vev**3/self.Mh3**2/self.msmt * self.Rerhodsq2(2,2,3))\
                          * self.Imrholsq2(2,2,3)
        wc_mt['C2mus'] = C2mus_h

        wc_mt['C1tauu'] =   (   self.vev**2/self.Mh1**2 * self.mtau/self.mumt * self.q1(1)\
                            + self.vev**3/self.Mh1**2/self.mumt * self.Rerholsq2(3,3,1))\
                          * self.Imrhousq2(1,1,1)\
                        + (   self.vev**2/self.Mh2**2 * self.mtau/self.mumt * self.q1(2)\
                            + self.vev**3/self.Mh2**2/self.mumt * self.Rerholsq2(3,3,2))\
                          * self.Imrhousq2(1,1,2)\
                        + (   self.vev**2/self.Mh3**2 * self.mtau/self.mumt * self.q1(3)\
                            + self.vev**3/self.Mh3**2/self.mumt * self.Rerholsq2(3,3,3))\
                          * self.Imrhousq2(1,1,3)
        wc_mt['C1utau'] = - (   self.vev**2/self.Mh1**2 * self.q1(1)\
                            + self.vev**3/self.Mh1**2/self.mumt * self.Rerhousq2(1,1,1))\
                          * self.Imrholsq2(3,3,1)\
                        - (   self.vev**2/self.Mh2**2 * self.q1(2)\
                            + self.vev**3/self.Mh2**2/self.mumt * self.Rerhousq2(1,1,2))\
                          * self.Imrholsq2(3,3,2)\
                        - (   self.vev**2/self.Mh3**2 * self.q1(3)\
                            + self.vev**3/self.Mh3**2/self.mumt * self.Rerhousq2(1,1,3))\
                          * self.Imrholsq2(3,3,3)
        wc_mt['C2tauu'] = C2tauu_h + C2tauu_Hp

        wc_mt['C1taud'] = - (   self.vev**2/self.Mh1**2 * self.mtau/self.mdmt * self.q1(1)\
                            + self.vev**3/self.Mh1**2/self.mdmt * self.Rerholsq2(3,3,1))\
                          * self.Imrhodsq2(1,1,1)\
                        - (   self.vev**2/self.Mh2**2 * self.mtau/self.mdmt * self.q1(2)\
                            + self.vev**3/self.Mh2**2/self.mdmt * self.Rerholsq2(3,3,2))\
                          * self.Imrhodsq2(1,1,2)\
                        - (   self.vev**2/self.Mh3**2 * self.mtau/self.mdmt * self.q1(3)\
                            + self.vev**3/self.Mh3**2/self.mdmt * self.Rerholsq2(3,3,3))\
                          * self.Imrhodsq2(1,1,3)
        wc_mt['C1dtau'] = - (   self.vev**2/self.Mh1**2 * self.q1(1)\
                            + self.vev**3/self.Mh1**2/self.mdmt * self.Rerhodsq2(1,1,1))\
                          * self.Imrholsq2(3,3,1)\
                        - (   self.vev**2/self.Mh2**2 * self.q1(2)\
                            + self.vev**3/self.Mh2**2/self.mdmt * self.Rerhodsq2(1,1,2))\
                          * self.Imrholsq2(3,3,2)\
                        - (   self.vev**2/self.Mh3**2 * self.q1(3)\
                            + self.vev**3/self.Mh3**2/self.mdmt * self.Rerhodsq2(1,1,3))\
                          * self.Imrholsq2(3,3,3)
        wc_mt['C2taud'] = C2taud_h

        wc_mt['C1taus'] = - (   self.vev**2/self.Mh1**2 * self.mtau/self.msmt * self.q1(1)\
                            + self.vev**3/self.Mh1**2/self.msmt * self.Rerholsq2(3,3,1))\
                          * self.Imrhodsq2(2,2,1)\
                        - (   self.vev**2/self.Mh2**2 * self.mtau/self.msmt * self.q1(2)\
                            + self.vev**3/self.Mh2**2/self.msmt * self.Rerholsq2(3,3,2))\
                          * self.Imrhodsq2(2,2,2)\
                        - (   self.vev**2/self.Mh3**2 * self.mtau/self.msmt * self.q1(3)\
                            + self.vev**3/self.Mh3**2/self.msmt * self.Rerholsq2(3,3,3))\
                          * self.Imrhodsq2(2,2,3)
        wc_mt['C1stau'] = - (   self.vev**2/self.Mh1**2 * self.q1(1)\
                            + self.vev**3/self.Mh1**2/self.msmt * self.Rerhodsq2(2,2,1))\
                          * self.Imrholsq2(3,3,1)\
                        - (   self.vev**2/self.Mh2**2 * self.q1(2)\
                            + self.vev**3/self.Mh2**2/self.msmt * self.Rerhodsq2(2,2,2))\
                          * self.Imrholsq2(3,3,2)\
                        - (   self.vev**2/self.Mh3**2 * self.q1(3)\
                            + self.vev**3/self.Mh3**2/self.msmt * self.Rerhodsq2(2,2,3))\
                          * self.Imrholsq2(3,3,3)
        wc_mt['C2taus'] = C2taus_h

        wc_mt['C5e'] = - (   self.vev**2/self.Mh1**2 * self.q1(1)\
                           + self.vev**3/self.Mh1**2/self.mt * self.Rerhousq2(3,3,1))\
                         * self.Imrholsq2(1,1,1)\
                       - (   self.vev**2/self.Mh2**2 * self.q1(2)\
                           + self.vev**3/self.Mh2**2/self.mt * self.Rerhousq2(3,3,2))\
                         * self.Imrholsq2(1,1,2)\
                       - (   self.vev**2/self.Mh3**2 * self.q1(3)\
                           + self.vev**3/self.Mh3**2/self.mt * self.Rerhousq2(3,3,3))\
                         * self.Imrholsq2(1,1,3)

        return WC(wc_mt, self.ip).run()

    #--------------#
    # up-quark EDM #
    #--------------#

    def du_2GeV(self):
        du = self.el*self.Qu*self.mu/self.vev**2/4/np.pi/self.alphas_at_2GeV\
             * self.wc_2GeV()['C3u']
        return du

    #----------------#
    # down-quark EDM #
    #----------------#

    def dd_2GeV(self):
        dd = self.el*self.Qd*self.md/self.vev**2/4/np.pi/self.alphas_at_2GeV\
             * self.wc_2GeV()['C3d']
        return dd

    #-------------------#
    # strange-quark EDM #
    #-------------------#

    def ds_2GeV(self):
        ds = self.el*self.Qs*self.ms/self.vev**2/4/np.pi/self.alphas_at_2GeV\
        * self.wc_2GeV()['C3s']
        return ds

    #---------------------#
    # up-quark chromo-EDM #
    #---------------------#

    def dtildeu_2GeV(self):
        dtu = - self.mu/self.vev**2/4/np.pi/self.alphas_at_2GeV * self.wc_2GeV()['C4u']
        return dtu

    #-----------------------#
    # down-quark chromo-EDM #
    #-----------------------#

    def dtilded_2GeV(self):
        dtd = - self.md/self.vev**2/4/np.pi/self.alphas_at_2GeV * self.wc_2GeV()['C4d']
        return dtd

    #--------------------------#
    # strange-quark chromo-EDM #
    #--------------------------#

    def dtildes_2GeV(self):
        dts = - self.ms/self.vev**2/4/np.pi/self.alphas_at_2GeV * self.wc_2GeV()['C4s']
        return dts

    #------------------#
    # gluon chromo-EDM #
    #------------------#

    def dw_2GeV(self):
        dw = 1/self.vev**2/np.sqrt(4*np.pi*self.alphas_at_2GeV) * self.wc_2GeV()['Cwbo']
        return dw


