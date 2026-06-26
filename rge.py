#!/usr/bin/env python3

import sys
import numpy as np
import scipy as sp
from scipy.linalg import expm

# Here, we implement the expressions in hep-ph/0512066
# (keeping only what is needed to resum leading logarithms in mixed QED / QCD).

class U(object):

    def __init__(self, ADM, eta, nu, nd, nl):
    # ADM should be of the form [adm10, adm01]

        self.ADM = ADM
        self.eta = eta
        self.nu = nu
        self.nd = nd
        self.nl = nl
        self.nf = self.nu + self.nd

        # beta functions
        self.bs00 = 11 - 2/3*self.nf
        self.be00 = 4/3 * (3*self.nd*(-1/3)**2 + 3*self.nu*(2/3)**2 + self.nl)

        self.a = np.real_if_close(np.linalg.eig(np.transpose(self.ADM[0]))[0]/2/self.bs00)
        self.V = np.real_if_close(np.linalg.eig(np.transpose(self.ADM[0]))[1])
        self.Vinv = np.real_if_close(np.linalg.inv(self.V))
        self.ze = self.ADM[0].shape[0]

        # zero
        self.z = np.zeros((self.ze, self.ze))

        # Define the W matrices
        # Assuming orders [10, 01]
        self.W10 = np.transpose(self.ADM[0])/2/self.bs00
        self.W01 = np.transpose(self.ADM[1])/2/self.be00


        # Define the B matrices. We need only B^(1).

        self.B1_1_0 = self.W01

        # As an array. axis 0 = loop order, axis 1 = k

        self.B = np.array([[self.z],\
                           [self.B1_1_0]])

        #########
        ### D ###
        #########

        self.D = np.array([np.eye(self.ze) * self.eta**self.a, self.z])

        #########
        ### E ###
        #########

        self.E = np.einsum('klmi,ij->klmj',\
                           np.einsum('ij,mnjl->mnil',\
                                     self.Vinv, self.B), self.V)


        #########
        ### f ###
        #########

        def f_entry(i,j):
            if self.a[j] + 1 - self.a[i] == 0:
                return self.eta**self.a[i] * np.log(self.eta)
            else:
                return (self.eta**(self.a[j]+1) - self.eta**self.a[i])\
                    /(self.a[j] + 1 - self.a[i])

        self.f = np.array([[f_entry(i,j) for j in range(self.ze)]\
                            for i in range(self.ze)])

        #########
        ### F ###
        #########

        self.F = np.multiply(self.f,self.E)


    #---------#
    #-- RUN --#
    #---------#

    def run(self, order):
        kernel =   np.sum(self.F, axis=1)\
                 + self.D

        return np.real_if_close(np.dot(self.V, np.dot(kernel[order], self.Vinv)))

    def run_exp(self):
        """The leading order (QCD) RG evolution matrix in f-flavor QCD 
           -- matrix exponentiation """
        return expm(np.log(self.eta) * np.array(np.transpose(self.ADM[0]))/(2*self.bs00))
