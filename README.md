**Precision observables in the unconstrained two-Higgs-doublet model**
=====

`thdm.py` contains `python3` classes that provide the leading analytic expressions for several precision observables in the unconstrained two-Higgs-doublet model (2HDM) that test flavor and CP violation: the electric dipole moment of the electron, the up- down- and strange quarks; the chromo-electric dipole moments of the up-, down, and strange quarks; the chromo-electric dipole moment of the gluon (the "Weinberg operator"); the Wilson coefficients of several CP-odd four-quark and semileptonic four-fermion operators; and the rates for the decay modes mu -> e gamma, tau -> e gamma, tau -> mu gamma. Expressions are given up to the two-loop level. The coefficients of the CP-odd (chromo-)EDMs and four-fermion operators can be used to calculate the EDM of various nuclear, atomic, and molecular systems. We plan to further extend the number of observables in the future.

See preprint [2410.17313](https://arxiv.org/abs/2410.17313) for the details on the leptonic observables, and preprint [2511.08681](https://www.arxiv.org/abs/2511.08681) for details regarding hadronic CP violation.

## Installation and prerequisites

`thdm.py` needs `python3`, `numpy`, and `scipy`.

## Usage

`thdm.py` provides the class `thdm` with methods that return the numerical values of the observables listed above, in dependence on the input parameters of the model. The input parameters have to be given as a python dictionary.

In additions, a stand-alone class `WC` is also included that calculates the RG evolution of all relevant CP-odd effective operators from the weak scale to the hadronic scale. It includes all QCD and the leading QED effects. This class can be used also for the analysis of models other than the 2HDM.

Here is a simple example on how to use the module.

Import the package:
```
import thdm
```

Define the coupling dictionary. The bottom and charm quark masses are defined as mq(mq) in the MSbar scheme, while for the top quark, the pole mass should be given (it will internally be converted to MSbar). The light (up, down strange) masses should be given in the MSbar scheme at 2GeV. `sw2MS` denotes the square of the weak mixing angle. The entries of the Yukawa matrices should be given as absolute values and phases. See [the arxiv preprint](https://arxiv.org/abs/2410.17313) for details. All dimensionful quantities must be given in units of GeV.

For instance, the dictionary could look like (the non-SM values here are essentially chosen at random):
```
coup = {'alphaQED': 1/129, 'alphasMZ': 0.1180, 'sw2': 0.23129,\
        'MZ': 91.1880, 'MW': 80.3692, 'MTpole': 172.4, 'mbmb': 4.183, 'mcmc': 1.2730,\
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
```

Calculate the contribution to the electron EDM:
```
print(thdm.electron_EDM())
```

Calculate the decay rates for mu -> e gamma, tau -> e gamma, tau -> mu gamma, respectively:
```
print(thdm.Gamma_l_to_lp_gamma(2,1))
print(thdm.Gamma_l_to_lp_gamma(3,1))
print(thdm.Gamma_l_to_lp_gamma(3,2))
```

Calculate the up, down strange EDMs at 2GeV:
```
print(thdm.du_2GeV())
print(thdm.dd_2GeV())
print(thdm.ds_2GeV())
```


Calculate the up, down strange chromo-EDMs at 2GeV:
```
print(thdm.dtildeu_2GeV())
print(thdm.dtilded_2GeV())
print(thdm.dtildes_2GeV())
```

Calculate the gluon chromo-EDMs at 2GeV:
```
print(thdm.dw_2GeV())
```



The included `example.py` file has a few more basic examples for using the functions provided by the code.

## Citation
If you use our results, please cite us! The `BibTeX` entries can be found [here](https://inspirehep.net/search?p=arxiv:2410.17313) and [here](https://inspirehep.net/search?p=arxiv:2511.08681).


