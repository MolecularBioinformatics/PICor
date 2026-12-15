=========
Changelog
=========

Version 1.2.2
=============

- Fixed ``TypeError: unhashable type: 'dict'`` when a molecule is listed more
  than once in the molecules file (e.g. NAM, NADH, AMP, CoA, FAD, FMN in the
  bundled ``metabolites.csv``). Repeated entries are now accepted if they agree,
  and a clear ``ValueError`` is raised if their formula or charge differ.
- Removed duplicate entries from the bundled ``metabolites.csv``.
- Fixed over-subtraction of natural-abundance spill-over: the transition
  probability between two isotopologues now includes the probability that all
  atoms outside the label difference stay light, as the correction factor
  already did. Before, every subtracted spill-over was too large by
  1 / P(other atoms light) (1.065 for NAD, 1.13 for acetyl-CoA), which
  under-reported low-abundance labelled species, e.g. a true 5 % M+1 of
  acetyl-CoA came out as 2 % (plain mode) or 0.3 % (resolution correction at
  R 1000). Corrected values change for every labelled column; the reference
  values in the tests were recomputed and checked independently.
- Fixed resolution correction for compositions with two different heavy
  isotopes of one element (e.g. O17 + O18, S33 + S34). Their mass was computed
  about 16 Da too high, so they fell out of the mass window, and their
  probability used separate binomials per isotope instead of the multinomial.
  Their spill-over was not subtracted, or subtracted wrongly (up to about
  0.05 percentage points at R 1000 for GSSG). Plain mode changes only for
  labels with two heavy isotopes of one element (e.g. "1O17 1O18"), which got
  the light-isotope factor twice; 13C, 15N and 2H labels are bit-identical.
- Added known-answer tests (``tests/test_known_answer.py``): exact simulated
  spectra of known mixtures must correct back to the mixture, in plain mode
  and with resolution correction at R 1000.
- Removed the pandas 3.1 deprecation warning about ``inplace`` shown on every
  lookup by molecule name (``set_index(..., inplace=True)``, which pandas 4 will
  remove). Tested with pandas 3.1.2 on Python 3.13 and 3.15.
- Resolution correction is much faster (NAD 50 s -> 8 s, acetyl-CoA about 2.5 h
  -> 15 s at R 1000): the isotope table is read once instead of on every
  lookup, and the candidate isotope combinations of a mass difference are built
  once per molecule instead of once per pair of labels. Results are
  bit-identical.

Version 1.2.1
=============

- Fixed pandas SettingWithCopyWarning in isotope correction


Version 1.2.0
=============

- Fixed issues related to charge warnings
- added proper handling of the pd.NA objects
- Fix pandas droplevel error
- Fix future and deprecated warnings


Version 1.1.0
=============

- Add Python 3.10 compatibility
- Fix pandas droplevel error
- Fix future and deprecated warnings


Version 1.0.0
=============

Release of version used in article published in Analytical and Bioanalytical Chemistry.


Version 0.6.2
=============

- Add logging level parameter to calc_isotopologue_correction
- Add --verbose CLI parameter to get correction factors
- Increase resolution correction performance


Version 0.6.1
=============

- fixes a bug with the resolution correction for certain cases:
  In some configurations the mass difference between different labeled species
  resulted in a combinatoric explosion causing calculations to run almost for ever.
- cutoff value for the calculation was introduced and is currently set to 5.

Version 0.6.0
=============

- Change calc_isotopologue_correction interface. Either molecule name or
  molecule formula or charge is now acceptable
- Fix resolution correction
- Resolution correction now corrects for all isotopes in molecule
- All isotopes specified in isotopes_file are now allowed as label

Version 0.5.0
=============

- Refactor code: Introducing MoleculeInfo class

Version 0.4.1
=============

- Add more test to reach 100% test coverage

Version 0.4.0
=============

- Expand README
- Add CLI interface callable by `picor -h`

Version 0.3.3
=============

- Fix compatibility with python 3.6 and 3.7

Version 0.3
===========

- Change name to PICor
- Change package structure based on PyScaffold

Version 0.2
===========

- Add resolution correction  

Version 0.1
===========

- FIX: Nasty bug in transition probability calculations
