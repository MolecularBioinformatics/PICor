"""Known-answer tests: exact spectra of a known mixture must correct back to it.

Without resolution correction, PICor reads the value of a label column as the
intensity of exactly that isotopic composition, every other atom of the
molecule being its lightest isotope (a fully resolved fine-structure peak).
For a mixture x of labelled species S, channel L then is

    meas[L] = sum over S contained in L of x[S] * prod over elements e of
              C(n_e - S_e, L_e - S_e) * a_heavy^(L_e - S_e) * a_light^(n_e - L_e)

(for an element without tracer S_e = L_e = 0, which leaves a_light^n_e).
A correct correction returns x to numerical precision.

This forward model is written here from the isotope table alone; it does not
use PICor's probability code.

Before the fix, the transition probability was computed over the elements in
the label difference only. The factor P(all other atoms light) was missing,
although the correction factor of the target channel includes it, so the
subtracted spill-over was too large by 1 / P(other atoms light): 1.065 for
NAD, 1.13 for CoA. The clip at 0 hid this when the heavier species was absent.
"""

from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import picor
import picor.isotope_correction as ic
import picor.isotope_probabilities as ip
import picor.resolution_correction as rc

ISOTOPES_FILE = Path(picor.__file__).parent / "isotopes.csv"
_TABLE = pd.read_csv(ISOTOPES_FILE, sep=None, engine="python")
ABUNDANCE = dict(zip(_TABLE["isotope"], _TABLE["abundance"]))
ELEMENT = dict(zip(_TABLE["isotope"], _TABLE["element"]))
LIGHT = _TABLE.loc[_TABLE.groupby("element")["mass"].idxmin()].set_index("element")[
    "isotope"
].to_dict()

RTOL = 1e-9

# Molecules with many N/O/P/S atoms, so that P(other atoms light) is far from 1.
FORMULAS = {
    "NAD": "C21H28N7O14P2",
    "ATP": "C10H16N5O13P3",
    "CoA": "C21H36N7O16P3S1",
    "AcCoA": "C23H38N7O17P3S1",
    "SAM": "C15H22N6O5S1",
    "GSSG": "C20H32N6O12S2",
}


def _parse_formula(formula):
    import re

    return {el: int(n) if n else 1 for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula)}


def _counts(label):
    """'5C13 2N15' -> {'C13': 5, 'N15': 2}; 'No label' -> {}."""
    if label == "No label":
        return {}
    import re

    return {iso: int(n) for n, iso in re.findall(r"(\d+)([A-Z][a-z]?\d+)", label)}


def _label(counts):
    parts = [f"{n}{iso}" for iso, n in counts.items() if n]
    return " ".join(parts) if parts else "No label"


def _exact_channel(formula, species, channel):
    """Probability that a molecule of labelled species `species` is seen in `channel`."""
    tracer_of = {ELEMENT[iso]: iso for iso in {**species, **channel}}
    prob = 1.0
    for element, n in _parse_formula(formula).items():
        light = ABUNDANCE[LIGHT[element]]
        tracer = tracer_of.get(element)
        if tracer is None:
            prob *= light**n
            continue
        s, c = species.get(tracer, 0), channel.get(tracer, 0)
        if c < s:
            return 0.0
        prob *= comb(n - s, c - s) * ABUNDANCE[tracer] ** (c - s) * light ** (n - c)
    return prob


def _measured(formula, labels, mixture):
    return np.array(
        [
            sum(x * _exact_channel(formula, _counts(s), _counts(lab)) for s, x in mixture.items())
            for lab in labels
        ]
    )


def _c13_labels(n):
    return ["No label"] + [f"{k}C13" for k in range(1, n + 1)]


def _grid_labels(tracers):
    (t1, m1), (t2, m2) = tracers.items()
    return [_label({t1: a, t2: b}) for a in range(m1 + 1) for b in range(m2 + 1)]


# (molecule, labels, mixture as {label: fraction})
CASES = {
    "NAD_M0-M3": ("NAD", _c13_labels(6), {"No label": 0.5, "3C13": 0.5}),
    "NAD_M0-M1-M5": ("NAD", _c13_labels(6), {"No label": 0.8, "1C13": 0.05, "5C13": 0.15}),
    "NAD_M0-M1-M3_to_M4": ("NAD", _c13_labels(4), {"No label": 0.8, "1C13": 0.05, "3C13": 0.15}),
    "NAD_5pct_M1":("NAD", _c13_labels(3), {"No label": 0.95, "1C13": 0.05}),
    "ATP_M0-M1-M10": ("ATP", _c13_labels(10), {"No label": 0.8, "1C13": 0.05, "10C13": 0.15}),
    "ATP_binomial": (
        "ATP",
        _c13_labels(10),
        {_c13_labels(10)[k]: comb(10, k) / 2**10 for k in range(11)},
    ),
    "CoA_M0-M1-M2": ("CoA", _c13_labels(4), {"No label": 0.8, "1C13": 0.05, "2C13": 0.15}),
    "AcCoA_M0-M2": ("AcCoA", _c13_labels(4), {"No label": 0.6, "2C13": 0.4}),
    "SAM_M0-M5": ("SAM", _c13_labels(6), {"No label": 0.7, "5C13": 0.3}),
    "GSSG_M0-M1-M4": ("GSSG", _c13_labels(5), {"No label": 0.6, "1C13": 0.1, "4C13": 0.3}),
    "NAD_13C15N": (
        "NAD",
        _grid_labels({"C13": 5, "N15": 3}),
        {"No label": 0.5, "1N15": 0.1, "5C13": 0.2, "5C13 3N15": 0.2},
    ),
    "ATP_13C2H": (
        "ATP",
        _grid_labels({"C13": 5, "H02": 2}),
        {"No label": 0.6, "1C13": 0.1, "5C13 2H02": 0.3},
    ),
}


def _setup(case):
    name, labels, mixture = CASES[case]
    formula = FORMULAS[name]
    truth = np.array([mixture.get(lab, 0.0) for lab in labels])
    measured = _measured(formula, labels, mixture)
    # Two samples at a realistic intensity scale.
    data = pd.DataFrame([measured * 1e6, measured * 3e4], columns=labels)
    expected = pd.DataFrame([truth * 1e6, truth * 3e4], columns=labels)
    return formula, labels, data, expected


def _correct(formula, data, **kwargs):
    return ic.calc_isotopologue_correction(
        data, molecule_formula=formula, molecule_charge=1, **kwargs
    )


def test_forward_model_is_complete():
    """The channels of one species add up to P(all non-tracer atoms light)
    over the full label range (sanity check of the forward model above)."""
    formula = FORMULAS["NAD"]
    total = _measured(formula, _c13_labels(21), {"2C13": 1.0}).sum()
    ab = ABUNDANCE
    p_rest = ab["H01"] ** 28 * ab["N14"] ** 7 * ab["O16"] ** 14 * ab["P31"] ** 2
    assert total == pytest.approx(p_rest, rel=1e-12)


@pytest.mark.parametrize("case", CASES)
def test_transition_is_exact(case):
    """Every transition probability equals the forward model's channel probability."""
    formula, labels, _, _ = _setup(case)
    info = ip.MoleculeInfo.get_molecule_info(
        molecule_formula=formula, molecule_charge=1, isotopes_file=ISOTOPES_FILE
    )
    res_info = rc.ResolutionCorrectionInfo(False, 60000, 200, info)
    checked = 0
    for li in labels:
        for lj in labels:
            got = ic.calc_transition_prob(ip.Label(li, info), ip.Label(lj, info), res_info)
            if got == 0:
                continue
            assert got == pytest.approx(
                _exact_channel(formula, _counts(li), _counts(lj)), rel=1e-12
            ), f"{li} -> {lj}"
            checked += 1
    assert checked > 0


@pytest.mark.parametrize("case", CASES)
def test_recovers_mixture(case):
    """The shipped correction returns the known mixture."""
    formula, _, data, expected = _setup(case)
    got = _correct(formula, data)
    np.testing.assert_allclose(got.to_numpy(), expected.to_numpy(), rtol=RTOL, atol=1e-6)


@pytest.mark.parametrize("case", ["NAD_M0-M1-M3_to_M4", "CoA_M0-M1-M2", "AcCoA_M0-M2"])
def test_recovers_mixture_resolution_mode_ultra_high(case):
    """Resolution correction at a resolution where nothing overlaps equals plain mode,
    so it must also return the known mixture (label shifts below the cutoff of 5)."""
    formula, _, data, expected = _setup(case)
    got = _correct(formula, data, resolution_correction=True, resolution=1e8)
    np.testing.assert_allclose(got.to_numpy(), expected.to_numpy(), rtol=RTOL, atol=1e-6)


@pytest.mark.xfail(
    strict=True,
    reason="Pre-existing: resolution mode sets every transition with a nominal "
    "shift >= indirect_overlap_cutoff (5) to 0, the direct one included",
)
def test_recovers_mixture_resolution_mode_shift_5():
    formula, _, data, expected = _setup("NAD_M0-M1-M5")
    got = _correct(formula, data, resolution_correction=True, resolution=1e8)
    np.testing.assert_allclose(got.to_numpy(), expected.to_numpy(), rtol=RTOL, atol=1e-6)


# --- Low resolution ---------------------------------------------------------------
#
# At low resolution every composition of one nominal mass lands in the same
# channel. A species' channels are then the coefficients of the polynomial
# prod_e (sum_iso a_iso z^shift_iso)^free_e (numpy.polynomial, no PICor code).
#
# Finding C2 (fixed with C1): a composition with two different heavy isotopes
# of one element (O17 + O18, S33 + S34) got a mass ~16 Da off in
# `Label.calc_isotopologue_mass` (subtract_label overwrote the light count),
# so it fell out of the mass window, and `calc_label_diff_prob` gave it
# per-isotope binomials instead of the multinomial. Its spill-over was
# subtracted wrongly or not at all (up to ~0.08 pp at R 1000).

import numpy.polynomial.polynomial as P  # noqa: E402

SHIFT = {
    iso: round(m - _TABLE.loc[_TABLE["isotope"] == LIGHT[el], "mass"].item())
    for iso, el, m in zip(_TABLE["isotope"], _TABLE["element"], _TABLE["mass"])
}


def _nominal_spectrum(counts, length):
    spectrum = np.array([1.0])
    for element, n in counts.items():
        isos = [iso for iso in ABUNDANCE if ELEMENT[iso] == element]
        per_atom = np.zeros(1 + max(SHIFT[i] for i in isos))
        for iso in isos:
            per_atom[SHIFT[iso]] += ABUNDANCE[iso]
        spectrum = P.polymul(spectrum, P.polypow(per_atom, n))[:length]
    return np.pad(spectrum, (0, max(0, length - len(spectrum))))


# Shifts up to 4 only: resolution mode ignores shifts >= 5 (see the xfail above).
LOW_RES_CASES = {
    "NAD_M0-M1-M3": ("NAD", {0: 0.8, 1: 0.05, 3: 0.15}),
    "CoA_M0-M1-M2": ("CoA", {0: 0.8, 1: 0.05, 2: 0.15}),
    "AcCoA_M0-M2": ("AcCoA", {0: 0.6, 2: 0.4}),
    "GSSG_M0-M1-M4": ("GSSG", {0: 0.6, 1: 0.1, 4: 0.3}),
}


@pytest.mark.parametrize("case", LOW_RES_CASES)
def test_recovers_mixture_low_resolution(case):
    name, mixture = LOW_RES_CASES[case]
    formula, n = FORMULAS[name], 4
    counts = _parse_formula(formula)
    measured = np.zeros(n + 1)
    for k, x in mixture.items():
        measured[k:] += x * _nominal_spectrum(dict(counts, C=counts["C"] - k), n + 1 - k)
    labels = _c13_labels(n)
    truth = np.array([mixture.get(k, 0.0) for k in range(n + 1)])
    data = pd.DataFrame([measured * 1e6], columns=labels)
    with pytest.warns(UserWarning, match="Direct overlap"):
        got = _correct(formula, data, resolution_correction=True, resolution=1000)
    np.testing.assert_allclose(got.to_numpy()[0], truth * 1e6, rtol=RTOL, atol=1e-6)


def test_mass_two_heavy_isotopes_of_one_element():
    """NAD with one O17 and one O18: 12 O16 + O17 + O18 (not 13 O16)."""
    formula = FORMULAS["NAD"]
    info = ip.MoleculeInfo.get_molecule_info(
        molecule_formula=formula, molecule_charge=1, isotopes_file=ISOTOPES_FILE
    )
    mass = dict(zip(_TABLE["isotope"], _TABLE["mass"]))
    expected = (
        21 * mass["C12"] + 28 * mass["H01"] + 7 * mass["N14"] + 2 * mass["P31"]
        + 12 * mass["O16"] + mass["O17"] + mass["O18"]
    )
    got = ip.Label("1O17 1O18", info).calc_isotopologue_mass()
    assert got == pytest.approx(expected, rel=1e-12)


def test_transition_two_heavy_isotopes_of_one_element():
    """GSSG (2 S): P(No label -> 1S33 1S34) = 2 * a33 * a34 * P(all other atoms light)."""
    formula = FORMULAS["GSSG"]
    info = ip.MoleculeInfo.get_molecule_info(
        molecule_formula=formula, molecule_charge=1, isotopes_file=ISOTOPES_FILE
    )
    ab = ABUNDANCE
    expected = (
        2 * ab["S33"] * ab["S34"]
        * ab["C12"] ** 20 * ab["H01"] ** 32 * ab["N14"] ** 6 * ab["O16"] ** 12
    )
    got = ip.calc_label_diff_prob(ip.Label("No label", info), ip.Label("1S33 1S34", info))
    assert got == pytest.approx(expected, rel=1e-12)
