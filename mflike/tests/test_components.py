"""Tests of the foregrounds and of the binning that do not need a Boltzmann code"""

import os
import tempfile
import unittest

import numpy as np
from cobaya.install import install
from cobaya.log import LoggedError
from cobaya.tools import resolve_packages_path

from mflike import TTTEEE, BandpowerForeground

try:
    from numpy import trapezoid
except ImportError:
    from numpy import trapz as trapezoid

packages_path = resolve_packages_path() or os.path.join(tempfile.gettempdir(), "LAT_packages")

experiments = ["LAT_93", "LAT_145", "LAT_225"]
freqs = [93.0, 145.0, 225.0]
shifts = [f"bandint_shift_{exp}" for exp in experiments]

fg_params = {
    "T_effd": 19.6,
    "beta_d": 1.5,
    "beta_s": -2.5,
    "alpha_s": 1,
    "a_tSZ": 3.30,
    "a_kSZ": 1.60,
    "a_p": 6.90,
    "beta_p": 2.20,
    "a_c": 4.90,
    "beta_c": 2.20,
    "a_s": 3.10,
    "T_d": 9.60,
    "a_gtt": 2.80,
    "xi": 0.10,
    "alpha_dT": -0.6,
    "alpha_p": 1,
    "alpha_tSZ": 0.0,
    "a_gte": 0.10,
    "a_pste": 0.01,
    "alpha_dE": -0.4,
    "a_gee": 0.10,
    "a_psee": 0.02,
}


def get_beams(bands, scale=1.0):
    ell = np.arange(301)
    return {
        name: {
            "nu": band["nu"],
            "beams": np.exp(-1e-6 * scale * np.outer((90 / band["nu"]) ** 2, ell * (ell + 1))),
        }
        for name, band in bands.items()
    }


def get_foreground(beams=False):
    rng = np.random.default_rng(0)
    bands = {
        f"{exp}_{spin}": {
            # unevenly spaced frequencies
            "nu": nu * (0.9 + 0.2 * np.sort(rng.uniform(size=9))),
            "bandpass": rng.uniform(0.5, 1, 9),
        }
        for exp, nu in zip(experiments, freqs)
        for spin in ["s0", "s2"]
    }
    for exp in experiments:
        bands[f"{exp}_s2"]["nu"] = bands[f"{exp}_s0"]["nu"]
    fg = BandpowerForeground({"bands": bands, "ells": np.arange(2, 301)})
    if beams:
        fg.beams = get_beams(bands)
        fg.beam_profile = {"beam_from_file": None}
        fg.init_bandpowers()
    return fg


class ForegroundTest(unittest.TestCase):
    def test_bandpass_shifts_reset(self):
        zero = dict.fromkeys(shifts, 0.0)
        for beams in (False, True):
            fg = get_foreground(beams)
            ref = fg.get_foreground_model_totals(**fg_params, **zero)
            shifted = fg.get_foreground_model_totals(**fg_params, **(zero | {shifts[1]: 1.0}))
            self.assertGreater(np.max(np.abs(shifted[0] / ref[0] - 1)), 1e-4)
            for total, expected in zip(fg.get_foreground_model_totals(**fg_params, **zero), ref):
                np.testing.assert_array_equal(total, expected)

    def test_transmission_normalized(self):
        fg = get_foreground(beams=True)
        for nu, trans in fg.bandint_freqs_T + fg.bandint_freqs_P:
            self.assertEqual(trans.shape, (len(nu), len(fg.ells)))
            np.testing.assert_allclose(trapezoid(trans, nu, axis=0), 1)

    def test_integrated_seds(self):
        for beams in (False, True):
            fg = get_foreground(beams)
            components = list(fg.seds)
            seds = fg._get_integrated_seds(fg.bandint_freqs_T, components, fg_params)
            for comp in components:
                sed, args = fg.seds[comp]
                pars = {arg: fg_params[par] for arg, par in args.items()}
                for i, (nu, trans) in enumerate(fg.bandint_freqs_T):
                    expected = trapezoid(sed(nu=nu, **pars) * trans.T, nu)
                    np.testing.assert_allclose(seds[comp][..., i], expected, rtol=1e-12)

    def test_replaced_beams(self):
        fg, new = get_foreground(beams=True), get_foreground(beams=True)
        fg.get_foreground_model_totals(**fg_params)
        new.beams = get_beams(new.bands, scale=2.0)
        new.ells = np.arange(2, 201)
        new.init_bandpowers()
        fg.beams = get_beams(fg.bands, scale=2.0)
        fg.ells = np.arange(2, 201)
        fg._bandpass_construction()
        for total, expected in zip(
            fg.get_foreground_model_totals(**fg_params),
            new.get_foreground_model_totals(**fg_params),
        ):
            np.testing.assert_array_equal(total, expected)

    def test_input_beams_not_modified(self):
        fg = get_foreground()
        fg.beams = get_beams(fg.bands)
        for beam in fg.beams.values():
            beam["beams"] *= 2
            beam["beams"].flags.writeable = False
        fg.beam_profile = {"beam_from_file": None}
        fg.init_bandpowers()
        for total, expected in zip(
            fg.get_foreground_model_totals(**fg_params),
            get_foreground(beams=True).get_foreground_model_totals(**fg_params),
        ):
            np.testing.assert_allclose(total, expected)

    def test_totals(self):
        for beams in (False, True):
            fg = get_foreground(beams)
            totals = fg.get_foreground_model_totals(**fg_params)
            model = fg.get_foreground_model(**fg_params)
            for s, total in zip(fg.requested_cls, totals):
                for i, exp1 in enumerate(experiments):
                    for j, exp2 in enumerate(experiments):
                        np.testing.assert_allclose(total[i, j], model[s, "all", exp1, exp2])
            for comp in ("tSZ", "cibc", "tSZxCIB"):
                self.assertIn(("tt", comp, experiments[0], experiments[1]), model)

    def test_requested_cls_order(self):
        fg = get_foreground()
        fg.check_cache_and_compute(fg_params)
        ref = dict(zip(fg.requested_cls, fg.get_fg_totals()))
        order = ["ee", "tt", "te"]
        fg.must_provide(fg_totals={"requested_cls": order})
        # also when there is a cached state in the previous order
        fg.check_cache_and_compute(fg_params)
        for s, total in zip(order, fg.get_fg_totals()):
            np.testing.assert_array_equal(total, ref[s])

    def test_beam_interpolation(self):
        ell = np.arange(301)
        beam = np.exp(-4e-6 * ell * (ell + 1))
        nu = np.array([80.0, 90.0, 100.0])
        fg = get_foreground()
        result = fg.beam_interpolation(beam, np.ones(301), ell, nu, 90.0, 2.0)
        self.assertEqual(result.shape, (3, 301))
        np.testing.assert_allclose(result[1], beam)
        # x = ell * 90 / nu, linearly extrapolated above the last multipole
        np.testing.assert_allclose(result[2, 10], beam[9])
        x = 300 * 90 / 80
        np.testing.assert_allclose(result[0, 300], beam[300] + (x - 300) * (beam[300] - beam[299]))


class BinningTest(unittest.TestCase):
    def setUp(self):
        install({"likelihood": {"mflike.TTTEEE": None}}, path=packages_path)

    def test_binning(self):
        data = {
            "input_file": "LAT_simu_sacc_00000.fits",
            "cov_Bbl_file": "data_sacc_w_covar_and_Bbl.fits",
        }
        defaults = {
            "polarizations": ["TT", "TE", "ET", "EE"],
            "scales": {pol: [30, 5000] for pol in ["TT", "TE", "ET", "EE"]},
            "symmetrize": True,
        }
        for options in (
            data,
            data | {"defaults": defaults},
            {"input_file": "data_sacc_smooth_test.fits", "binned_mcm": True},
        ):
            like = TTTEEE({"packages_path": packages_path} | options)

            # theory must be requested at all the multipoles that are used
            for lmax in like.get_requirements()["Cl"].values():
                self.assertGreaterEqual(lmax, np.max(like.l_bpws))

            rng = np.random.default_rng(0)
            dls = {
                (spec, exp1, exp2): rng.normal(size=len(like.l_bpws))
                for spec in ["tt", "te", "ee", "eb", "bb"]
                for exp1 in like.experiments
                for exp2 in like.experiments
            }
            ps_vec = like._get_ps_vec(dls)
            for m in like.spec_meta:
                exps = (m["t2"], m["t1"]) if m["hasYX_xsp"] else (m["t1"], m["t2"])
                theory = dls[(m["pol"], *exps)]
                if like.binned_mcm and m["pol"] == "ee":
                    theory = [theory, dls[("eb", *exps)]]
                    if m["t1"] != m["t2"]:
                        theory.append(dls[("eb", *exps[::-1])])
                    theory = np.concatenate([*theory, dls[("bb", *exps)]])
                expected = (m["bpw"].weight.T @ theory)[: len(m["ids"])]
                np.testing.assert_allclose(ps_vec[m["ids"]], expected, rtol=1e-10, atol=1e-12)

            # the windows of some spectra may stop at a lower multipole than the theory
            if not like.binned_mcm:
                longer = {key: np.append(dl, 1.0) for key, dl in dls.items()}
                np.testing.assert_array_equal(like._get_ps_vec(longer), ps_vec)

    def test_symmetrize(self):
        def get_like(symmetrize, pols, et_cut=(30, 3000)):
            scales = {pol: [30, 3000] for pol in ["TT", "TE", "EE"]}
            return TTTEEE(
                {
                    "packages_path": packages_path,
                    "input_file": "LAT_simu_sacc_00000.fits",
                    "cov_Bbl_file": "data_sacc_w_covar_and_Bbl.fits",
                    "defaults": {
                        "polarizations": pols,
                        "scales": scales | {"ET": list(et_cut)},
                        "symmetrize": symmetrize,
                    },
                }
            )

        def get_theory(like):
            rng = np.random.default_rng(0)
            ell = np.arange(10000)
            cl = {s: 100 * np.exp(-ell / 1000) for s in ["tt", "te", "ee"]}
            # foregrounds that differ between TE and ET
            totals = [rng.uniform(size=(3, 3, 1)) * np.ones(len(like.l_bpws)) for _ in cl]
            pars = {f"{par}_{exp}": 1.01 for par in ["cal", "poleff"] for exp in like.experiments}
            pars[f"poleff_{like.experiments[0]}"] = 0.98
            return like._get_power_spectra(cl, totals, calG_all=1.0, **pars)

        # different multipoles, with the same and with a different number of bins
        for et_cut in ((90, 3060), (30, 2000)):
            with self.assertRaises(LoggedError):
                get_like(True, ["TE", "ET"], et_cut)

        full = get_like(False, ["TT", "TE", "ET", "EE"])
        ids = {(m["pol"], m["hasYX_xsp"], m["t1"], m["t2"]): m["ids"] for m in full.spec_meta}
        for pols in (["TT", "TE", "ET", "EE"], ["ET", "TE", "EE"], ["TT", "TE"]):
            like = get_like(True, pols)
            # the averages as a linear combination of the full data
            mat = np.zeros((len(like.data_vec), len(full.data_vec)))
            for m in like.spec_meta:
                self.assertFalse(m["hasYX_xsp"])
                average = "ET" in pols and m["pol"] == "te" and m["t1"] != m["t2"]
                self.assertEqual(m["symmetrized"], average)
                mat[m["ids"], ids[m["pol"], False, m["t1"], m["t2"]]] = 0.5 if average else 1
                if average:
                    mat[m["ids"], ids[m["pol"], True, m["t1"], m["t2"]]] = 0.5
            np.testing.assert_allclose(like.data_vec, mat @ full.data_vec)
            np.testing.assert_allclose(like.cov, mat @ full.cov @ mat.T, atol=1e-15)
            np.testing.assert_allclose(get_theory(like), mat @ get_theory(full))
