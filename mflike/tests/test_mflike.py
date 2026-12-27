import os
import tempfile
import unittest

import numpy as np
from cobaya.install import install
from cobaya.model import get_model
from cobaya.theory import Theory
from cobaya.tools import resolve_packages_path

packages_path = resolve_packages_path() or os.path.join(tempfile.gettempdir(), "LAT_packages")

cosmo_params = {
    "cosmomc_theta": 0.0104092,
    "As": 2.0989031673191437e-09,
    "ombh2": 0.02237,
    "omch2": 0.1200,
    "ns": 0.9649,
    "Alens": 1.0,
    "tau": 0.0544,
}

nuisance_params_common = {
    "bandint_shift_LAT_93": 0,
    "bandint_shift_LAT_145": 0,
    "bandint_shift_LAT_225": 0,
    "cal_LAT_93": 1,
    "cal_LAT_145": 1,
    "cal_LAT_225": 1,
    "calG_all": 1,
    "alpha_LAT_93": 0,
    "alpha_LAT_145": 0,
    "alpha_LAT_225": 0,
}

TT_nuis_params = {
    "calT_LAT_93": 1,
    "calT_LAT_145": 1,
    "calT_LAT_225": 1,
}

pol_nuis_params = {
    "poleff_LAT_93": 1,
    "poleff_LAT_145": 1,
    "poleff_LAT_225": 1,
}

common_fg_params = {
    "T_effd": 19.6,
    "beta_d": 1.5,
    "beta_s": -2.5,
    "alpha_s": 1,
}

TT_fg_params = {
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
}

TE_fg_params = {
    "a_gte": 0.10,
    "a_pste": 0,
    "alpha_dE": -0.4,
}

EE_fg_params = {
    "a_gee": 0.10,
    "a_psee": 0,
    "alpha_dE": -0.4,
}

BB_fg_params = {
    'a_gbb': 0., 
    'a_psbb': 0, 
    "alpha_dB": -0.4
}

cosmo_params = {
    "cosmomc_theta": 0.0104092,
    "As": 2.0989031673191437e-09,
    "ombh2": 0.02237,
    "omch2": 0.1200,
    "ns": 0.9649,
    "Alens": 1.0,
    "tau": 0.0544,
}

common_nuis_params = {
    "T_effd": 19.6,
    "beta_d": 1.5,
    "beta_s": -2.5,
    "alpha_s": 1,
    "bandint_shift_LAT_93": 0,
    "bandint_shift_LAT_145": 0,
    "bandint_shift_LAT_225": 0,
    "cal_LAT_93": 1,
    "cal_LAT_145": 1,
    "cal_LAT_225": 1,
    "calG_all": 1,
    "alpha_LAT_93": 0,
    "alpha_LAT_145": 0,
    "alpha_LAT_225": 0,
}

chi2s = {
    "tt": 921.1193736181,
    "te-et": 1376.4486388824,
    "ee": 850.1799079718,
    "tt-ee": 1770.4064799837,
    "tt-te-et": 2292.1605687063,
    "te-et-ee": 2222.2221593629,
    "tt-te-et-ee": 3139.4980031738,
}
pre = "LAT_simu_sacc_"

# Lensed D_ell in muK^2 for ell = 0..9002, made with CAMB 2.0.0 for cosmo_params using
# lmax=9002 and lens_potential_accuracy=1 (not accurate enough for data analysis). Stored so
# that the reference chi2 do not depend on the CAMB version.
cls_file = os.path.join(os.path.dirname(__file__), "test_cls.npz")


def load_cls():
    with np.load(cls_file) as data:
        return dict(data)


class StoredCls(Theory):
    """Theory that returns the stored C_ell instead of calculating them."""

    params = dict.fromkeys(cosmo_params)

    def calculate(self, state, want_derived=True, **params_values_dict):
        assert params_values_dict == cosmo_params, "no stored C_ell for these parameters"

    def must_provide(self, **requirements):
        self.lmax = max(requirements["Cl"].values())

    def get_can_provide(self):
        return ["Cl"]

    def get_Cl(self, ell_factor=False, units="FIRASmuK2"):
        assert ell_factor and units == "FIRASmuK2"
        # only up to the multipole requested, so that asking for too few shows up
        cls = {k: v[: self.lmax + 1] for k, v in load_cls().items()}
        assert len(cls["tt"]) == self.lmax + 1, "not enough stored C_ell"
        return cls | {"ell": np.arange(self.lmax + 1)}


class MFLikeTest(unittest.TestCase):
    def setUp(self):
        install({"likelihood": {"mflike.TTTEEE": None}}, path=packages_path)

    def test_mflike(self):
        from mflike import TTTEEE, BandpowerForeground

        nuisance_params = nuisance_params_common | TT_nuis_params | pol_nuis_params
        fg_params = common_fg_params | TT_fg_params | TE_fg_params | EE_fg_params
        nuis_params = nuisance_params | fg_params

        cl_dict = load_cls()
        for select, chi2 in chi2s.items():
            my_mflike = TTTEEE(
                {
                    "packages_path": packages_path,
                    "input_file": pre + "00000.fits",
                    "cov_Bbl_file": "data_sacc_w_covar_and_Bbl.fits",
                    "defaults": {
                        "polarizations": select.upper().split("-"),
                        "scales": {
                            "TT": [30, 9000],
                            "TE": [30, 9000],
                            "ET": [30, 9000],
                            "EE": [30, 9000],
                        },
                        "symmetrize": False,
                    },
                    "params": nuisance_params,
                }
            )
            fg = BandpowerForeground(my_mflike.get_fg_requirements())
            fg_totals = fg.get_foreground_model_totals(**nuis_params)

            loglike = my_mflike.loglike(cl_dict, fg_totals, **nuis_params)
            self.assertAlmostEqual(-2 * (loglike - my_mflike.logp_const), chi2, 2)

    def test_cobaya_TT(self):
        nuisance_params = nuisance_params_common | TT_nuis_params
        fg_params = common_fg_params | TT_fg_params
        nuis_params = nuisance_params | fg_params

        info = {
            "likelihood": {
                "mflike.TT": {
                    "input_file": pre + "00000.fits",
                    "cov_Bbl_file": "data_sacc_w_covar_and_Bbl.fits",
                    "params": nuisance_params,
                },
            },
            "theory": {
                "cls": StoredCls,
                "mflike.BandpowerForeground": {"requested_cls": ["tt"], "params": fg_params},
            },
            "params": cosmo_params | nuis_params,
            "packages_path": packages_path,
        }

        model = get_model(info)
        my_mflike = model.likelihood["mflike.TT"]
        chi2 = -2 * (model.loglike(nuis_params, return_derived=False) - my_mflike.logp_const)
        self.assertAlmostEqual(chi2, chi2s["tt"], 2)

    def test_cobaya_TE(self):
        nuisance_params = nuisance_params_common | TT_nuis_params | pol_nuis_params
        fg_params = common_fg_params | TE_fg_params
        nuis_params = nuisance_params | fg_params

        info = {
            "likelihood": {
                "mflike.TE": {
                    "input_file": pre + "00000.fits",
                    "cov_Bbl_file": "data_sacc_w_covar_and_Bbl.fits",
                    "params": nuisance_params,
                },
            },
            "theory": {
                "cls": StoredCls,
                "mflike.BandpowerForeground": {"requested_cls": ["te"], "params": fg_params},
            },
            "params": cosmo_params | nuis_params,
            "packages_path": packages_path,
        }

        model = get_model(info)
        my_mflike = model.likelihood["mflike.TE"]
        chi2 = -2 * (model.loglike(nuis_params, return_derived=False) - my_mflike.logp_const)
        self.assertAlmostEqual(chi2, chi2s["te-et"], 2)

    def test_cobaya_EE(self):
        nuisance_params = nuisance_params_common | pol_nuis_params
        fg_params = common_fg_params | EE_fg_params
        nuis_params = nuisance_params | fg_params

        info = {
            "likelihood": {
                "mflike.EE": {
                    "input_file": pre + "00000.fits",
                    "cov_Bbl_file": "data_sacc_w_covar_and_Bbl.fits",
                    "params": nuisance_params,
                },
            },
            "theory": {
                "cls": StoredCls,
                "mflike.BandpowerForeground": {"requested_cls": ["ee"], "params": fg_params},
            },
            "params": cosmo_params | nuis_params,
            "packages_path": packages_path,
            "debug": True,
        }
        for _ in (False, True):
            model = get_model(info)
            my_mflike = model.likelihood["mflike.EE"]
            chi2 = -2 * (model.loglike(nuis_params, return_derived=False) - my_mflike.logp_const)
            self.assertAlmostEqual(chi2, chi2s["ee"], 2)
            info["theory"].pop("mflike.BandpowerForeground", None)
            info["theory"]["mflike.EEForeground"] = None

    def test_cobaya_TT_EE(self):
        nuisance_params = nuisance_params_common | TT_nuis_params | pol_nuis_params
        fg_params = common_fg_params | TT_fg_params | EE_fg_params
        nuis_params = nuisance_params | fg_params

        info = {
            "likelihood": {
                "mflike.TTEE": {
                    "input_file": pre + "00000.fits",
                    "cov_Bbl_file": "data_sacc_w_covar_and_Bbl.fits",
                    "params": nuisance_params,
                },
            },
            "theory": {
                "cls": StoredCls,
                "mflike.BandpowerForeground": {"requested_cls": ["tt", "ee"], "params": fg_params},
            },
            "params": cosmo_params | nuis_params,
            "packages_path": packages_path,
        }

        model = get_model(info)
        my_mflike = model.likelihood["mflike.TTEE"]
        chi2 = -2 * (model.loglike(nuis_params, return_derived=False) - my_mflike.logp_const)
        self.assertAlmostEqual(chi2, chi2s["tt-ee"], 2)

    def test_cobaya_TT_TE(self):
        nuisance_params = nuisance_params_common | TT_nuis_params | pol_nuis_params
        fg_params = common_fg_params | TT_fg_params | TE_fg_params
        nuis_params = nuisance_params | fg_params

        info = {
            "likelihood": {
                "mflike.TTTE": {
                    "input_file": pre + "00000.fits",
                    "cov_Bbl_file": "data_sacc_w_covar_and_Bbl.fits",
                    "params": nuisance_params,
                },
            },
            "theory": {
                "cls": StoredCls,
                "mflike.BandpowerForeground": {"requested_cls": ["tt", "te"], "params": fg_params},
            },
            "params": cosmo_params | nuis_params,
            "packages_path": packages_path,
        }

        model = get_model(info)
        my_mflike = model.likelihood["mflike.TTTE"]
        chi2 = -2 * (model.loglike(nuis_params, return_derived=False) - my_mflike.logp_const)
        self.assertAlmostEqual(chi2, chi2s["tt-te-et"], 2)

    def test_cobaya_TE_EE(self):
        nuisance_params = nuisance_params_common | TT_nuis_params | pol_nuis_params
        fg_params = common_fg_params | TE_fg_params | EE_fg_params
        nuis_params = nuisance_params | fg_params

        info = {
            "likelihood": {
                "mflike.TEEE": {
                    "input_file": pre + "00000.fits",
                    "cov_Bbl_file": "data_sacc_w_covar_and_Bbl.fits",
                    "params": nuisance_params,
                },
            },
            "theory": {
                "cls": StoredCls,
                "mflike.BandpowerForeground": {"requested_cls": ["te", "ee"], "params": fg_params},
            },
            "params": cosmo_params | nuis_params,
            "packages_path": packages_path,
        }

        model = get_model(info)
        my_mflike = model.likelihood["mflike.TEEE"]
        chi2 = -2 * (model.loglike(nuis_params, return_derived=False) - my_mflike.logp_const)
        self.assertAlmostEqual(chi2, chi2s["te-et-ee"], 2)

    def test_cobaya_TTTEEE(self):
        nuisance_params = nuisance_params_common | TT_nuis_params | pol_nuis_params
        fg_params = common_fg_params | TT_fg_params | TE_fg_params | EE_fg_params
        nuis_params = nuisance_params | fg_params

        info = {
            "likelihood": {
                "mflike.TTTEEE": {
                    "input_file": pre + "00000.fits",
                    "cov_Bbl_file": "data_sacc_w_covar_and_Bbl.fits",
                    "params": nuisance_params,
                },
            },
            "theory": {
                "cls": StoredCls,
                "mflike.BandpowerForeground": {"params": fg_params},
            },
            "params": cosmo_params | nuis_params,
            "packages_path": packages_path,
        }

        model = get_model(info)
        my_mflike = model.likelihood["mflike.TTTEEE"]
        chi2 = -2 * (model.loglike(nuis_params, return_derived=False) - my_mflike.logp_const)
        self.assertAlmostEqual(chi2, chi2s["tt-te-et-ee"], 2)

    def test_camb(self):
        """
        End to end with CAMB at its default accuracy. The tolerance allows for differences
        between CAMB versions (2.0.0 to 2.1.0 agree to 0.3).
        """
        nuisance_params = nuisance_params_common | TT_nuis_params | pol_nuis_params
        fg_params = common_fg_params | TT_fg_params | TE_fg_params | EE_fg_params
        nuis_params = nuisance_params | fg_params

        info = {
            "likelihood": {
                "mflike.TTTEEE": {
                    "input_file": pre + "00000.fits",
                    "cov_Bbl_file": "data_sacc_w_covar_and_Bbl.fits",
                    "params": nuisance_params,
                },
            },
            "theory": {
                "camb": None,
                "mflike.BandpowerForeground": {"params": fg_params},
            },
            "params": cosmo_params | nuis_params,
            "packages_path": packages_path,
        }

        model = get_model(info)
        my_mflike = model.likelihood["mflike.TTTEEE"]
        chi2 = -2 * (model.loglike(nuis_params, return_derived=False) - my_mflike.logp_const)
        self.assertAlmostEqual(chi2, 3126.0, delta=1)

    def test_top_hat_bandpasses(self):
        nuisance_params = nuisance_params_common | TT_nuis_params | pol_nuis_params
        fg_params = common_fg_params | TT_fg_params | TE_fg_params | EE_fg_params
        nuis_params = nuisance_params | fg_params

        params = nuis_params | {
            k: {"prior": {"min": 0.9 * v, "max": 1.1 * v}}
            for k, v in nuis_params.items()
            if k.startswith("bandint_shift")
        }

        def _get_model(nsteps, bandwidth):
            info = {
                "likelihood": {
                    "mflike.TTTEEE": {
                        "input_file": pre + "00000.fits",
                        "cov_Bbl_file": "data_sacc_w_covar_and_Bbl.fits",
                        "params": nuisance_params,
                    }
                },
                "theory": {
                    "cls": StoredCls,
                    "mflike.BandpowerForeground": {
                        "top_hat_band": {
                            "nsteps": nsteps,
                            "bandwidth": bandwidth,
                        },
                        "params": fg_params,
                    },
                },
                "params": {**cosmo_params, **params},
                "packages_path": packages_path,
            }

            _model = get_model(info)
            return _model, _model.likelihood["mflike.TTTEEE"].logp_const

        #  top hat band
        self.model1, logp_const = _get_model(nsteps=1, bandwidth=0)

        # 10 integrationn points and 10% of central frequency value
        self.model2, logp_const = _get_model(nsteps=10, bandwidth=0.1)

        # chi2 reference results for the different models and different bandshifts
        chi2s = {
            "model1": [4611.7466990738, 4926.7402582227, 92890.7501973268],
            "model2": [3733.0267304408, 6031.9013093257, 103594.9485399119],
        }

        for model, chi2 in chi2s.items():
            for i, bandshift in enumerate([0.0, 1.0, 5.0]):
                new_params = {
                    **params,
                    **{par: bandshift for par in params.keys() if par.startswith("bandint_shift")},
                }
                chi2_mflike = -2 * (
                    getattr(self, model).loglike(new_params, return_derived=False) - logp_const
                )
                self.assertAlmostEqual(chi2_mflike, chi2[i], 1)

    def test_Gaussian_chromatic_beams(self):
        nuisance_params = nuisance_params_common | TT_nuis_params | pol_nuis_params
        fg_params = common_fg_params | TT_fg_params | TE_fg_params | EE_fg_params
        nuis_params = nuisance_params | fg_params

        # generating the data products needed
        test_path = os.path.dirname(__file__)
        import subprocess

        subprocess.run(
            "python "
            + os.path.join(test_path, "../../scripts/generate_beams_w_bandpass_shifts.py"),
            shell=True,
            check=True,
        )

        info = {
            "likelihood": {
                "mflike.TTTEEE": {
                    "input_file": pre + "00000.fits",
                    "cov_Bbl_file": "data_sacc_w_covar_and_Bbl.fits",
                    "params": nuisance_params,
                },
            },
            "theory": {
                "cls": StoredCls,
                "mflike.BandpowerForeground": {
                    "beam_profile": {
                        "beam_from_file": packages_path + "/data/MFLike/v0.8/LAT_gauss_beams.yaml"
                    },
                    "params": fg_params,
                },
            },
            "params": cosmo_params | nuis_params,
            "packages_path": packages_path,
        }
        from cobaya.model import get_model

        model = get_model(info)
        my_mflike = model.likelihood["mflike.TTTEEE"]
        chi2 = -2 * (model.loglike(nuis_params, return_derived=False) - my_mflike.logp_const)
        chi2s_beam = {"tt-te-et-ee": 4273.1505324419}
        self.assertAlmostEqual(chi2, chi2s_beam["tt-te-et-ee"], 2)

        model.close()

        from copy import deepcopy

        # Let's vary values of bandint_shift parameters
        params = deepcopy(nuis_params)
        params.update(
            {
                k: {"prior": dict(min=0.9 * v, max=1.1 * v)}
                for k, v in params.items()
                if k.startswith("bandint_shift")
            }
        )

        info = {
            "likelihood": {
                "mflike.TTTEEE": {
                    "input_file": pre + "00000.fits",
                    "cov_Bbl_file": "data_sacc_w_covar_and_Bbl.fits",
                    "params": nuisance_params,
                },
            },
            "theory": {
                "cls": StoredCls,
                "mflike.BandpowerForeground": {
                    "beam_profile": {
                        "beam_from_file": packages_path + "/data/MFLike/v0.8/LAT_gauss_beams.yaml",
                        "Bandpass_shifted_beams": packages_path
                        + "/data/MFLike/v0.8/LAT_beam_bandshift.yaml",
                    },
                    "params": fg_params,
                },
            },
            "params": cosmo_params | params,
            "packages_path": packages_path,
        }

        model = get_model(info)
        logp_const = model.likelihood["mflike.TTTEEE"].logp_const

        chi2 = [4273.1505324419, 10987.1205080471, 127167.7302306381]

        for i, bandshift in enumerate([0.0, 1.0, 5.0]):
            new_params = {
                **params,
                **{par: bandshift for par in params.keys() if par.startswith("bandint_shift")},
            }

            chi2_mflike = -2 * (model.loglike(new_params, return_derived=False) - logp_const)
            self.assertAlmostEqual(chi2_mflike, chi2[i], 2)


    def test_binned_mcm_TTTEEE(self):
        nuisance_params = nuisance_params_common |  TT_nuis_params |  pol_nuis_params 
        fg_params = common_fg_params | TT_fg_params | TE_fg_params | EE_fg_params | BB_fg_params
        nuis_params = nuisance_params | fg_params
        
        info = {
            "likelihood": {
                "mflike.TTTEEE": {
                    "input_file": "data_sacc_smooth_test.fits",
                    "binned_mcm": True,
                "params": nuisance_params, 
                }, },
                    "theory": {
                        "cls": StoredCls,
                        "mflike.BandpowerForeground": {"binned_mcm": True, "params": fg_params}, 
                    },
                    "params": cosmo_params | nuis_params,
                    "packages_path": packages_path,
                }


        model = get_model(info)
        my_mflike = model.likelihood["mflike.TTTEEE"]
        chi2_mflike = -2 * (model.loglike(nuis_params, return_derived=False) - my_mflike.logp_const)
        self.assertAlmostEqual(chi2_mflike, 0., 2)

    def test_binned_mcm_EE(self):
        nuis_params = nuisance_params_common | pol_nuis_params
        fg_params = common_fg_params | EE_fg_params | BB_fg_params
        info = {
            "likelihood": {
                "mflike.EE": {
                    "input_file": "data_sacc_smooth_test.fits",
                    "binned_mcm": True,
                    "params": nuis_params
                },
            },
            "theory": {
                "cls": StoredCls,
                "mflike.BandpowerForeground": {"requested_cls": ["ee"], "binned_mcm": True},
            },
            "params": cosmo_params | nuis_params | fg_params,
            "packages_path": packages_path,
            "debug": True,
        }
        model = get_model(info)
        my_mflike = model.likelihood["mflike.EE"]
        chi2_mflike = -2 * (model.loglike(nuis_params, return_derived=False) - my_mflike.logp_const)
        self.assertAlmostEqual(chi2_mflike, 0., 2)

    def test_binned_mcm_TE(self):
        nuis_params = nuisance_params_common | pol_nuis_params
        fg_params = common_fg_params | TE_fg_params 
        info = {
            "likelihood": {
                "mflike.TE": {
                    "input_file": "data_sacc_smooth_test.fits",
                    "binned_mcm": True,
                    "params": nuis_params
                },
            },
            "theory": {
                "cls": StoredCls,
                "mflike.BandpowerForeground": {"requested_cls": ["te"], "binned_mcm": True},
            },
            "params": cosmo_params | nuis_params | fg_params,
            "packages_path": packages_path,
            "debug": True,
        }
        model = get_model(info)
        my_mflike = model.likelihood["mflike.TE"]
        chi2_mflike = -2 * (model.loglike(nuis_params, return_derived=False) - my_mflike.logp_const)
        self.assertAlmostEqual(chi2_mflike, 0., 2)

    def test_binned_mcm_TT(self):
        nuis_params = nuisance_params_common | TT_nuis_params
        fg_params = common_fg_params | TT_fg_params 
        info = {
            "likelihood": {
                "mflike.TT": {
                    "input_file": "data_sacc_smooth_test.fits",
                    "binned_mcm": True,
                    "params": nuis_params
                },
            },
            "theory": {
                "cls": StoredCls,
                "mflike.BandpowerForeground": {"requested_cls": ["tt"], "binned_mcm": True},
            },
            "params": cosmo_params | nuis_params | fg_params,
            "packages_path": packages_path,
            "debug": True,
        }
        model = get_model(info)
        my_mflike = model.likelihood["mflike.TT"]
        chi2_mflike = -2 * (model.loglike(nuis_params, return_derived=False) - my_mflike.logp_const)
        self.assertAlmostEqual(chi2_mflike, 0., 2)

    def test_binned_mcm_TTEE(self):
        nuis_params = nuisance_params_common | TT_nuis_params | pol_nuis_params
        fg_params = common_fg_params | TT_fg_params | EE_fg_params | BB_fg_params
        info = {
            "likelihood": {
                "mflike.TTEE": {
                    "input_file": "data_sacc_smooth_test.fits",
                    "binned_mcm": True,
                    "params": nuis_params
                },
            },
            "theory": {
                "cls": StoredCls,
                "mflike.BandpowerForeground": {"requested_cls": ["tt", "ee"], "binned_mcm": True},
            },
            "params": cosmo_params | nuis_params | fg_params,
            "packages_path": packages_path,
            "debug": True,
        }
        model = get_model(info)
        my_mflike = model.likelihood["mflike.TTEE"]
        chi2_mflike = -2 * (model.loglike(nuis_params, return_derived=False) - my_mflike.logp_const)
        self.assertAlmostEqual(chi2_mflike, 0., 2)

    def test_binned_mcm_TTTE(self):
        nuis_params = nuisance_params_common | TT_nuis_params | pol_nuis_params
        fg_params = common_fg_params | TT_fg_params | TE_fg_params
        info = {
            "likelihood": {
                "mflike.TTTE": {
                    "input_file": "data_sacc_smooth_test.fits",
                    "binned_mcm": True,
                    "params": nuis_params
                },
            },
            "theory": {
                "cls": StoredCls,
                "mflike.BandpowerForeground": {"requested_cls": ["tt", "te"], "binned_mcm": True},
            },
            "params": cosmo_params | nuis_params | fg_params,
            "packages_path": packages_path,
            "debug": True,
        }
        model = get_model(info)
        my_mflike = model.likelihood["mflike.TTTE"]
        chi2_mflike = -2 * (model.loglike(nuis_params, return_derived=False) - my_mflike.logp_const)
        self.assertAlmostEqual(chi2_mflike, 0., 2)

    def test_binned_mcm_TEEE(self):
        nuis_params = nuisance_params_common | TT_nuis_params | pol_nuis_params
        fg_params = common_fg_params | TE_fg_params | EE_fg_params | BB_fg_params
        info = {
            "likelihood": {
                "mflike.TEEE": {
                    "input_file": "data_sacc_smooth_test.fits",
                    "binned_mcm": True,
                    "params": nuis_params
                },
            },
            "theory": {
                "cls": StoredCls,
                "mflike.BandpowerForeground": {"requested_cls": ["te", "ee"], "binned_mcm": True},
            },
            "params": cosmo_params | nuis_params | fg_params,
            "packages_path": packages_path,
            "debug": True,
        }
        model = get_model(info)
        my_mflike = model.likelihood["mflike.TEEE"]
        chi2_mflike = -2 * (model.loglike(nuis_params, return_derived=False) - my_mflike.logp_const)
        self.assertAlmostEqual(chi2_mflike, 0., 2)
