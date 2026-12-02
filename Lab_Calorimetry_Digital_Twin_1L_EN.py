# -*- coding: utf-8 -*-
"""
===============================================================================
 1 L BENCH-SCALE CALORIMETRIC REACTOR DIGITAL TWIN
 Acid-Base Neutralization, CO2 Foam Hydrodynamics & Marangoni Collapse
 Author: Dr. Abissaid Martínez Séptimo
===============================================================================

Interactive bench-scale chemical engineering digital twin modeling acid-base
neutralization calorimetry, truncated-cone vessel hydrodynamics, CO2 foam
expansion/overflow, Marangoni antifoam collapse, and external heat transfer:

  • System A — Thin-Wall PP Cup (1:1 Acetic Acid 5.0% + NaHCO3):
    Monoprotic equimolar neutralization in a thin-wall polypropylene vessel
    (e = 0.35 mm, k = 0.22 W/m·K) with selectable external thermal baths:
    Ice-Water Bath (0 °C), Ambient Lab Air (25 °C), or Warm Water Bath (38 °C).

  • System B — Quasi-Adiabatic EPS Cup (1:3 Citric Acid 5.5% + NaHCO3):
    Triprotic neutralization in an expanded polystyrene vessel with lid
    (e = 3.0 mm, k = 0.033 W/m·K, 57× higher conductive resistance than PP),
    inline pulp filtration toggle, and thermogravimetric CO2 mass-loss tracking.

  • Visualization Modes:
    1. Split View (2D Meridional CFD + Synchronized Live 1D Calibration Curves)
    2. 3D Particle Twin (Translucent/Insulated Conical Shell + Swirling Tracers)
    3. 2D Meridional CFD (Curvilinear Truncated-Cone Temperature/Conversion Map)
===============================================================================
"""

import sys
import time
import copy
import math
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from matplotlib.patches import Rectangle, Polygon
import matplotlib.colors as mcolors
import matplotlib.cm as mcm

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# =====================================================================
# DARK SCIENTIFIC THEME PALETTE & MATPLOTLIB DEFAULTS
# =====================================================================
PALETTE = {
    "bg_deep": "#0b1120",
    "bg_main": "#0f172a",
    "bg_panel": "#1e293b",
    "bg_elev": "#334155",
    "border": "#475569",
    "text_hi": "#f8fafc",
    "text_mid": "#cbd5e1",
    "text_dim": "#94a3b8",
    "cyan": "#38bdf8",
    "cyan_btn": "#0284c7",
    "emerald": "#10b981",
    "emerald_btn": "#059669",
    "amber": "#f59e0b",
    "amber_btn": "#d97706",
    "violet": "#8b5cf6",
    "violet_btn": "#7c3aed",
    "red": "#ef4444",
    "red_btn": "#dc2626",
    "red_bg": "#450a0a",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 8.0,
    "figure.autolayout": False,
    "axes.facecolor": "#111827",
    "figure.facecolor": "#0f172a",
    "axes.edgecolor": "#475569",
    "axes.labelcolor": "#e2e8f0",
    "xtick.color": "#cbd5e1",
    "ytick.color": "#cbd5e1",
    "text.color": "#f8fafc",
})


def _add_dark_toolbar(canvas, parent):
    """Adds a compact, dark-styled Matplotlib navigation toolbar."""
    bar_wrap = tk.Frame(parent, bg=PALETTE["bg_main"])
    bar_wrap.pack(side=tk.BOTTOM, fill=tk.X)
    toolbar = NavigationToolbar2Tk(canvas, bar_wrap, pack_toolbar=False)
    try:
        toolbar.config(background=PALETTE["bg_main"])
        for child in toolbar.winfo_children():
            try:
                child.config(background=PALETTE["bg_main"], fg=PALETTE["text_mid"])
            except Exception:
                pass
    except Exception:
        pass
    toolbar.update()
    toolbar.pack(side=tk.LEFT, fill=tk.X)
    return toolbar


# =====================================================================
# CALIBRATED VESSEL WALL THERMAL & GEOMETRIC PROPERTIES
# =====================================================================
VESSEL_MATERIALS = {
    "Thin-Wall PP": {
        "U_ice": 283.21,        # W/(m²·K) in Ice-Water Bath (0 °C)
        "U_air": 20.0,          # W/(m²·K) in Ambient Lab Air (25 °C)
        "U_warm": 150.0,        # W/(m²·K) in Warm Water Bath (38 °C)
        "Cp_cup": 1.80,         # J/(g·°C) polypropylene specific heat
        "m_cup": 9.0,           # g empty cup mass
        "k_therm": 0.22,        # W/(m·K) thermal conductivity
        "wall_m": 0.00035,      # 0.35 mm wall thickness
        "R_cond": 0.001591,     # (m²·K)/W conductive wall resistance
        "H_cup_cm": 14.5,       # 14.5 cm nominal 1,000 mL cup height
        "R_bot_cm": 4.15,       # 4.15 cm bottom inner radius
        "R_top_cm": 5.20,       # 5.20 cm top mouth inner radius
        "alpha": 0.0724138,     # axial taper (R_top - R_bot) / H_cup
        "description": (
            "Thin-Wall Polypropylene (PP): 1 L truncated-cone cup with rim "
            "(H = 14.5 cm, R_bot = 4.15 cm, R_top = 5.20 cm, e = 0.35 mm, k = 0.22 W/m·K)."
        ),
    },
    "Insulated EPS": {
        "U_ice": 11.85,         # W/(m²·K) in Ice-Water Bath (0 °C)
        "U_air": 5.5,           # W/(m²·K) in Ambient Lab Air (25 °C)
        "U_warm": 8.0,          # W/(m²·K) in Warm Water Bath (38 °C)
        "Cp_cup": 1.30,         # J/(g·°C) expanded polystyrene specific heat
        "m_cup": 12.0,          # g empty cup + lid mass
        "k_therm": 0.033,       # W/(m·K) EPS thermal conductivity
        "wall_m": 0.003,        # 3.0 mm insulating wall thickness
        "R_cond": 0.090909,     # (m²·K)/W conductive wall resistance (57× PP)
        "H_cup_cm": 15.0,       # 15.0 cm nominal 1,000 mL cup height
        "R_bot_cm": 4.10,       # 4.10 cm bottom inner radius
        "R_top_cm": 5.12,       # 5.12 cm top mouth inner radius
        "alpha": 0.0680000,     # axial taper (R_top - R_bot) / H_cup
        "description": (
            "Expanded Polystyrene (EPS): 1 L quasi-adiabatic cup with insulating lid "
            "(H = 15.0 cm, R_bot = 4.10 cm, R_top = 5.12 cm, e = 3.0 mm, k = 0.033 W/m·K)."
        ),
    },
}


# =====================================================================
# CALIBRATED BENCH-SCALE REFERENCE DATASETS (SYSTEM A & SYSTEM B)
# =====================================================================
CALIBRATED_LAB_DATA = {
    "SysA_Exp1_Hydrodynamics_PP": {
        "V_vaso": 1000.0,
        "C_vin": 0.05,
        "M_ac": 60.052,
        "w_bic": 0.99,
        "M_bic": 84.007,
        "R": 0.082057,
        "P": 1.0,
        "A_trans": 66.5,
        "H_vaso": 14.5,
        "R_inf": 4.15,
        "R_sup": 5.20,
        "alpha": 0.0724138,
        "T_amb": 25.0,
        "m_vaso": 9.0,
        "V_vin": 100.0,
        "m_bic": 10.0,
        "H_0": 1.5,
        "H_max": 6.77,
        "t_rxn": 25.0,
        "V_ap_max": 450.0,
        "n_ac0": 0.083261,
        "n_bic0": 0.117847,
        "pct_exceso": 41.54,
        "n_CO2": 0.083261,
        "V_gas": 2037.01,
        "Q_gas": 81.48,
        "E_f": 4.50,
        "V_espuma": 350.0,
        "eps_g": 0.7778,
        "V_headspace": 550.0,
        "H_libre": 7.73,
        "estado": "SAFE CONTAINMENT",
    },
    "SysA_Exp2_Cooling_PP": {
        "T_ext": 0.0,
        "m_agua": 100.0,
        "Cp_agua": 4.184,
        "Cp_PP": 1.80,
        "A": 0.00993,
        "e_PP": 0.00035,
        "k_PP": 0.22,
        "m_vaso": 9.0,
        "T_0": 25.0,
        "mCp_ef": 434.60,
        "m": -0.006471,
        "tau_hielo": 154.54,
        "U_hielo": 283.21,
        "R_cond_PP": 0.001591,
        "serie_tiempo": [(0, 25.0), (180, 7.8)],
    },
    "SysA_Exp3_Calorimetry_PP": {
        "m_CO2_teor": 3.664,
        "dH_rxn": 28500.0,
        "n_ac0": 0.08326,
        "Cp_sol": 4.05,
        "Cp_PP": 1.80,
        "U_aire": 20.0,
        "A": 0.0101,
        "lambda_vap": 2440.0,
        "t_rxn": 25.0,
        "T_0": 25.0,
        "m_vaso": 9.0,
        "m_inicial": 119.5,
        "m_final": 115.8,
        "dm_exp": 3.70,
        "eta_grav": 100.98,
        "m_evap": 0.036,
        "m_mezcla": 106.8,
        "mCp_ef": 448.74,
        "T_min": 19.55,
        "dT_neto_exp": 5.45,
        "Q_rxn_exp": 2445.63,
        "Q_rxn_teor": 2372.91,
        "dT_ad": 5.29,
        "Q_aire": 13.76,
        "Q_evap": -87.84,
        "tau_aire": 2221.49,
        "serie_tiempo": [
            (0, 25.0), (5, 23.65), (10, 22.4), (15, 21.3), (20, 20.35),
            (25, 19.55), (30, 19.56), (60, 19.64), (90, 19.71), (120, 19.78),
            (150, 19.85), (180, 19.92), (240, 20.04), (300, 20.15),
        ],
    },
    "SysB_Exp1_Triprotic_EPS": {
        "V_reactor": 1000.0,
        "C_cit": 0.055,
        "M_cit": 192.124,
        "nu_bic_cit": 3.0,
        "w_bic": 0.99,
        "M_bic": 84.007,
        "R": 0.082057,
        "P": 1.0,
        "H_reactor": 15.0,
        "R_inf": 4.10,
        "R_sup": 5.12,
        "alpha": 0.0680000,
        "e_EPS": 0.30,
        "T_amb": 25.0,
        "m_vaso_EPS": 12.0,
        "V_jugo": 100.0,
        "m_bic": 10.0,
        "H_0": 1.9,
        "H_max": 7.2,
        "t_rxn": 28.0,
        "V_ap_max": 480.0,
        "n_cit0": 0.028627,
        "n_bic_req": 0.085882,
        "n_bic0": 0.117847,
        "pct_exceso": 37.22,
        "n_CO2": 0.085882,
        "V_gas": 2101.13,
        "V_dot_gas": 75.04,
        "E_f": 4.80,
        "V_espuma": 380.0,
        "eps_g": 0.7917,
        "V_headspace": 520.0,
        "H_libre": 7.8,
        "estado": "SAFE CONTAINMENT",
    },
    "SysB_Exp2_Insulation_EPS": {
        "T_ext": 0.0,
        "m_agua": 100.0,
        "Cp_agua": 4.184,
        "Cp_EPS": 1.30,
        "A": 0.01018,
        "e_EPS": 0.003,
        "k_EPS": 0.033,
        "m_unicel": 12.0,
        "T_0": 25.0,
        "mCp_ef": 434.00,
        "m": -0.000278,
        "tau_unicel": 3598.52,
        "U_unicel": 11.85,
        "R_cond_EPS": 0.090909,
        "R_ratio": 57.14,
        "tau_ratio": 23.27,
        "abatimiento_U": 95.81,
        "serie_tiempo": [
            (0, 25.0), (30, 24.8), (60, 24.6), (90, 24.4), (120, 24.2),
            (150, 24.0), (180, 23.8), (210, 23.6), (240, 23.4), (270, 23.2), (300, 23.0),
        ],
    },
    "SysB_Exp3_Calorimetry_EPS": {
        "m_CO2_teor": 3.780,
        "n_cit0": 0.02863,
        "dH_rxn_cit": 64200.0,
        "Cp_sol": 3.98,
        "Cp_EPS": 1.30,
        "U_unicel_aire": 5.5,
        "A": 0.0102,
        "t_rxn": 28.0,
        "lambda_vap": 2440.0,
        "T_0": 25.0,
        "m_unicel": 12.0,
        "m_inicial": 124.5,
        "m_final": 120.68,
        "dm_exp": 3.82,
        "eta_grav": 101.06,
        "m_evap": 0.040,
        "m_sol": 108.68,
        "mCp_ef": 448.15,
        "T_min": 20.70,
        "dT_neto_exp": 4.30,
        "Q_rxn_exp": 1927.03,
        "Q_rxn_teor": 1838.05,
        "Q_dot_rxn": 65.64,
        "dT_ad": 4.10,
        "Q_aire": 3.38,
        "Q_evap": -97.60,
        "tau_unicel_aire": 7988.35,
        "serie_tiempo": [
            (0, 25.0), (5, 24.2), (10, 23.4), (15, 22.6), (20, 21.9),
            (25, 21.15), (28, 20.70), (30, 20.71), (60, 20.75), (120, 20.80),
            (180, 20.90), (240, 21.00), (300, 21.10),
        ],
    },
}


# =====================================================================
# TRUNCATED-CONE GEOMETRIC & HYDRODYNAMIC MODEL
# =====================================================================
class TruncatedConeGeometry:
    """
    Exact analytical geometry for a truncated-cone calorimetric vessel:
      • R_bot_cm: Bottom inner radius [cm]
      • R_top_cm: Top mouth inner radius [cm]
      • H_cup_cm: Total vessel height [cm]
      • alpha   : Axial taper = (R_top - R_bot) / H_cup [-]
    """

    def __init__(self, system_key="reactor_a", V_cup_total_mL=1000.0):
        self.system_key = system_key
        self.V_cup_total_mL = float(V_cup_total_mL)

        if system_key == "reactor_a":
            H_base, R_bot_base, R_top_base = 14.5, 4.15, 5.20
            self.wall_cm = 0.035
            self.material_name = "Thin-Wall PP"
        else:
            H_base, R_bot_base, R_top_base = 15.0, 4.10, 5.12
            self.wall_cm = 0.30
            self.material_name = "Insulated EPS"

        scale = (self.V_cup_total_mL / 1000.0) ** (1.0 / 3.0) if self.V_cup_total_mL > 0 else 1.0
        self.H_vaso_cm = H_base * scale
        self.R_inf_cm = R_bot_base * scale
        self.R_sup_cm = R_top_base * scale
        self.alpha = (self.R_sup_cm - self.R_inf_cm) / max(self.H_vaso_cm, 1e-4)

        self.H_vaso_m = self.H_vaso_cm / 100.0
        self.R_inf_m = self.R_inf_cm / 100.0
        self.R_sup_m = self.R_sup_cm / 100.0
        self.D_inf_cm = 2.0 * self.R_inf_cm
        self.D_sup_cm = 2.0 * self.R_sup_cm
        self.D_medio_cm = 0.5 * (self.D_inf_cm + self.D_sup_cm)
        self.D_medio_m = self.D_medio_cm / 100.0

    def R_z_cm(self, z_cm):
        z_safe = np.clip(z_cm, 0.0, self.H_vaso_cm * 2.5)
        return self.R_inf_cm + self.alpha * z_safe

    def R_z_m(self, z_m):
        z_safe = np.clip(z_m, 0.0, self.H_vaso_m * 2.5)
        return self.R_inf_m + self.alpha * z_safe

    def volume_up_to_h_mL(self, h_cm):
        h_safe = np.clip(h_cm, 0.0, self.H_vaso_cm * 2.5)
        R_h = self.R_z_cm(h_safe)
        return (np.pi * h_safe / 3.0) * (self.R_inf_cm**2 + self.R_inf_cm * R_h + R_h**2)

    def height_from_volume_cm(self, V_mL):
        V_safe = max(float(V_mL), 0.0)
        if V_safe <= 1e-9:
            return 0.0
        if abs(self.alpha) < 1e-7:
            return V_safe / (np.pi * (self.R_inf_cm ** 2))
        R_cubed = (self.R_inf_cm ** 3) + (3.0 * self.alpha * V_safe) / np.pi
        R_h = R_cubed ** (1.0 / 3.0)
        return float((R_h - self.R_inf_cm) / self.alpha)

    def wetted_area_m2(self, V_liq_mL):
        V_safe = max(float(V_liq_mL), 0.0)
        if V_safe <= 1e-9:
            return float(np.pi * (self.R_inf_m ** 2))
        h_cm = self.height_from_volume_cm(V_safe)
        R_h_cm = self.R_z_cm(h_cm)
        dR = R_h_cm - self.R_inf_cm
        gen_cm = math.sqrt(h_cm**2 + dR**2)
        a_base_cm2 = np.pi * (self.R_inf_cm ** 2)
        a_lat_cm2 = np.pi * (self.R_inf_cm + R_h_cm) * gen_cm
        return float((a_base_cm2 + a_lat_cm2) * 1e-4)


def recalculate_calorimetry_sheet(data):
    """Recalculates all stoichiometry, hydrodynamic, and calorimetry equations."""
    # System A — Hydrodynamics (PP)
    d1 = data["SysA_Exp1_Hydrodynamics_PP"]
    geom_pp = TruncatedConeGeometry("reactor_a", d1.get("V_vaso", 1000.0))
    d1["R_inf"] = geom_pp.R_inf_cm
    d1["R_sup"] = geom_pp.R_sup_cm
    d1["H_vaso"] = geom_pp.H_vaso_cm
    d1["alpha"] = geom_pp.alpha
    d1["A_trans_media"] = d1["V_vaso"] / max(d1["H_vaso"], 1e-4)
    d1["H_0_geom"] = geom_pp.height_from_volume_cm(d1["V_vin"])
    d1["H_max_geom"] = geom_pp.height_from_volume_cm(d1["V_ap_max"])
    d1["A_mojada_geom"] = geom_pp.wetted_area_m2(d1["V_vin"])

    d1["n_ac0"] = (d1["V_vin"] * d1["C_vin"]) / d1["M_ac"]
    d1["n_bic0"] = (d1["m_bic"] * d1["w_bic"]) / d1["M_bic"]
    d1["pct_exceso"] = ((d1["n_bic0"] - d1["n_ac0"]) / d1["n_ac0"]) * 100.0 if d1["n_ac0"] > 0 else 0.0
    d1["n_CO2"] = min(d1["n_ac0"], d1["n_bic0"])
    d1["V_gas"] = (d1["n_CO2"] * d1["R"] * (d1["T_amb"] + 273.15) / d1["P"]) * 1000.0
    t_rxn1 = max(d1["t_rxn"], 0.1)
    d1["Q_gas"] = d1["V_gas"] / t_rxn1
    v_vin1 = max(d1["V_vin"], 0.1)
    d1["E_f"] = d1["V_ap_max"] / v_vin1
    d1["V_espuma"] = max(0.0, d1["V_ap_max"] - d1["V_vin"])
    v_ap_max1 = max(d1["V_ap_max"], 0.1)
    d1["eps_g"] = max(0.0, (d1["V_ap_max"] - d1["V_vin"]) / v_ap_max1)
    d1["V_headspace"] = d1["V_vaso"] - d1["V_ap_max"]
    d1["H_libre"] = d1["H_vaso"] - d1["H_max"]
    d1["estado"] = "SAFE CONTAINMENT" if d1["V_ap_max"] <= d1["V_vaso"] else "FOAM OVERFLOW"

    # System A — Cooling (PP)
    d2 = data["SysA_Exp2_Cooling_PP"]
    d2["mCp_ef"] = (d2["m_agua"] * d2["Cp_agua"]) + (d2["m_vaso"] * d2["Cp_PP"])
    st2 = d2.get("serie_tiempo", [(0, 25.0), (180, 7.8)])
    if len(st2) >= 2 and st2[-1][0] > 0 and st2[-1][1] > d2["T_ext"]:
        theta0 = st2[0][1] - d2["T_ext"]
        theta_fin = st2[-1][1] - d2["T_ext"]
        t_fin = st2[-1][0]
        if theta0 > 0 and theta_fin > 0 and t_fin > 0:
            d2["m"] = np.log(theta_fin / theta0) / t_fin
            d2["tau_hielo"] = -1.0 / d2["m"]
            d2["U_hielo"] = d2["mCp_ef"] / (d2["tau_hielo"] * d2["A"])
    d2["R_cond_PP"] = d2["e_PP"] / d2["k_PP"]

    # System A — Calorimetry (PP)
    d3 = data["SysA_Exp3_Calorimetry_PP"]
    d3["m_CO2_teor"] = d1["n_CO2"] * 44.01
    d3["dm_exp"] = d3["m_inicial"] - d3["m_final"]
    d3["eta_grav"] = (d3["dm_exp"] / d3["m_CO2_teor"]) * 100.0 if d3["m_CO2_teor"] > 0 else 0.0
    d3["m_evap"] = max(0.0, d3["dm_exp"] - d3["m_CO2_teor"])
    d3["m_mezcla"] = max(1.0, d3["m_inicial"] - d3["m_vaso"] - d3["dm_exp"])
    d3["mCp_ef"] = (d3["m_mezcla"] * d3["Cp_sol"]) + (d3["m_vaso"] * d3["Cp_PP"])
    st3 = d3.get("serie_tiempo", [])
    if st3:
        d3["T_min"] = min(p[1] for p in st3)
    d3["dT_neto_exp"] = d3["T_0"] - d3["T_min"]
    d3["Q_rxn_exp"] = d3["mCp_ef"] * d3["dT_neto_exp"]
    d3["Q_rxn_teor"] = d1["n_CO2"] * d3["dH_rxn"]
    d3["dT_ad"] = d3["Q_rxn_teor"] / d3["mCp_ef"] if d3["mCp_ef"] > 0 else 0.0
    d3["Q_aire"] = d3["U_aire"] * d3["A"] * (d3["dT_neto_exp"] / 2.0) * d3["t_rxn"]
    d3["Q_evap"] = -d3["m_evap"] * d3["lambda_vap"]
    d3["tau_aire"] = d3["mCp_ef"] / (d3["U_aire"] * d3["A"]) if (d3["U_aire"] * d3["A"]) > 0 else 0.0

    # System B — Triprotic Hydrodynamics (EPS)
    d4 = data["SysB_Exp1_Triprotic_EPS"]
    geom_eps = TruncatedConeGeometry("reactor_b", d4.get("V_reactor", 1000.0))
    d4["R_inf"] = geom_eps.R_inf_cm
    d4["R_sup"] = geom_eps.R_sup_cm
    d4["H_reactor"] = geom_eps.H_vaso_cm
    d4["H_vaso"] = geom_eps.H_vaso_cm
    d4["alpha"] = geom_eps.alpha
    d4["A_trans_media"] = d4["V_reactor"] / max(d4["H_vaso"], 1e-4)
    d4["H_0_geom"] = geom_eps.height_from_volume_cm(d4["V_jugo"])
    d4["H_max_geom"] = geom_eps.height_from_volume_cm(d4["V_ap_max"])
    d4["A_mojada_geom"] = geom_eps.wetted_area_m2(d4["V_jugo"])

    d4["n_cit0"] = (d4["V_jugo"] * d4["C_cit"]) / d4["M_cit"]
    d4["n_bic_req"] = d4["nu_bic_cit"] * d4["n_cit0"]
    d4["n_bic0"] = (d4["m_bic"] * d4["w_bic"]) / d4["M_bic"]
    d4["pct_exceso"] = ((d4["n_bic0"] - d4["n_bic_req"]) / d4["n_bic_req"]) * 100.0 if d4["n_bic_req"] > 0 else 0.0
    d4["n_CO2"] = min(d4["nu_bic_cit"] * d4["n_cit0"], d4["n_bic0"])
    d4["V_gas"] = (d4["n_CO2"] * d4["R"] * (d4["T_amb"] + 273.15) / d4["P"]) * 1000.0
    t_rxn4 = max(d4["t_rxn"], 0.1)
    d4["V_dot_gas"] = d4["V_gas"] / t_rxn4
    v_jugo4 = max(d4["V_jugo"], 0.1)
    d4["E_f"] = d4["V_ap_max"] / v_jugo4
    d4["V_espuma"] = max(0.0, d4["V_ap_max"] - d4["V_jugo"])
    v_ap_max4 = max(d4["V_ap_max"], 0.1)
    d4["eps_g"] = max(0.0, (d4["V_ap_max"] - d4["V_jugo"]) / v_ap_max4)
    d4["V_headspace"] = d4["V_reactor"] - d4["V_ap_max"]
    d4["H_libre"] = d4["H_reactor"] - d4["H_max"]
    d4["estado"] = "SAFE CONTAINMENT" if d4["V_ap_max"] <= d4["V_reactor"] else "FOAM OVERFLOW"

    # System B — Insulation (EPS)
    d5 = data["SysB_Exp2_Insulation_EPS"]
    d5["mCp_ef"] = (d5["m_agua"] * d5["Cp_agua"]) + (d5["m_unicel"] * d5["Cp_EPS"])
    st5 = d5.get("serie_tiempo", [])
    if len(st5) >= 2 and st5[-1][0] > 0 and st5[-1][1] > d5["T_ext"]:
        theta0 = st5[0][1] - d5["T_ext"]
        theta_fin = st5[-1][1] - d5["T_ext"]
        t_fin = st5[-1][0]
        if theta0 > 0 and theta_fin > 0 and t_fin > 0:
            d5["m"] = np.log(theta_fin / theta0) / t_fin
            d5["tau_unicel"] = -1.0 / d5["m"]
            d5["U_unicel"] = d5["mCp_ef"] / (d5["tau_unicel"] * d5["A"])
    d5["R_cond_EPS"] = d5["e_EPS"] / d5["k_EPS"]
    d5["R_ratio"] = d5["R_cond_EPS"] / max(d2["R_cond_PP"], 1e-6)
    d5["tau_ratio"] = d5["tau_unicel"] / max(d2["tau_hielo"], 1e-6)
    d5["abatimiento_U"] = (1.0 - d5["U_unicel"] / max(d2["U_hielo"], 1e-6)) * 100.0

    # System B — Calorimetry (EPS)
    d6 = data["SysB_Exp3_Calorimetry_EPS"]
    d6["m_CO2_teor"] = d4["n_CO2"] * 44.01
    d6["dm_exp"] = d6["m_inicial"] - d6["m_final"]
    d6["eta_grav"] = (d6["dm_exp"] / d6["m_CO2_teor"]) * 100.0 if d6["m_CO2_teor"] > 0 else 0.0
    d6["m_evap"] = max(0.0, d6["dm_exp"] - d6["m_CO2_teor"])
    d6["m_sol"] = max(1.0, d6["m_inicial"] - d6["m_unicel"] - d6["dm_exp"])
    d6["mCp_ef"] = (d6["m_sol"] * d6["Cp_sol"]) + (d6["m_unicel"] * d6["Cp_EPS"])
    st6 = d6.get("serie_tiempo", [])
    if st6:
        d6["T_min"] = min(p[1] for p in st6)
    d6["dT_neto_exp"] = d6["T_0"] - d6["T_min"]
    d6["Q_rxn_exp"] = d6["mCp_ef"] * d6["dT_neto_exp"]
    d6["Q_rxn_teor"] = (d4["n_CO2"] / 3.0) * d6["dH_rxn_cit"]
    t_rxn6 = max(d6["t_rxn"], 0.1)
    d6["Q_dot_rxn"] = d6["Q_rxn_teor"] / t_rxn6
    d6["dT_ad"] = d6["Q_rxn_teor"] / d6["mCp_ef"] if d6["mCp_ef"] > 0 else 0.0
    d6["Q_aire"] = d6["U_unicel_aire"] * d6["A"] * (d6["dT_neto_exp"] / 2.0) * d6["t_rxn"]
    d6["Q_evap"] = -d6["m_evap"] * d6["lambda_vap"]
    d6["tau_unicel_aire"] = d6["mCp_ef"] / (d6["U_unicel_aire"] * d6["A"]) if (d6["U_unicel_aire"] * d6["A"]) > 0 else 0.0
    return data


def load_reference_data():
    """Returns a deep copy of calibrated bench-scale reference data."""
    data = copy.deepcopy(CALIBRATED_LAB_DATA)
    recalculate_calorimetry_sheet(data)
    return data


# =====================================================================
# DYNAMIC STOICHIOMETRY & MASS-TRANSFER ATTENUATION
# =====================================================================
def compute_reaction_stoichiometry(system_key, v_liq_mL, m_bic_g):
    """
    Computes dynamic molar balance, limiting/excess reagent, and CO2 evolution:
      • System A (PP) : CH3COOH (5.0% w/v, 60.052 g/mol) + NaHCO3 (1:1) -> CO2
      • System B (EPS): C6H8O7  (5.5% w/v, 192.124 g/mol) + 3 NaHCO3 (1:3) -> 3 CO2
    """
    v_liq = max(float(v_liq_mL), 0.0)
    m_bic = max(float(m_bic_g), 0.0)
    w_bic = 0.99
    M_bic = 84.007
    n_bic = (m_bic * w_bic) / M_bic if m_bic > 0 else 0.0

    if system_key == "reactor_a":
        C_ac = 0.05  # g/mL
        M_ac = 60.052
        n_ac = (v_liq * C_ac) / M_ac
        nu = 1.0
        acid_name = "Acetic Acid (CH3COOH)"
        n_lim = min(n_ac, n_bic)
        n_CO2 = n_lim

        if n_ac <= 1e-9 and n_bic <= 1e-9:
            lim_str, exc_str, pct_exc, is_stoich = "None (Empty)", "None", 0.0, True
        elif n_ac <= 1e-9:
            lim_str, exc_str, pct_exc, is_stoich = acid_name, f"NaHCO3 ({m_bic:.1f} g)", 100.0, False
        elif n_bic <= 1e-9:
            lim_str, exc_str, pct_exc, is_stoich = "Sodium Bicarbonate", f"CH3COOH ({v_liq:.0f} mL)", 100.0, False
        elif abs(n_ac - n_bic) / max(n_ac, n_bic) < 1e-3:
            lim_str, exc_str, pct_exc, is_stoich = "Stoichiometric (1:1)", "None", 0.0, True
        elif n_ac < n_bic:
            lim_str, exc_str = acid_name, "Sodium Bicarbonate"
            pct_exc = ((n_bic - n_ac) / n_ac) * 100.0
            is_stoich = False
        else:
            lim_str, exc_str = "Sodium Bicarbonate", acid_name
            pct_exc = ((n_ac - n_bic) / n_bic) * 100.0
            is_stoich = False

        return {
            "n_acid": n_ac,
            "n_bic": n_bic,
            "n_lim": n_lim,
            "n_CO2": n_CO2,
            "limiting_reagent": lim_str,
            "excess_reagent": exc_str,
            "pct_excess": pct_exc,
            "is_stoichiometric": is_stoich,
            "nu": nu,
            "acid_name": acid_name,
            "dH_rxn": 28500.0,   # J / mol CH3COOH
            "n_CO2_ref": 0.083261,
        }
    else:
        C_cit = 0.055  # g/mL
        M_cit = 192.124
        n_cit = (v_liq * C_cit) / M_cit
        nu = 3.0
        acid_name = "Citric Acid (C6H8O7)"
        n_bic_req = nu * n_cit

        if n_cit <= 1e-9 and n_bic <= 1e-9:
            lim_str, exc_str, pct_exc, is_stoich = "None (Empty)", "None", 0.0, True
            n_lim, n_CO2 = 0.0, 0.0
        elif n_cit <= 1e-9:
            lim_str, exc_str, pct_exc, is_stoich = acid_name, f"NaHCO3 ({m_bic:.1f} g)", 100.0, False
            n_lim, n_CO2 = 0.0, 0.0
        elif n_bic <= 1e-9:
            lim_str, exc_str, pct_exc, is_stoich = "Sodium Bicarbonate", f"C6H8O7 ({v_liq:.0f} mL)", 100.0, False
            n_lim, n_CO2 = 0.0, 0.0
        elif abs(n_bic - n_bic_req) / max(n_bic, n_bic_req) < 1e-3:
            lim_str, exc_str, pct_exc, is_stoich = "Stoichiometric (1:3)", "None", 0.0, True
            n_lim, n_CO2 = n_cit, 3.0 * n_cit
        elif n_bic > n_bic_req:
            lim_str, exc_str = acid_name, "Sodium Bicarbonate"
            pct_exc = ((n_bic - n_bic_req) / n_bic_req) * 100.0
            is_stoich = False
            n_lim, n_CO2 = n_cit, 3.0 * n_cit
        else:
            lim_str, exc_str = "Sodium Bicarbonate", acid_name
            pct_exc = ((n_bic_req - n_bic) / n_bic_req) * 100.0
            is_stoich = False
            n_lim, n_CO2 = n_bic / 3.0, n_bic

        return {
            "n_acid": n_cit,
            "n_bic": n_bic,
            "n_lim": n_lim,
            "n_CO2": n_CO2,
            "limiting_reagent": lim_str,
            "excess_reagent": exc_str,
            "pct_excess": pct_exc,
            "is_stoichiometric": is_stoich,
            "nu": nu,
            "acid_name": acid_name,
            "dH_rxn": 64200.0,   # J / mol C6H8O7
            "n_CO2_ref": 0.085882,
        }


def compute_mass_transfer_factor(v_liq_mL, m_bic_g):
    """Attenuates effective reaction rate at high solid-to-liquid slurry loading."""
    if v_liq_mL <= 0.05:
        return (0.001, 999.0, True) if m_bic_g > 0 else (1.0, 0.0, False)
    ratio_sl = m_bic_g / max(v_liq_mL, 1e-4)
    if ratio_sl <= 0.15:
        return 1.0, ratio_sl, False
    if ratio_sl >= 0.25:
        return 0.001, ratio_sl, True
    x = (ratio_sl - 0.15) / (0.25 - 0.15)
    eta_mt = float(max(0.001, (1.0 - x**2) ** 3))
    return eta_mt, ratio_sl, (ratio_sl >= 0.18)


# =====================================================================
# DARK-STYLED CUSTOM REUSABLE WIDGETS & LIVE ANIMATION MIXIN
# =====================================================================
class CollapsibleSection(tk.Frame):
    """Dark-modern collapsible sidebar panel."""

    def __init__(self, parent, title="Section", expanded=True, on_toggle=None):
        super().__init__(parent, bg=PALETTE["bg_main"], highlightthickness=1, highlightbackground=PALETTE["bg_elev"])
        self.expanded = expanded
        self.on_toggle = on_toggle
        self.base_title = title

        self.btn_header = tk.Button(
            self,
            text=self._header_text(),
            command=self.toggle,
            anchor="w",
            font=("Segoe UI", 9, "bold"),
            bg=PALETTE["bg_panel"] if self.expanded else "#162032",
            fg=PALETTE["cyan"] if self.expanded else PALETTE["text_mid"],
            activebackground=PALETTE["bg_elev"],
            activeforeground=PALETTE["text_hi"],
            relief=tk.FLAT,
            bd=0,
            padx=10,
            pady=5,
            cursor="hand2",
        )
        self.btn_header.pack(fill=tk.X)

        self.container = tk.Frame(self, bg=PALETTE["bg_panel"], padx=8, pady=4)
        if self.expanded:
            self.container.pack(fill=tk.X, expand=True)

    def _header_text(self):
        arrow = "▼" if self.expanded else "▶"
        return f"{arrow}  {self.base_title}"

    def toggle(self):
        self.expanded = not self.expanded
        if self.expanded:
            self.container.pack(fill=tk.X, expand=True)
            self.btn_header.config(text=self._header_text(), bg=PALETTE["bg_panel"], fg=PALETTE["cyan"])
        else:
            self.container.pack_forget()
            self.btn_header.config(text=self._header_text(), bg="#162032", fg=PALETTE["text_mid"])
        if self.on_toggle is not None:
            self.on_toggle()


class DarkScrollableFrame(tk.Frame):
    """Dark-themed vertical scrollable container for the left control sidebar."""

    def __init__(self, container, width=395, *args, **kwargs):
        super().__init__(container, bg=PALETTE["bg_main"], *args, **kwargs)
        self.canvas = tk.Canvas(
            self, borderwidth=0, highlightthickness=0, width=width, bg=PALETTE["bg_main"]
        )
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview, style="Dark.Vertical.TScrollbar")
        self.interior = tk.Frame(self.canvas, bg=PALETTE["bg_main"])
        self.interior_id = self.canvas.create_window((0, 0), window=self.interior, anchor="nw")

        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")

        self.interior.bind("<Configure>", self._on_interior_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)

    def _on_interior_configure(self, _event):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas_configure(self, event):
        self.canvas.itemconfig(self.interior_id, width=event.width)

    def _on_mousewheel(self, event):
        try:
            widget = self.winfo_containing(event.x_root, event.y_root)
            if widget is not None and str(widget).startswith(str(self)):
                self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        except Exception:
            pass


class _ControlAnimacionMixin:
    """Real-time Play/Pause playback engine + interactive time scrubber (1x, 2x, 5x, 10x)."""

    def _iniciar_control_animacion(self):
        self.t_max_sim = 300.0
        self._anim_n_frames = 301
        self._anim_current_idx = 0
        self._anim_tiempos = np.linspace(0.0, 300.0, 301)
        self._anim_playing = False
        self._anim_speed = 1.0
        self._anim_after_id = None
        self._last_tick_wall = time.perf_counter()

    def _configurar_frames(self, n_frames, tiempos=None, preserve_time=True):
        self._anim_n_frames = max(int(n_frames), 1)
        if tiempos is not None and len(tiempos) == self._anim_n_frames:
            self._anim_tiempos = np.asarray(tiempos, dtype=float)
        else:
            self._anim_tiempos = np.linspace(0.0, getattr(self, "t_max_sim", 300.0), self._anim_n_frames)

        t_max = float(self._anim_tiempos[-1])
        self.t_max_sim = t_max

        if hasattr(self, "scale_frame"):
            self.scale_frame.config(from_=0.0, to=t_max)

        t_curr = min(getattr(self, "var_t_scrubber", tk.DoubleVar(value=0.0)).get(), t_max) if preserve_time else 0.0
        if hasattr(self, "var_t_scrubber"):
            self.var_t_scrubber.set(t_curr)

        idx = int(np.searchsorted(self._anim_tiempos, t_curr, side="right") - 1)
        idx = max(0, min(idx, self._anim_n_frames - 1))
        self._anim_current_idx = idx
        self._mostrar_frame(idx)

    def _reproducir_animacion(self):
        if self._anim_playing:
            return
        # If already at the end of the timeline, rewind to t = 0
        t_curr = getattr(self, "var_t_scrubber", tk.DoubleVar(value=0.0)).get()
        if t_curr >= self.t_max_sim - 1e-3:
            self.var_t_scrubber.set(0.0)
            self._on_scrubber_change(0.0)
        self._anim_playing = True
        self._last_tick_wall = time.perf_counter()
        self._sync_play_button()
        self._schedule_next_tick()

    def _pausar_animacion(self):
        self._anim_playing = False
        if self._anim_after_id is not None:
            try:
                self.after_cancel(self._anim_after_id)
            except Exception:
                pass
            self._anim_after_id = None
        self._sync_play_button()

    def _alternar_play_pausa(self):
        if self._anim_playing:
            self._pausar_animacion()
        else:
            self._reproducir_animacion()

    def _detener_animacion(self):
        self._pausar_animacion()
        if hasattr(self, "var_t_scrubber"):
            self.var_t_scrubber.set(0.0)
        if hasattr(self, "scale_frame"):
            self.scale_frame.set(0.0)
        self._on_scrubber_change(0.0)

    def _cambiar_velocidad(self, factor):
        self._anim_speed = float(factor)
        self._last_tick_wall = time.perf_counter()
        if hasattr(self, "_speed_buttons"):
            for spd, btn in self._speed_buttons.items():
                is_sel = abs(spd - self._anim_speed) < 1e-3
                btn.config(
                    bg=PALETTE["amber"] if is_sel else PALETTE["bg_panel"],
                    fg=PALETTE["bg_deep"] if is_sel else PALETTE["text_mid"],
                )

    def _sync_play_button(self):
        if hasattr(self, "btn_play_pause"):
            if self._anim_playing:
                self.btn_play_pause.config(text="⏸ Pause", bg=PALETTE["amber"], fg=PALETTE["bg_deep"])
            else:
                self.btn_play_pause.config(text="▶ Play", bg=PALETTE["emerald_btn"], fg="white")

    def _schedule_next_tick(self):
        if not self._anim_playing:
            return
        self._anim_after_id = self.after(40, self._tick_animacion)

    def _tick_animacion(self):
        self._anim_after_id = None
        if not self._anim_playing:
            return
        now = time.perf_counter()
        dt_wall = min(max(now - self._last_tick_wall, 0.005), 0.25)
        self._last_tick_wall = now
        self.step_playback_by(dt_wall * self._anim_speed)
        if self._anim_playing:
            self._schedule_next_tick()

    def step_playback_by(self, dt_sim):
        """Advances simulation clock by dt_sim seconds (callable directly in headless tests)."""
        t_curr = getattr(self, "var_t_scrubber", tk.DoubleVar(value=0.0)).get()
        t_next = t_curr + float(dt_sim)
        if t_next >= self.t_max_sim:
            t_next = self.t_max_sim
            self.var_t_scrubber.set(t_next)
            self._on_scrubber_change(t_next)
            self._pausar_animacion()
        else:
            self.var_t_scrubber.set(t_next)
            self._on_scrubber_change(t_next)

    def _on_scrubber_change(self, val):
        try:
            t_val = float(val)
        except (ValueError, TypeError):
            return
        t_val = max(0.0, min(getattr(self, "t_max_sim", 300.0), t_val))
        if hasattr(self, "var_t_scrubber"):
            try:
                if abs(self.var_t_scrubber.get() - t_val) > 1e-4:
                    self.var_t_scrubber.set(t_val)
            except Exception:
                pass

        if not hasattr(self, "_anim_tiempos") or len(self._anim_tiempos) == 0:
            return

        idx = int(np.searchsorted(self._anim_tiempos, t_val, side="right") - 1)
        idx = max(0, min(idx, self._anim_n_frames - 1))
        if idx != self._anim_current_idx:
            self._anim_current_idx = idx
            self._mostrar_frame(idx)
        elif hasattr(self, "lbl_tiempo_anim"):
            self.lbl_tiempo_anim.config(text=f"t = {t_val:5.1f} s / {self.t_max_sim:.0f} s")

    def _ajustar_tiempo_delta(self, dt):
        t_act = getattr(self, "var_t_scrubber", tk.DoubleVar(value=0.0)).get()
        t_new = max(0.0, min(getattr(self, "t_max_sim", 300.0), t_act + float(dt)))
        self.var_t_scrubber.set(t_new)
        self._anim_current_idx = -1  # force refresh
        self._on_scrubber_change(t_new)

    def _aplicar_t_max(self):
        try:
            nuevo_t = float(self.var_t_max.get().strip())
            nuevo_t = max(10.0, min(3600.0, nuevo_t))
            self.t_max_sim = nuevo_t
            self.var_t_max.set(f"{nuevo_t:.0f}")
            self._simular_completo(preserve_time=True)
        except Exception:
            pass

    def _fijar_t_max(self, val):
        self.var_t_max.set(f"{float(val):.0f}")
        self._aplicar_t_max()


# =====================================================================
# LAB DATA EDITOR MODAL (DARK-THEMED CALIBRATION & OVERRIDE DIALOG)
# =====================================================================
class LabDataEditorModal(tk.Toplevel):
    """Interactive calibration & experimental data override dialog."""

    def __init__(self, parent, current_data, on_apply_callback, grab=True):
        super().__init__(parent)
        self.title("Lab Calorimetry Dataset & Calculation Sheet Editor")
        self.geometry("940x640")
        self.minsize(820, 540)
        self.configure(bg=PALETTE["bg_main"])
        self.protocol("WM_DELETE_WINDOW", self._close_modal)
        self.parent = parent
        self.on_apply = on_apply_callback
        self.data = copy.deepcopy(current_data)

        if grab:
            try:
                self.transient(parent.winfo_toplevel())
                self.grab_set()
            except Exception:
                pass

        self._build_ui()

    def _close_modal(self):
        try:
            self.grab_release()
        except Exception:
            pass
        self.destroy()

    def _build_ui(self):
        f_top = tk.Frame(self, bg=PALETTE["bg_deep"], padx=16, pady=10)
        f_top.pack(side=tk.TOP, fill=tk.X)

        tk.Label(
            f_top,
            text="EXPERIMENTAL CALORIMETRY DATASET & STOICHIOMETRY EDITOR",
            font=("Segoe UI", 12, "bold"),
            bg=PALETTE["bg_deep"],
            fg=PALETTE["cyan"],
        ).pack(side=tk.LEFT)

        tk.Button(
            f_top,
            text="↺ Restore Calibrated Defaults",
            font=("Segoe UI", 9, "bold"),
            bg=PALETTE["bg_elev"],
            fg="white",
            activebackground=PALETTE["border"],
            activeforeground="white",
            relief=tk.FLAT,
            padx=12,
            pady=4,
            cursor="hand2",
            command=self._restore_defaults,
        ).pack(side=tk.RIGHT)

        notebook = ttk.Notebook(self, style="Dark.TNotebook")
        notebook.pack(fill=tk.BOTH, expand=True, padx=12, pady=8)

        tab_a = tk.Frame(notebook, bg=PALETTE["bg_main"])
        notebook.add(tab_a, text="  System A: Thin-Wall PP Cup (1:1 Acetic Acid)  ")
        self._build_tab_a(tab_a)

        tab_b = tk.Frame(notebook, bg=PALETTE["bg_main"])
        notebook.add(tab_b, text="  System B: Quasi-Adiabatic EPS Cup (1:3 Citric Acid)  ")
        self._build_tab_b(tab_b)

        f_bot = tk.Frame(self, bg=PALETTE["bg_deep"], padx=16, pady=10)
        f_bot.pack(side=tk.BOTTOM, fill=tk.X)

        tk.Button(
            f_bot,
            text="Cancel",
            font=("Segoe UI", 10),
            bg=PALETTE["bg_elev"],
            fg="white",
            relief=tk.FLAT,
            padx=14,
            pady=5,
            cursor="hand2",
            command=self.destroy,
        ).pack(side=tk.LEFT)

        self.lbl_modal_status = tk.Label(
            f_bot, text="Pre-loaded with calibrated bench-scale reference runs.",
            font=("Segoe UI", 9, "italic"), bg=PALETTE["bg_deep"], fg=PALETTE["text_dim"]
        )
        self.lbl_modal_status.pack(side=tk.LEFT, padx=14)

        tk.Button(
            f_bot,
            text="✓ Apply to Digital Twin",
            font=("Segoe UI", 10, "bold"),
            bg=PALETTE["emerald_btn"],
            fg="white",
            activebackground=PALETTE["emerald"],
            relief=tk.FLAT,
            padx=16,
            pady=5,
            cursor="hand2",
            command=self._apply_and_close,
        ).pack(side=tk.RIGHT, padx=(6, 0))

        tk.Button(
            f_bot,
            text="⟳ Recalculate Sheet",
            font=("Segoe UI", 10, "bold"),
            bg=PALETTE["amber"],
            fg=PALETTE["bg_deep"],
            relief=tk.FLAT,
            padx=14,
            pady=5,
            cursor="hand2",
            command=self._recalculate_preview,
        ).pack(side=tk.RIGHT, padx=6)

    def _build_tab_a(self, parent):
        sf = DarkScrollableFrame(parent, width=880)
        sf.pack(fill=tk.BOTH, expand=True)
        body = sf.interior

        d1 = self.data["SysA_Exp1_Hydrodynamics_PP"]
        d3 = self.data["SysA_Exp3_Calorimetry_PP"]

        card = tk.LabelFrame(
            body, text=" 1. Experimental Inputs — System A (Thin-Wall PP Cup) ",
            font=("Segoe UI", 10, "bold"), bg=PALETTE["bg_panel"], fg=PALETTE["cyan"],
            padx=12, pady=10, bd=1, relief=tk.SOLID
        )
        card.pack(fill=tk.X, padx=10, pady=8)

        self.sys_a_vars = {}
        fields = [
            ("Nominal Cup Capacity V_cup [mL]:", "V_vaso", d1.get("V_vaso", 1000.0)),
            ("Ambient Lab Temperature T_amb [°C]:", "T_amb", d1["T_amb"]),
            ("Empty PP Cup Mass m_cup [g]:", "m_vaso", d1["m_vaso"]),
            ("Acetic Acid 5.0% Volume V_acid [mL]:", "V_vin", d1["V_vin"]),
            ("Dosed Solid NaHCO3 Mass m_bic [g]:", "m_bic", d1["m_bic"]),
            ("Initial Static Liquid Height H_0 [cm]:", "H_0", d1["H_0"]),
            ("Peak Foam Height H_max [cm]:", "H_max", d1["H_max"]),
            ("Active Effervescence Duration t_rxn [s]:", "t_rxn", d1["t_rxn"]),
            ("Peak Apparent Volume V_ap,max [mL]:", "V_ap_max", d1["V_ap_max"]),
            ("Initial Total System Mass m_init [g]:", "m_inicial", d3["m_inicial"]),
            ("Final Degassed System Mass m_final [g]:", "m_final", d3["m_final"]),
        ]
        for i, (lbl, key, val) in enumerate(fields):
            r, c = i // 2, (i % 2) * 2
            tk.Label(card, text=lbl, font=("Segoe UI", 9, "bold"), bg=PALETTE["bg_panel"], fg=PALETTE["text_mid"]).grid(
                row=r, column=c, sticky="w", padx=6, pady=4
            )
            var = tk.DoubleVar(value=val)
            self.sys_a_vars[key] = var
            ttk.Entry(card, textvariable=var, width=12, style="Dark.TEntry").grid(
                row=r, column=c + 1, sticky="w", padx=6, pady=4
            )

        self.lbl_res_a = tk.Label(
            body, text="", font=("Consolas", 9), bg=PALETTE["bg_deep"], fg=PALETTE["text_hi"],
            justify=tk.LEFT, anchor="w", padx=14, pady=10, highlightthickness=1, highlightbackground=PALETTE["bg_elev"]
        )
        self.lbl_res_a.pack(fill=tk.X, padx=10, pady=6)
        self._refresh_summary_a()

    def _build_tab_b(self, parent):
        sf = DarkScrollableFrame(parent, width=880)
        sf.pack(fill=tk.BOTH, expand=True)
        body = sf.interior

        d4 = self.data["SysB_Exp1_Triprotic_EPS"]
        d6 = self.data["SysB_Exp3_Calorimetry_EPS"]

        card = tk.LabelFrame(
            body, text=" 2. Experimental Inputs — System B (Quasi-Adiabatic EPS Cup) ",
            font=("Segoe UI", 10, "bold"), bg=PALETTE["bg_panel"], fg=PALETTE["amber"],
            padx=12, pady=10, bd=1, relief=tk.SOLID
        )
        card.pack(fill=tk.X, padx=10, pady=8)

        self.sys_b_vars = {}
        fields = [
            ("Nominal Cup Capacity V_cup [mL]:", "V_reactor", d4.get("V_reactor", 1000.0)),
            ("Ambient Lab Temperature T_amb [°C]:", "T_amb", d4["T_amb"]),
            ("Empty EPS Cup + Lid Mass m_cup [g]:", "m_vaso_EPS", d4["m_vaso_EPS"]),
            ("Citric Acid 5.5% Volume V_acid [mL]:", "V_jugo", d4["V_jugo"]),
            ("Dosed Solid NaHCO3 Mass m_bic [g]:", "m_bic", d4["m_bic"]),
            ("Initial Static Liquid Height H_0 [cm]:", "H_0", d4["H_0"]),
            ("Peak Foam Height H_max [cm]:", "H_max", d4["H_max"]),
            ("Triprotic Effervescence Duration t_rxn [s]:", "t_rxn", d4["t_rxn"]),
            ("Peak Apparent Volume V_ap,max [mL]:", "V_ap_max", d4["V_ap_max"]),
            ("Initial Total Mass with Lid m_init [g]:", "m_inicial", d6["m_inicial"]),
            ("Final Degassed Mass (300 s) m_final [g]:", "m_final", d6["m_final"]),
        ]
        for i, (lbl, key, val) in enumerate(fields):
            r, c = i // 2, (i % 2) * 2
            tk.Label(card, text=lbl, font=("Segoe UI", 9, "bold"), bg=PALETTE["bg_panel"], fg=PALETTE["text_mid"]).grid(
                row=r, column=c, sticky="w", padx=6, pady=4
            )
            var = tk.DoubleVar(value=val)
            self.sys_b_vars[key] = var
            ttk.Entry(card, textvariable=var, width=12, style="Dark.TEntry").grid(
                row=r, column=c + 1, sticky="w", padx=6, pady=4
            )

        self.lbl_res_b = tk.Label(
            body, text="", font=("Consolas", 9), bg=PALETTE["bg_deep"], fg=PALETTE["text_hi"],
            justify=tk.LEFT, anchor="w", padx=14, pady=10, highlightthickness=1, highlightbackground=PALETTE["bg_elev"]
        )
        self.lbl_res_b.pack(fill=tk.X, padx=10, pady=6)
        self._refresh_summary_b()

    def _refresh_summary_a(self):
        d1 = self.data["SysA_Exp1_Hydrodynamics_PP"]
        d3 = self.data["SysA_Exp3_Calorimetry_PP"]
        self.lbl_res_a.config(
            text=(
                f"=== CALCULATION SUMMARY — SYSTEM A: THIN-WALL PP CUP (1:1 ACETIC ACID) ===\n"
                f"• Initial Acetic Acid n_ac,0 = {d1['n_ac0']:.6f} mol  |  Initial NaHCO3 n_bic,0 = {d1['n_bic0']:.6f} mol\n"
                f"• Stoichiometry (1:1)  |  Excess Reagent Balance: {d1['pct_exceso']:+.2f}%  |  CO2 Evolved: {d1['n_CO2']:.6f} mol ({d1['V_gas']:.1f} mL)\n"
                f"• Mean CO2 Rate Q_gas = {d1['Q_gas']:.2f} mL/s  |  Expansion E_f = {d1['E_f']:.2f}  |  Peak Foam = {d1['V_espuma']:.1f} mL\n"
                f"• Gas Hold-Up ε_g = {d1['eps_g']*100:.1f}%  |  Headspace = {d1['V_headspace']:.1f} mL  |  Status: {d1['estado']}\n"
                f"• Mass Loss Δm = {d3['dm_exp']:.2f} g  |  Entrained Vapor m_evap = {d3['m_evap']:.3f} g (Q_evap = {d3['Q_evap']:.1f} J)\n"
                f"• Effective Capacitance (mCp)_eff = {d3['mCp_ef']:.2f} J/°C  |  T_min = {d3['T_min']:.2f} °C (ΔT_net = -{d3['dT_neto_exp']:.2f} °C)\n"
                f"• Q_rxn,exp = {d3['Q_rxn_exp']:.1f} J  |  Q_rxn,theo = {d3['Q_rxn_teor']:.1f} J  |  Thermal Time Constant τ_air = {d3['tau_aire']:.0f} s"
            )
        )

    def _refresh_summary_b(self):
        d4 = self.data["SysB_Exp1_Triprotic_EPS"]
        d6 = self.data["SysB_Exp3_Calorimetry_EPS"]
        self.lbl_res_b.config(
            text=(
                f"=== CALCULATION SUMMARY — SYSTEM B: QUASI-ADIABATIC EPS CUP (1:3 CITRIC ACID) ===\n"
                f"• Initial Citric Acid n_cit,0 = {d4['n_cit0']:.6f} mol  |  Required NaHCO3 (1:3) = {d4['n_bic_req']:.6f} mol\n"
                f"• Dosed NaHCO3 = {d4['n_bic0']:.6f} mol ({d4['pct_exceso']:+.2f}%)  |  CO2 Evolved = {d4['n_CO2']:.6f} mol ({d4['V_gas']:.1f} mL)\n"
                f"• Mean CO2 Rate V_dot = {d4['V_dot_gas']:.2f} mL/s  |  Expansion E_f = {d4['E_f']:.2f}  |  Peak Foam = {d4['V_espuma']:.1f} mL\n"
                f"• Gas Hold-Up ε_g = {d4['eps_g']*100:.1f}%  |  Headspace = {d4['V_headspace']:.1f} mL  |  Status: {d4['estado']}\n"
                f"• Mass Loss Δm = {d6['dm_exp']:.2f} g  |  Entrained Vapor m_evap = {d6['m_evap']:.3f} g (Q_evap = {d6['Q_evap']:.1f} J)\n"
                f"• Effective Capacitance (mCp)_eff = {d6['mCp_ef']:.2f} J/°C  |  T_min = {d6['T_min']:.2f} °C (ΔT_net = -{d6['dT_neto_exp']:.2f} °C)\n"
                f"• Q_rxn,exp = {d6['Q_rxn_exp']:.1f} J  |  Q_rxn,theo = {d6['Q_rxn_teor']:.1f} J  |  Endothermic Cooling Power = {d6['Q_dot_rxn']:.1f} W"
            )
        )

    def _recalculate_preview(self):
        try:
            d1 = self.data["SysA_Exp1_Hydrodynamics_PP"]
            d3 = self.data["SysA_Exp3_Calorimetry_PP"]
            for k, v in self.sys_a_vars.items():
                if k in d1:
                    d1[k] = float(v.get())
                if k in d3:
                    d3[k] = float(v.get())

            d4 = self.data["SysB_Exp1_Triprotic_EPS"]
            d6 = self.data["SysB_Exp3_Calorimetry_EPS"]
            for k, v in self.sys_b_vars.items():
                if k in d4:
                    d4[k] = float(v.get())
                if k in d6:
                    d6[k] = float(v.get())

            recalculate_calorimetry_sheet(self.data)
            self._refresh_summary_a()
            self._refresh_summary_b()
            self.lbl_modal_status.config(text="✓ Calculation sheet updated.", fg=PALETTE["emerald"])
            return True
        except Exception as exc:
            messagebox.showerror("Input Validation Error", f"Please verify numeric fields:\n{exc}")
            return False

    def _restore_defaults(self):
        self.data = load_reference_data()
        d1 = self.data["SysA_Exp1_Hydrodynamics_PP"]
        d3 = self.data["SysA_Exp3_Calorimetry_PP"]
        for k, v in self.sys_a_vars.items():
            if k in d1:
                v.set(d1[k])
            elif k in d3:
                v.set(d3[k])

        d4 = self.data["SysB_Exp1_Triprotic_EPS"]
        d6 = self.data["SysB_Exp3_Calorimetry_EPS"]
        for k, v in self.sys_b_vars.items():
            if k in d4:
                v.set(d4[k])
            elif k in d6:
                v.set(d6[k])

        self._refresh_summary_a()
        self._refresh_summary_b()
        self.lbl_modal_status.config(text="↺ Restored calibrated reference values.", fg=PALETTE["cyan"])

    def _apply_and_close(self):
        if self._recalculate_preview():
            if self.on_apply is not None:
                self.on_apply(self.data)
            self._close_modal()


# =====================================================================
# POP-OUT SYNCHRONIZED 1D PLOTS WINDOW (DARK THEME)
# =====================================================================
class PopOut1DPlotsWindow(tk.Toplevel):
    """Standalone high-resolution 1D time-series window synchronized with live playback."""

    def __init__(self, parent, history=None):
        super().__init__(parent)
        self.title("1D Dynamic Calorimetry & Foam Profiles [T(t), X(t), V(t)] | Author: Dr. Abissaid Martínez Séptimo")
        self.geometry("940x650")
        self.minsize(800, 520)
        self.configure(bg=PALETTE["bg_main"])
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.parent = parent
        try:
            self.transient(parent.winfo_toplevel())
        except Exception:
            pass

        self._history = None
        self._line_t_cur = None
        self._dot_t_cur = None
        self._line_x_cur = None
        self._dot_x_cur = None
        self._dot_vap_cur = None
        self._ax_gas = None

        hdr = tk.Frame(self, bg=PALETTE["bg_deep"], padx=14, pady=6)
        hdr.pack(side=tk.TOP, fill=tk.X)
        tk.Label(
            hdr,
            text="1D TEMPORAL PROFILES — BENCH-SCALE 1 L CALORIMETRIC REACTOR",
            font=("Segoe UI", 10, "bold"),
            bg=PALETTE["bg_deep"],
            fg=PALETTE["cyan"],
        ).pack(side=tk.LEFT)
        tk.Label(
            hdr,
            text="Author: Dr. Abissaid Martínez Séptimo",
            font=("Segoe UI", 9, "bold"),
            bg=PALETTE["bg_deep"],
            fg=PALETTE["emerald"],
        ).pack(side=tk.RIGHT)

        body = tk.Frame(self, bg=PALETTE["bg_main"])
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.fig, (self.ax_t, self.ax_x) = plt.subplots(
            2, 1, figsize=(7.6, 5.0), sharex=True, facecolor=PALETTE["bg_main"]
        )
        self.fig.subplots_adjust(left=0.09, right=0.90, top=0.92, bottom=0.10, hspace=0.28)
        self.canvas = FigureCanvasTkAgg(self.fig, master=body)
        self.canvas.get_tk_widget().configure(bg=PALETTE["bg_main"], highlightthickness=0)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        _add_dark_toolbar(self.canvas, body)

        if history is not None:
            self.load_history(history)

    def _on_close(self):
        if hasattr(self.parent, "_popout_1d"):
            self.parent._popout_1d = None
        self.destroy()

    def load_history(self, history, current_idx=0):
        self._history = history
        render_1d_profiles_on_axes(self, self.ax_t, self.ax_x, history, current_idx=current_idx, compact=False)
        self.canvas.draw_idle()

    def update_cursor(self, idx):
        update_1d_cursors(self, idx)
        self.canvas.draw_idle()


def render_1d_profiles_on_axes(holder, ax_t, ax_x, history, current_idx=0, compact=True):
    """Shared dark-styled renderer for both Split View 1D panels and Pop-Out 1D window."""
    if getattr(holder, "_ax_gas", None) is not None:
        try:
            holder._ax_gas.remove()
        except Exception:
            pass
        holder._ax_gas = None

    ax_t.clear()
    ax_x.clear()
    ax_t.set_facecolor("#111827")
    ax_x.set_facecolor("#111827")

    t = np.asarray(history["t"])
    T_prom = np.asarray(history["T_prom"])
    T_min = np.asarray(history.get("T_min", T_prom))
    T_max = np.asarray(history.get("T_max", T_prom))
    X_prom = np.asarray(history["Xc_prom"]) * 100.0
    V_ap = np.asarray(history["hist_V_aparente"])
    V_gas = np.asarray(history["hist_V_gas"])

    holder._t_arr = t
    holder._T_arr = T_prom
    holder._X_arr = X_prom
    holder._Vap_arr = V_ap

    # --- Top subplot: Temperature T(t) + Lab Calibration Overlay ---
    ax_t.plot(t, T_prom, color="#fb7185", lw=2.3, label="Immersed Probe T(t) [°C]", zorder=4)
    ax_t.fill_between(t, T_min, T_max, color="#fb7185", alpha=0.18, label="Radial Core–Wall Band", zorder=2)

    if "hist_Text_dinamica" in history and len(history["hist_Text_dinamica"]) == len(t):
        ax_t.plot(
            t, history["hist_Text_dinamica"], color="#34d399", ls="-.", lw=1.5,
            label="Bath / Ambient T_ext [°C]", zorder=3
        )

    pts_exp = history.get("puntos_experimentales", [])
    exp_label = history.get("etiqueta_exp", "Calibrated Lab Data")
    if pts_exp and history.get("show_exp_overlay", True):
        px = [p[0] for p in pts_exp if p[0] <= t[-1]]
        py = [p[1] for p in pts_exp if p[0] <= t[-1]]
        if px:
            ax_t.plot(
                px, py, "o", color="#fbbf24", markeredgecolor="#0f172a",
                markeredgewidth=0.9, markersize=5.2, label=exp_label, zorder=6
            )

    t_min_ref = history.get("T_min_referencia", None)
    if t_min_ref is not None and history.get("show_exp_overlay", True):
        ax_t.axhline(
            t_min_ref, color="#fbbf24", ls=":", lw=1.1, alpha=0.65,
            label=f"Ref. T_min ({t_min_ref:.2f} °C)"
        )

    for ev in history.get("eventos", []):
        t_ev = ev.get("t", 0.0)
        nom_ev = ev.get("nombre", "Event")
        idx_ev = min(int(ev.get("idx", 0)), len(T_prom) - 1)
        T_ev = T_prom[idx_ev]
        ev_col = "#a78bfa" if "Ethanol" in nom_ev else "#38bdf8"
        ax_t.axvline(t_ev, color=ev_col, ls="--", lw=1.3, alpha=0.85, zorder=5)
        ax_t.plot([t_ev], [T_ev], "o", color=ev_col, markersize=5, zorder=6)
        if not compact or len(history.get("eventos", [])) <= 3:
            ax_t.annotate(
                f"{nom_ev}\n({t_ev:.0f}s)",
                xy=(t_ev, T_ev),
                xytext=(min(t_ev + max(t[-1] * 0.03, 4.0), t[-1] * 0.82), T_ev + 1.2),
                arrowprops=dict(arrowstyle="->", color=ev_col, lw=1.0),
                fontsize=7.3 if compact else 8.2,
                fontweight="bold",
                color="#f8fafc",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#1e293b", edgecolor=ev_col, alpha=0.92),
                zorder=8,
            )

    ax_t.set_ylabel("Temperature [°C]", fontsize=8.8 if compact else 10.0, fontweight="bold", color="#f8fafc")
    title_t = "Thermal Response T(t) vs. Lab Calibration" if compact else f"1D Thermal Profile: {history.get('nombre_reactor', '')}"
    ax_t.set_title(title_t, fontsize=9.3 if compact else 10.5, fontweight="bold", color="#f8fafc", pad=5)
    ax_t.grid(True, ls="--", color="#334155", alpha=0.55)
    ax_t.legend(
        loc="upper right", fontsize=7.1 if compact else 8.0,
        facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", framealpha=0.88
    )

    # --- Bottom subplot: Conversion X(t) + Apparent Foam Volume V_ap(t) ---
    ax_x.plot(t, X_prom, color="#38bdf8", lw=2.3, label="Conversion X(t) [%]", zorder=4)
    ax_x.set_xlabel("Time [s]", fontsize=8.8 if compact else 10.0, fontweight="bold", color="#f8fafc")
    ax_x.set_ylabel("Conversion X [%]", fontsize=8.8 if compact else 10.0, fontweight="bold", color="#38bdf8")
    ax_x.tick_params(axis="y", labelcolor="#38bdf8")
    ax_x.set_ylim(-3.0, 106.0)
    ax_x.set_title(
        "Conversion X(t) & Apparent Foam Volume V_app(t)",
        fontsize=9.3 if compact else 10.5, fontweight="bold", color="#f8fafc", pad=5
    )
    ax_x.grid(True, ls="--", color="#334155", alpha=0.55)

    if history.get("es_pastoso", False):
        ax_x.text(
            0.03, 0.73,
            "⚠ MASS-TRANSFER LIMITED (THICK SLURRY)\nEffective rate attenuated (k_eff ≈ 0)",
            transform=ax_x.transAxes,
            fontsize=7.5 if compact else 8.5,
            fontweight="bold",
            color="#fecaca",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#7f1d1d", edgecolor="#ef4444", alpha=0.92),
            zorder=9,
        )

    ax_gas = ax_x.twinx()
    holder._ax_gas = ax_gas
    ax_gas.set_facecolor("none")
    for spine in ax_gas.spines.values():
        spine.set_edgecolor("#475569")

    ax_gas.plot(t, V_ap, color="#a78bfa", lw=2.0, ls="--", label="Apparent Vol (Liq+Foam) [mL]", zorder=4)
    if not compact:
        ax_gas.plot(t, V_gas, color="#10b981", lw=1.7, ls="-", label=f"CO2 Evolved [mL] (Max {V_gas[-1]:.0f})", zorder=3)

    v_cup_lim = float(history.get("V_vaso_total", 1000.0))
    ax_gas.axhline(
        v_cup_lim, color="#ef4444", ls=":", lw=1.6,
        label=f"Cup Rim Limit ({v_cup_lim:.0f} mL)", zorder=5
    )
    ymax_vol = max(v_cup_lim * 1.15, float(np.max(V_ap)) * 1.15, 250.0)
    if not compact:
        ymax_vol = max(ymax_vol, float(np.max(V_gas)) * 1.10)
    ax_gas.set_ylim(0.0, ymax_vol)
    ax_gas.set_ylabel("Volume [mL]", fontsize=8.8 if compact else 10.0, fontweight="bold", color="#a78bfa")
    ax_gas.tick_params(axis="y", labelcolor="#a78bfa")

    l1, lb1 = ax_x.get_legend_handles_labels()
    l2, lb2 = ax_gas.get_legend_handles_labels()
    ax_gas.legend(
        l1 + l2, lb1 + lb2, loc="center right" if compact else "lower right",
        fontsize=7.0 if compact else 8.0,
        facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", framealpha=0.88
    )

    idx0 = max(0, min(int(current_idx), len(t) - 1))
    holder._line_t_cur = ax_t.axvline(t[idx0], color="#38bdf8", ls=":", lw=1.8, zorder=7)
    (holder._dot_t_cur,) = ax_t.plot([t[idx0]], [T_prom[idx0]], "o", color="#fb7185", markeredgecolor="white", markersize=6.5, zorder=8)
    holder._line_x_cur = ax_x.axvline(t[idx0], color="#f8fafc", ls=":", lw=1.8, alpha=0.85, zorder=7)
    (holder._dot_x_cur,) = ax_x.plot([t[idx0]], [X_prom[idx0]], "o", color="#38bdf8", markeredgecolor="white", markersize=6.2, zorder=8)
    (holder._dot_vap_cur,) = ax_gas.plot([t[idx0]], [V_ap[idx0]], "o", color="#a78bfa", markeredgecolor="white", markersize=6.0, zorder=8)


def update_1d_cursors(holder, idx):
    """Fast O(1) cursor update on 1D axes without re-plotting curves."""
    t_arr = getattr(holder, "_t_arr", None)
    if t_arr is None or len(t_arr) == 0:
        return
    idx = max(0, min(int(idx), len(t_arr) - 1))
    t_now = t_arr[idx]
    if getattr(holder, "_line_t_cur", None) is not None:
        holder._line_t_cur.set_xdata([t_now, t_now])
    if getattr(holder, "_dot_t_cur", None) is not None:
        holder._dot_t_cur.set_data([t_now], [holder._T_arr[idx]])
    if getattr(holder, "_line_x_cur", None) is not None:
        holder._line_x_cur.set_xdata([t_now, t_now])
    if getattr(holder, "_dot_x_cur", None) is not None:
        holder._dot_x_cur.set_data([t_now], [holder._X_arr[idx]])
    if getattr(holder, "_dot_vap_cur", None) is not None:
        holder._dot_vap_cur.set_data([t_now], [holder._Vap_arr[idx]])


# =====================================================================
# MAIN INTERACTIVE DIGITAL TWIN WORKBENCH
# =====================================================================
class CalorimetryDigitalTwinWorkbench(tk.Frame, _ControlAnimacionMixin):
    """
    Main interactive bench-scale calorimetry digital twin workbench.
    Launches directly into Split View (2D Meridional CFD + Live 1D Curves).
    """

    SYSTEM_NAMES = {
        "reactor_a": "System A: Thin-Wall PP Cup (1:1 Acetic Acid 5.0% + NaHCO3)",
        "reactor_b": "System B: Quasi-Adiabatic EPS Cup (1:3 Citric Acid 5.5% + NaHCO3)",
    }

    def __init__(self, parent, initial_system="reactor_a", initial_data=None):
        super().__init__(parent, bg=PALETTE["bg_deep"])
        self.tipo_reactor = initial_system
        self.datos = initial_data if initial_data is not None else load_reference_data()
        self.custom_data_active = False

        # Live interactive state variables
        self.var_acid_vol = tk.DoubleVar(value=100.0)
        self.var_bic_mass = tk.DoubleVar(value=10.0)
        self.var_cup_cap = tk.DoubleVar(value=1000.0)
        self.var_rpm = tk.DoubleVar(value=150.0)

        self.var_campo_3d = tk.StringVar(value="Temperature")   # "Temperature" or "Conversion"
        self.var_modo_vista = tk.StringVar(value="SPLIT")       # "SPLIT", "3D", "2D"
        self.var_t_scrubber = tk.DoubleVar(value=0.0)
        self.var_t_max = tk.StringVar(value="300")

        self.t_etanol_inyectado = None
        self.marangoni_activo = False
        self._slider_lock = False
        self._toast_after_id = None
        self._pulse_phase = False

        # Lab operation states (clean, active-system-driven)
        self.lab_ops = {
            "dose_acid_a": True,
            "dose_bicarb_a": True,
            "dose_acid_b": True,
            "filter_pulp_b": True,
            "dose_bicarb_b": True,
            "ethanol_auto": False,
            "thermal_bath": "air",  # "ice", "air", "warm"
        }

        # Plot handles
        self._historial = None
        self.ax = None
        self._ax_2d = None
        self._cax_2d = None
        self._cax_2d_rect = None
        self._cbar_field_key = None
        self._ax_split_t = None
        self._ax_split_x = None
        self._ax_gas = None
        self._cbar = None
        self._scat_cuerpo = None
        self._scat_brillo = None
        self._linea_aspa_1 = None
        self._linea_aspa_2 = None
        self._hud_3d_text = None
        self._cilindro_espuma_3d = []
        self._popout_1d = None
        self._layout_initialized_for = None

        self.geom = TruncatedConeGeometry(self.tipo_reactor, 1000.0)
        self._iniciar_control_animacion()
        self._sync_params_from_dataset(reset_sliders=True)
        self._build_ui()
        self._simular_completo(preserve_time=False)

    # -----------------------------------------------------------------
    # DATASET <-> LIVE SLIDER SYNCHRONIZATION
    # -----------------------------------------------------------------
    def _sync_params_from_dataset(self, reset_sliders=True):
        if self.tipo_reactor == "reactor_a":
            d1 = self.datos["SysA_Exp1_Hydrodynamics_PP"]
            d3 = self.datos["SysA_Exp3_Calorimetry_PP"]
            self.v_liq_ref = float(d1["V_vin"])
            self.m_bic_ref = float(d1["m_bic"])
            self.V_ap_max_ref = float(d1["V_ap_max"])
            self.V_vaso_ref = float(d1.get("V_vaso", 1000.0))
            self.T_amb = float(d1["T_amb"])
            self.m_vaso = float(d1["m_vaso"])
            self.t_rxn = float(d1["t_rxn"])
            self.m_evap = float(d3["m_evap"])
            self.T0 = float(d3["T_0"])
            self.material_nombre = "Thin-Wall PP"
            self.dH_rxn = float(d3["dH_rxn"])
        else:
            d4 = self.datos["SysB_Exp1_Triprotic_EPS"]
            d6 = self.datos["SysB_Exp3_Calorimetry_EPS"]
            self.v_liq_ref = float(d4["V_jugo"])
            self.m_bic_ref = float(d4["m_bic"])
            self.V_ap_max_ref = float(d4["V_ap_max"])
            self.V_vaso_ref = float(d4.get("V_reactor", 1000.0))
            self.T_amb = float(d4["T_amb"])
            self.m_vaso = float(d4["m_vaso_EPS"])
            self.t_rxn = float(d4["t_rxn"])
            self.m_evap = float(d6["m_evap"])
            self.T0 = float(d6["T_0"])
            self.material_nombre = "Insulated EPS"
            self.dH_rxn = float(d6["dH_rxn_cit"])

        if reset_sliders:
            self._slider_lock = True
            self.var_acid_vol.set(round(self.v_liq_ref, 1))
            self.var_bic_mass.set(round(self.m_bic_ref, 1))
            self.var_cup_cap.set(round(self.V_vaso_ref, 0))
            self._slider_lock = False

        self.v_liq_mL = float(self.var_acid_vol.get())
        self.m_bic_g = float(self.var_bic_mass.get())
        self.V_vaso_total = float(self.var_cup_cap.get())
        self.geom = TruncatedConeGeometry(self.tipo_reactor, self.V_vaso_total)

    # -----------------------------------------------------------------
    # UI CONSTRUCTION (SLEEK DARK SCIENTIFIC WORKBENCH)
    # -----------------------------------------------------------------
    def _build_ui(self):
        # 1. TOP HEADER BAR
        hdr = tk.Frame(self, bg=PALETTE["bg_deep"], padx=12, pady=7, highlightthickness=1, highlightbackground=PALETTE["bg_panel"])
        hdr.pack(side=tk.TOP, fill=tk.X)

        # Left badge + title
        title_box = tk.Frame(hdr, bg=PALETTE["bg_deep"])
        title_box.pack(side=tk.LEFT)
        badge = tk.Label(
            title_box, text="1 L CALORIMETRY TWIN", font=("Segoe UI", 8, "bold"),
            bg=PALETTE["cyan"], fg=PALETTE["bg_deep"], padx=7, pady=2
        )
        badge.pack(side=tk.LEFT, padx=(0, 8))

        lbl_stack = tk.Frame(title_box, bg=PALETTE["bg_deep"])
        lbl_stack.pack(side=tk.LEFT)
        tk.Label(
            lbl_stack, text="Bench-Scale Acid-Base Neutralization & Foam Dynamics",
            font=("Segoe UI", 10, "bold"), bg=PALETTE["bg_deep"], fg=PALETTE["text_hi"], anchor="w"
        ).pack(anchor="w")
        self.lbl_active_sys_sub = tk.Label(
            lbl_stack, text=self.SYSTEM_NAMES[self.tipo_reactor],
            font=("Segoe UI", 8, "bold"), bg=PALETTE["bg_deep"], fg=PALETTE["amber"], anchor="w"
        )
        self.lbl_active_sys_sub.pack(anchor="w")

        # Right author + action buttons + system switcher
        right_hdr = tk.Frame(hdr, bg=PALETTE["bg_deep"])
        right_hdr.pack(side=tk.RIGHT)

        # Segmented System Selector
        sys_seg = tk.Frame(right_hdr, bg=PALETTE["bg_panel"], padx=2, pady=2, highlightthickness=1, highlightbackground=PALETTE["border"])
        sys_seg.pack(side=tk.LEFT, padx=(0, 8))
        self.btn_sys_a = tk.Button(
            sys_seg, text="System A: PP Cup (1:1 Acetic)", font=("Segoe UI", 8, "bold"),
            relief=tk.FLAT, padx=9, pady=3, cursor="hand2",
            command=lambda: self.switch_system("reactor_a")
        )
        self.btn_sys_a.pack(side=tk.LEFT, padx=1)
        self.btn_sys_b = tk.Button(
            sys_seg, text="System B: EPS Cup (1:3 Citric)", font=("Segoe UI", 8, "bold"),
            relief=tk.FLAT, padx=9, pady=3, cursor="hand2",
            command=lambda: self.switch_system("reactor_b")
        )
        self.btn_sys_b.pack(side=tk.LEFT, padx=1)

        self.btn_edit_data = tk.Button(
            right_hdr, text="✎ Edit Lab Data", font=("Segoe UI", 8, "bold"),
            bg=PALETTE["bg_panel"], fg=PALETTE["cyan"], activebackground=PALETTE["bg_elev"],
            activeforeground="white", relief=tk.FLAT, padx=9, pady=4, cursor="hand2",
            highlightthickness=1, highlightbackground=PALETTE["cyan_btn"],
            command=self._open_data_editor
        )
        self.btn_edit_data.pack(side=tk.LEFT, padx=4)

        tk.Button(
            right_hdr, text="📈 Pop-Out 1D Plots", font=("Segoe UI", 8, "bold"),
            bg=PALETTE["cyan_btn"], fg="white", activebackground=PALETTE["cyan"],
            activeforeground=PALETTE["bg_deep"], relief=tk.FLAT, padx=9, pady=4, cursor="hand2",
            command=self._open_popout_1d
        ).pack(side=tk.LEFT, padx=4)

        tk.Label(
            right_hdr, text="Author: Dr. Abissaid Martínez Séptimo",
            font=("Segoe UI", 8, "bold"), bg=PALETTE["bg_deep"], fg=PALETTE["emerald"], padx=6
        ).pack(side=tk.LEFT, padx=(4, 0))

        # 2. MAIN WORKSPACE SPLIT (LEFT SIDEBAR + RIGHT VISUALIZATION STAGE)
        body = tk.Frame(self, bg=PALETTE["bg_main"])
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=6, pady=4)

        self.sidebar = DarkScrollableFrame(body, width=390)
        self.sidebar.pack(side=tk.LEFT, fill=tk.Y, expand=False, padx=(0, 6))
        self._build_sidebar(self.sidebar.interior)

        self.stage = tk.Frame(body, bg=PALETTE["bg_main"])
        self.stage.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self._build_stage(self.stage)

        self._sync_system_buttons()

    def _build_sidebar(self, parent):
        # --- SECTION 1: VESSEL, REAGENTS & STOICHIOMETRY ---
        sec1 = CollapsibleSection(parent, title="1. Vessel Parameters & Reagent Dosing", expanded=True)
        sec1.pack(fill=tk.X, pady=(0, 6))
        c1 = sec1.container

        self.lbl_vessel_spec = tk.Label(
            c1, text="", font=("Segoe UI", 8), bg=PALETTE["bg_deep"], fg=PALETTE["text_mid"],
            justify=tk.LEFT, anchor="w", wraplength=355, padx=8, pady=5,
            highlightthickness=1, highlightbackground=PALETTE["bg_elev"]
        )
        self.lbl_vessel_spec.pack(fill=tk.X, pady=(0, 6))

        # Dynamic active-system reagent checkboxes container (shows ONLY active system!)
        self.reagent_chk_box = tk.Frame(c1, bg=PALETTE["bg_panel"])
        self.reagent_chk_box.pack(fill=tk.X, pady=(0, 4))
        self.var_chk_acid = tk.BooleanVar(value=True)
        self.var_chk_pulp = tk.BooleanVar(value=True)
        self.var_chk_bic = tk.BooleanVar(value=True)
        self._rebuild_active_reagent_checkboxes()

        # Interactive Sliders + Spinboxes
        self._create_slider_control(
            c1, "Acid Feed Volume [mL]:", self.var_acid_vol, 20.0, 400.0, 5.0,
            fmt="{:.0f} mL", on_change=self._on_live_param_slider
        )
        self._create_slider_control(
            c1, "Solid NaHCO3 Mass [g]:", self.var_bic_mass, 1.0, 30.0, 0.5,
            fmt="{:.1f} g", on_change=self._on_live_param_slider
        )
        self._create_slider_control(
            c1, "Cup Nominal Capacity [mL]:", self.var_cup_cap, 250.0, 1500.0, 25.0,
            fmt="{:.0f} mL", on_change=self._on_live_param_slider
        )
        self._create_slider_control(
            c1, "Magnetic / Overhead Stirring [RPM]:", self.var_rpm, 0.0, 800.0, 10.0,
            fmt="{:.0f} RPM", on_change=self._on_rpm_slider
        )

        # Quick Demo Preset Buttons (Overflow Demo + Nominal Reset)
        preset_row = tk.Frame(c1, bg=PALETTE["bg_panel"])
        preset_row.pack(fill=tk.X, pady=(4, 5))
        tk.Button(
            preset_row, text="⚠ Trigger Overflow Demo (350 mL)", font=("Segoe UI", 8, "bold"),
            bg=PALETTE["red_btn"], fg="white", activebackground=PALETTE["red"], activeforeground="white",
            relief=tk.FLAT, padx=6, pady=4, cursor="hand2", command=self.trigger_overflow_demo
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3))
        tk.Button(
            preset_row, text="↺ Nominal 1,000 mL", font=("Segoe UI", 8, "bold"),
            bg=PALETTE["bg_elev"], fg=PALETTE["text_hi"], activebackground=PALETTE["border"],
            relief=tk.FLAT, padx=6, pady=4, cursor="hand2", command=self.reset_nominal_preset
        ).pack(side=tk.RIGHT, padx=(3, 0))

        # Stoichiometry & Containment Readout
        self.lbl_stoich_box = tk.Label(
            c1, text="", font=("Consolas", 8, "bold"), bg=PALETTE["bg_deep"], fg=PALETTE["cyan"],
            justify=tk.LEFT, anchor="w", padx=8, pady=5, highlightthickness=1, highlightbackground=PALETTE["bg_elev"]
        )
        self.lbl_stoich_box.pack(fill=tk.X, pady=(0, 4))

        self.lbl_containment_badge = tk.Label(
            c1, text="SAFE CONTAINMENT", font=("Segoe UI", 8, "bold"),
            bg="#064e3b", fg="#6ee7b7", padx=8, pady=4, anchor="w"
        )
        self.lbl_containment_badge.pack(fill=tk.X)

        # --- SECTION 2: MARANGONI FOAM CONTROL & THERMAL BATH ---
        sec2 = CollapsibleSection(parent, title="2. Foam Suppression & Thermal Boundary", expanded=True)
        sec2.pack(fill=tk.X, pady=(0, 6))
        c2 = sec2.container

        tk.Label(
            c2, text="Marangoni Interfacial Antifoam (Ethanol):",
            font=("Segoe UI", 8, "bold"), bg=PALETTE["bg_panel"], fg=PALETTE["text_mid"], anchor="w"
        ).pack(fill=tk.X, pady=(0, 3))

        eth_row = tk.Frame(c2, bg=PALETTE["bg_panel"])
        eth_row.pack(fill=tk.X, pady=(0, 3))
        tk.Button(
            eth_row, text="💧 Drop Ethanol (~0.05 mL)", font=("Segoe UI", 8, "bold"),
            bg=PALETTE["violet_btn"], fg="white", activebackground=PALETTE["violet"],
            relief=tk.FLAT, padx=8, pady=5, cursor="hand2", command=self._accion_inyectar_etanol
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3))
        tk.Button(
            eth_row, text="↺ Restore Foam", font=("Segoe UI", 8, "bold"),
            bg=PALETTE["bg_elev"], fg="white", activebackground=PALETTE["border"],
            relief=tk.FLAT, padx=8, pady=5, cursor="hand2", command=self._accion_restaurar_espuma
        ).pack(side=tk.RIGHT, padx=(3, 0))

        self.var_chk_eth_auto = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            c2, text="Auto-dose ethanol drop near cup rim (≥ 95% fill)",
            variable=self.var_chk_eth_auto, style="Dark.TCheckbutton",
            command=self._on_toggle_etanol_auto
        ).pack(anchor="w", pady=(0, 6))

        tk.Label(
            c2, text="External Thermal Boundary (Switchable Live):",
            font=("Segoe UI", 8, "bold"), bg=PALETTE["bg_panel"], fg=PALETTE["text_mid"], anchor="w"
        ).pack(fill=tk.X, pady=(2, 3))

        self._bath_buttons = {}
        baths = [
            ("ice", "🧊 Ice-Water Bath (0 °C)", PALETTE["cyan_btn"]),
            ("air", "💨 Ambient Lab Air (25 °C)", PALETTE["bg_elev"]),
            ("warm", "🔥 Warm Water Bath (38 °C)", PALETTE["amber_btn"]),
        ]
        for key, txt, col in baths:
            btn = tk.Button(
                c2, text=txt, font=("Segoe UI", 8, "bold"),
                bg=col, fg="white", relief=tk.FLAT, padx=8, pady=4, cursor="hand2",
                command=lambda k=key: self._aplicar_entorno_termico(k)
            )
            btn.pack(fill=tk.X, pady=1)
            self._bath_buttons[key] = (btn, col)

        self.lbl_bath_status = tk.Label(
            c2, text="", font=("Segoe UI", 8, "italic"),
            bg=PALETTE["bg_deep"], fg=PALETTE["cyan"], anchor="w", padx=6, pady=4
        )
        self.lbl_bath_status.pack(fill=tk.X, pady=(4, 5))

        tk.Button(
            c2, text="🧪 Rinse & Reset Vessel (t = 0 s)", font=("Segoe UI", 8, "bold"),
            bg="#334155", fg=PALETTE["text_hi"], activebackground=PALETTE["border"],
            relief=tk.FLAT, padx=8, pady=4, cursor="hand2", command=self._accion_vaciar_vaso
        ).pack(fill=tk.X)

        # --- SECTION 3: CALORIMETRY & HYDRODYNAMIC CALCULATION SHEET ---
        sec3 = CollapsibleSection(parent, title="3. Calorimetry & Hydrodynamic Calculation Sheet", expanded=False)
        sec3.pack(fill=tk.X, pady=(0, 4))
        self.lbl_calc_sheet = tk.Label(
            sec3.container, text="", font=("Consolas", 8), bg=PALETTE["bg_deep"], fg=PALETTE["text_mid"],
            justify=tk.LEFT, anchor="w", padx=8, pady=6
        )
        self.lbl_calc_sheet.pack(fill=tk.X)

        self._sync_bath_buttons()

    def _create_slider_control(self, parent, label_text, tk_var, vmin, vmax, step, fmt, on_change):
        wrap = tk.Frame(parent, bg=PALETTE["bg_panel"])
        wrap.pack(fill=tk.X, pady=2)

        top = tk.Frame(wrap, bg=PALETTE["bg_panel"])
        top.pack(fill=tk.X)
        tk.Label(top, text=label_text, font=("Segoe UI", 8, "bold"), bg=PALETTE["bg_panel"], fg=PALETTE["text_mid"]).pack(side=tk.LEFT)

        val_lbl = tk.Label(top, text=fmt.format(tk_var.get()), font=("Consolas", 8, "bold"), bg=PALETTE["bg_panel"], fg=PALETTE["cyan"])
        val_lbl.pack(side=tk.RIGHT)

        row = tk.Frame(wrap, bg=PALETTE["bg_panel"])
        row.pack(fill=tk.X)

        def _scale_cb(v):
            if self._slider_lock:
                val_lbl.config(text=fmt.format(float(v)))
                return
            snapped = round(float(v) / step) * step
            snapped = max(vmin, min(vmax, snapped))
            self._slider_lock = True
            tk_var.set(snapped)
            self._slider_lock = False
            val_lbl.config(text=fmt.format(snapped))
            on_change()

        def _spin_cb(*_args):
            if self._slider_lock:
                return
            try:
                val = max(vmin, min(vmax, float(tk_var.get())))
                self._slider_lock = True
                tk_var.set(val)
                self._slider_lock = False
                val_lbl.config(text=fmt.format(val))
                on_change()
            except Exception:
                pass

        scale = ttk.Scale(row, from_=vmin, to=vmax, variable=tk_var, orient=tk.HORIZONTAL, style="Dark.Horizontal.TScale", command=_scale_cb)
        scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))

        spin = tk.Spinbox(
            row, from_=vmin, to=vmax, increment=step, textvariable=tk_var, width=6,
            font=("Consolas", 8, "bold"), bg=PALETTE["bg_deep"], fg=PALETTE["text_hi"],
            buttonbackground=PALETTE["bg_elev"], insertbackground="white", relief=tk.FLAT,
            command=_spin_cb
        )
        spin.bind("<Return>", _spin_cb)
        spin.bind("<FocusOut>", _spin_cb)
        spin.pack(side=tk.RIGHT)

        # Store formatter refresher
        if not hasattr(self, "_slider_labels"):
            self._slider_labels = []
        self._slider_labels.append((tk_var, val_lbl, fmt))

    def _refresh_slider_labels(self):
        for var, lbl, fmt in getattr(self, "_slider_labels", []):
            try:
                lbl.config(text=fmt.format(float(var.get())))
            except Exception:
                pass

    def _rebuild_active_reagent_checkboxes(self):
        for w in self.reagent_chk_box.winfo_children():
            w.destroy()

        v_mL = float(self.var_acid_vol.get())
        m_g = float(self.var_bic_mass.get())

        if self.tipo_reactor == "reactor_a":
            self.var_chk_acid.set(self.lab_ops["dose_acid_a"])
            self.var_chk_bic.set(self.lab_ops["dose_bicarb_a"])

            self.chk_acid_live = ttk.Checkbutton(
                self.reagent_chk_box,
                text=f"Dose Acetic Acid 5.0% w/v ({v_mL:.0f} mL)",
                variable=self.var_chk_acid,
                style="Dark.TCheckbutton",
                command=self._on_reagent_toggle,
            )
            self.chk_acid_live.pack(anchor="w", pady=1)

            self.chk_bic_live = ttk.Checkbutton(
                self.reagent_chk_box,
                text=f"Dose Solid NaHCO3 ({m_g:.1f} g)",
                variable=self.var_chk_bic,
                style="Dark.TCheckbutton",
                command=self._on_reagent_toggle,
            )
            self.chk_bic_live.pack(anchor="w", pady=1)
        else:
            self.var_chk_acid.set(self.lab_ops["dose_acid_b"])
            self.var_chk_pulp.set(self.lab_ops["filter_pulp_b"])
            self.var_chk_bic.set(self.lab_ops["dose_bicarb_b"])

            self.chk_acid_live = ttk.Checkbutton(
                self.reagent_chk_box,
                text=f"Dose Citric Acid 5.5% w/v ({v_mL:.0f} mL)",
                variable=self.var_chk_acid,
                style="Dark.TCheckbutton",
                command=self._on_reagent_toggle,
            )
            self.chk_acid_live.pack(anchor="w", pady=1)

            self.chk_pulp_live = ttk.Checkbutton(
                self.reagent_chk_box,
                text="Pre-Filter Suspended Citrus Pulp (Fine Mesh)",
                variable=self.var_chk_pulp,
                style="Dark.TCheckbutton",
                command=self._on_reagent_toggle,
            )
            self.chk_pulp_live.pack(anchor="w", pady=1)

            self.chk_bic_live = ttk.Checkbutton(
                self.reagent_chk_box,
                text=f"Dose Solid NaHCO3 ({m_g:.1f} g)",
                variable=self.var_chk_bic,
                style="Dark.TCheckbutton",
                command=self._on_reagent_toggle,
            )
            self.chk_bic_live.pack(anchor="w", pady=1)

    def _update_reagent_checkbox_texts(self):
        v_mL = float(self.var_acid_vol.get())
        m_g = float(self.var_bic_mass.get())
        if hasattr(self, "chk_acid_live") and self.chk_acid_live.winfo_exists():
            if self.tipo_reactor == "reactor_a":
                self.chk_acid_live.config(text=f"Dose Acetic Acid 5.0% w/v ({v_mL:.0f} mL)")
            else:
                self.chk_acid_live.config(text=f"Dose Citric Acid 5.5% w/v ({v_mL:.0f} mL)")
        if hasattr(self, "chk_bic_live") and self.chk_bic_live.winfo_exists():
            self.chk_bic_live.config(text=f"Dose Solid NaHCO3 ({m_g:.1f} g)")

    # -----------------------------------------------------------------
    # RIGHT STAGE: LIVE KPI STRIP + VIEW SELECTOR + CANVAS + PLAYBACK
    # -----------------------------------------------------------------
    def _build_stage(self, parent):
        # 1. LIVE 4-CARD KPI TELEMETRY STRIP (Always visible!)
        kpi_row = tk.Frame(parent, bg=PALETTE["bg_main"])
        kpi_row.pack(side=tk.TOP, fill=tk.X, pady=(0, 5))
        for col_i in range(4):
            kpi_row.columnconfigure(col_i, weight=1, uniform="kpi")

        self.kpi_temp = self._make_kpi_card(kpi_row, 0, "IMMERSED THERMOMETER", PALETTE["cyan"])
        self.kpi_mass = self._make_kpi_card(kpi_row, 1, "DIGITAL BALANCE", PALETTE["emerald"])
        self.kpi_foam = self._make_kpi_card(kpi_row, 2, "FOAM & FREEBOARD", PALETTE["violet"])
        self.kpi_conv = self._make_kpi_card(kpi_row, 3, "REACTION PROGRESS", PALETTE["amber"])

        # 2. VIEW MODE & COLOR FIELD BAR + NON-BLOCKING STATUS TOAST
        vbar = tk.Frame(parent, bg=PALETTE["bg_panel"], padx=8, pady=5, highlightthickness=1, highlightbackground=PALETTE["bg_elev"])
        vbar.pack(side=tk.TOP, fill=tk.X, pady=(0, 4))

        tk.Label(vbar, text="View:", font=("Segoe UI", 8, "bold"), bg=PALETTE["bg_panel"], fg=PALETTE["text_dim"]).pack(side=tk.LEFT, padx=(0, 4))

        self._view_buttons = {}
        views = [
            ("SPLIT", "📊 Split View (2D CFD + Live 1D Curves)"),
            ("3D", "🔮 3D Particle Twin"),
            ("2D", "🗺 2D Meridional CFD"),
        ]
        for key, label in views:
            btn = tk.Button(
                vbar, text=label, font=("Segoe UI", 8, "bold"),
                relief=tk.FLAT, padx=9, pady=3, cursor="hand2",
                command=lambda m=key: self.set_view_mode(m)
            )
            btn.pack(side=tk.LEFT, padx=2)
            self._view_buttons[key] = btn

        # Color Field Segmented Selector (Temperature <-> Conversion)
        field_box = tk.Frame(vbar, bg=PALETTE["bg_panel"])
        field_box.pack(side=tk.RIGHT)
        tk.Label(field_box, text="Color Field:", font=("Segoe UI", 8, "bold"), bg=PALETTE["bg_panel"], fg=PALETTE["text_dim"]).pack(side=tk.LEFT, padx=(0, 4))

        self._field_buttons = {}
        for fkey, flbl in [("Temperature", "Temperature [°C]"), ("Conversion", "Conversion [%]")]:
            b = tk.Button(
                field_box, text=flbl, font=("Segoe UI", 8, "bold"),
                relief=tk.FLAT, padx=8, pady=3, cursor="hand2",
                command=lambda k=fkey: self.set_color_field(k)
            )
            b.pack(side=tk.LEFT, padx=1)
            self._field_buttons[fkey] = b

        # Non-blocking live status toast inside view bar
        self.lbl_toast = tk.Label(
            vbar, text="", font=("Segoe UI", 8, "bold"),
            bg=PALETTE["bg_panel"], fg=PALETTE["emerald"], padx=8
        )
        self.lbl_toast.pack(side=tk.LEFT, padx=8)

        # 3. MATPLOTLIB FIGURE CANVAS
        self.fig = plt.figure(figsize=(8.6, 5.1), facecolor=PALETTE["bg_main"])
        self.canvas = FigureCanvasTkAgg(self.fig, master=parent)
        self.canvas.get_tk_widget().configure(bg=PALETTE["bg_main"], highlightthickness=1, highlightbackground=PALETTE["bg_elev"])
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # 4. PLAYBACK & TIME SCRUBBER TRANSPORT BAR
        ctrl = tk.Frame(parent, bg=PALETTE["bg_deep"], padx=10, pady=6, highlightthickness=1, highlightbackground=PALETTE["bg_panel"])
        ctrl.pack(side=tk.BOTTOM, fill=tk.X, pady=(4, 0))

        row1 = tk.Frame(ctrl, bg=PALETTE["bg_deep"])
        row1.pack(fill=tk.X, pady=(0, 4))

        self.btn_play_pause = tk.Button(
            row1, text="▶ Play", font=("Segoe UI", 9, "bold"),
            bg=PALETTE["emerald_btn"], fg="white", relief=tk.FLAT,
            width=8, pady=2, cursor="hand2", command=self._alternar_play_pausa
        )
        self.btn_play_pause.pack(side=tk.LEFT, padx=(0, 4))

        tk.Button(
            row1, text="⟲ Reset (t = 0)", font=("Segoe UI", 8, "bold"),
            bg=PALETTE["bg_panel"], fg=PALETTE["text_hi"], activebackground=PALETTE["bg_elev"],
            relief=tk.FLAT, padx=8, pady=3, cursor="hand2", command=self._detener_animacion
        ).pack(side=tk.LEFT, padx=(0, 6))

        # Speed selector pills (1x, 2x, 5x, 10x)
        tk.Label(row1, text="Speed:", font=("Segoe UI", 8, "bold"), bg=PALETTE["bg_deep"], fg=PALETTE["text_dim"]).pack(side=tk.LEFT, padx=(0, 2))
        self._speed_buttons = {}
        for spd in [1.0, 2.0, 5.0, 10.0]:
            b = tk.Button(
                row1, text=f"{int(spd)}x", font=("Segoe UI", 8, "bold"),
                relief=tk.FLAT, padx=6, pady=2, cursor="hand2",
                command=lambda s=spd: self._cambiar_velocidad(s)
            )
            b.pack(side=tk.LEFT, padx=1)
            self._speed_buttons[spd] = b
        self._cambiar_velocidad(1.0)

        tk.Button(
            row1, text="◀ -1 s", font=("Segoe UI", 8, "bold"),
            bg=PALETTE["bg_panel"], fg="white", relief=tk.FLAT, padx=6, pady=2,
            cursor="hand2", command=lambda: self._ajustar_tiempo_delta(-1.0)
        ).pack(side=tk.LEFT, padx=(8, 3))

        self.scale_frame = ttk.Scale(
            row1, from_=0.0, to=self.t_max_sim, variable=self.var_t_scrubber,
            orient=tk.HORIZONTAL, style="Dark.Horizontal.TScale", command=self._on_scrubber_change
        )
        self.scale_frame.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)

        tk.Button(
            row1, text="▶ +1 s", font=("Segoe UI", 8, "bold"),
            bg=PALETTE["bg_panel"], fg="white", relief=tk.FLAT, padx=6, pady=2,
            cursor="hand2", command=lambda: self._ajustar_tiempo_delta(1.0)
        ).pack(side=tk.LEFT, padx=(3, 6))

        self.lbl_tiempo_anim = tk.Label(
            row1, text="t =   0.0 s / 300 s", font=("Consolas", 9, "bold"),
            bg=PALETTE["bg_panel"], fg=PALETTE["cyan"], padx=8, pady=2
        )
        self.lbl_tiempo_anim.pack(side=tk.RIGHT)

        # Row 2: Horizon presets + compact Matplotlib zoom/save toolbar
        row2 = tk.Frame(ctrl, bg=PALETTE["bg_deep"])
        row2.pack(fill=tk.X)

        tk.Label(row2, text="Time Horizon [s]:", font=("Segoe UI", 8, "bold"), bg=PALETTE["bg_deep"], fg=PALETTE["text_dim"]).pack(side=tk.LEFT)
        ent_t = ttk.Entry(row2, textvariable=self.var_t_max, width=6, style="Dark.TEntry")
        ent_t.pack(side=tk.LEFT, padx=4)
        ent_t.bind("<Return>", lambda _e: self._aplicar_t_max())

        tk.Button(
            row2, text="Apply", font=("Segoe UI", 8, "bold"),
            bg=PALETTE["cyan_btn"], fg="white", relief=tk.FLAT, padx=6, pady=1,
            cursor="hand2", command=self._aplicar_t_max
        ).pack(side=tk.LEFT, padx=(0, 8))

        tk.Label(row2, text="Presets:", font=("Segoe UI", 8), bg=PALETTE["bg_deep"], fg=PALETTE["text_dim"]).pack(side=tk.LEFT, padx=(0, 3))
        for pt in [60, 120, 180, 300, 600]:
            tk.Button(
                row2, text=f"{pt} s", font=("Segoe UI", 8, "bold"),
                bg=PALETTE["bg_panel"], fg=PALETTE["text_mid"], activebackground=PALETTE["bg_elev"],
                relief=tk.FLAT, padx=6, pady=1, cursor="hand2",
                command=lambda v=pt: self._fijar_t_max(v)
            ).pack(side=tk.LEFT, padx=1)

        tk.Label(
            row2,
            text="1 L Truncated-Cone Calorimetry Digital Twin  •  Author: Dr. Abissaid Martínez Séptimo",
            font=("Segoe UI", 8), bg=PALETTE["bg_deep"], fg=PALETTE["text_dim"]
        ).pack(side=tk.RIGHT)

        self._sync_view_and_field_buttons()

    def _make_kpi_card(self, parent, col, title, accent_color):
        card = tk.Frame(
            parent, bg=PALETTE["bg_panel"], padx=10, pady=6,
            highlightthickness=1, highlightbackground=accent_color
        )
        card.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else 4, 0))

        lbl_hdr = tk.Label(
            card, text=title, font=("Segoe UI", 7, "bold"),
            bg=PALETTE["bg_panel"], fg=accent_color, anchor="w"
        )
        lbl_hdr.pack(fill=tk.X)

        lbl_main = tk.Label(
            card, text="--", font=("Consolas", 13, "bold"),
            bg=PALETTE["bg_panel"], fg=PALETTE["text_hi"], anchor="w"
        )
        lbl_main.pack(fill=tk.X, pady=(1, 0))

        lbl_sub = tk.Label(
            card, text="--", font=("Segoe UI", 8),
            bg=PALETTE["bg_panel"], fg=PALETTE["text_mid"], anchor="w"
        )
        lbl_sub.pack(fill=tk.X)

        return {"frame": card, "hdr": lbl_hdr, "main": lbl_main, "sub": lbl_sub, "accent": accent_color}

    # -----------------------------------------------------------------
    # NON-BLOCKING TOAST & BUTTON STATE HELPERS
    # -----------------------------------------------------------------
    def show_toast(self, message, color=None, duration_ms=4200):
        if not hasattr(self, "lbl_toast"):
            return
        if self._toast_after_id is not None:
            try:
                self.after_cancel(self._toast_after_id)
            except Exception:
                pass
        self.lbl_toast.config(text=message, fg=color or PALETTE["emerald"])
        self._toast_after_id = self.after(duration_ms, lambda: self.lbl_toast.config(text=""))

    def _sync_system_buttons(self):
        is_a = self.tipo_reactor == "reactor_a"
        self.btn_sys_a.config(
            bg=PALETTE["cyan"] if is_a else PALETTE["bg_panel"],
            fg=PALETTE["bg_deep"] if is_a else PALETTE["text_mid"],
        )
        self.btn_sys_b.config(
            bg=PALETTE["amber"] if not is_a else PALETTE["bg_panel"],
            fg=PALETTE["bg_deep"] if not is_a else PALETTE["text_mid"],
        )
        self.lbl_active_sys_sub.config(
            text=self.SYSTEM_NAMES[self.tipo_reactor],
            fg=PALETTE["cyan"] if is_a else PALETTE["amber"],
        )

    def _sync_view_and_field_buttons(self):
        cur_v = self.var_modo_vista.get()
        for k, btn in getattr(self, "_view_buttons", {}).items():
            sel = k == cur_v
            btn.config(
                bg=PALETTE["cyan"] if sel else PALETTE["bg_deep"],
                fg=PALETTE["bg_deep"] if sel else PALETTE["text_mid"],
            )
        cur_f = self.var_campo_3d.get()
        for k, btn in getattr(self, "_field_buttons", {}).items():
            sel = k == cur_f
            btn.config(
                bg=PALETTE["amber"] if sel else PALETTE["bg_deep"],
                fg=PALETTE["bg_deep"] if sel else PALETTE["text_mid"],
            )

    def _sync_bath_buttons(self):
        cur_b = self.lab_ops.get("thermal_bath", "air")
        is_pp = self.tipo_reactor == "reactor_a"
        for k, (btn, base_col) in getattr(self, "_bath_buttons", {}).items():
            sel = k == cur_b
            btn.config(
                bg=base_col if sel else PALETTE["bg_deep"],
                fg="white" if sel else PALETTE["text_mid"],
                highlightthickness=2 if sel else 1,
                highlightbackground=PALETTE["text_hi"] if sel else PALETTE["bg_elev"],
            )
        if cur_b == "ice":
            u_val = 283.21 if is_pp else 11.85
            txt = f"Active: Ice-Water Bath (0 °C)  |  U = {u_val:.2f} W/(m²·K)"
        elif cur_b == "warm":
            u_val = 150.0 if is_pp else 8.0
            txt = f"Active: Warm Water Bath (38 °C)  |  U = {u_val:.1f} W/(m²·K)"
        else:
            u_val = 20.0 if is_pp else 5.5
            txt = f"Active: Ambient Lab Air (25 °C)  |  U = {u_val:.1f} W/(m²·K)"
        if hasattr(self, "lbl_bath_status"):
            self.lbl_bath_status.config(text=txt)

    # -----------------------------------------------------------------
    # INTERACTIVE EVENT HANDLERS
    # -----------------------------------------------------------------
    def switch_system(self, new_system):
        if new_system not in ("reactor_a", "reactor_b") or new_system == self.tipo_reactor:
            return
        was_playing = self._anim_playing
        self._pausar_animacion()
        self.tipo_reactor = new_system
        self.t_etanol_inyectado = None
        self.marangoni_activo = False
        self._sync_params_from_dataset(reset_sliders=True)
        self._refresh_slider_labels()
        self._rebuild_active_reagent_checkboxes()
        self._sync_system_buttons()
        self._sync_bath_buttons()
        self._layout_initialized_for = None
        self._simular_completo(preserve_time=False)
        self.show_toast(f"Switched to {self.SYSTEM_NAMES[new_system]}", PALETTE["cyan"])
        if was_playing:
            self._reproducir_animacion()

    def set_view_mode(self, mode):
        if mode not in ("SPLIT", "3D", "2D"):
            return
        self.var_modo_vista.set(mode)
        self._sync_view_and_field_buttons()
        self._on_cambio_modo_vista()

    def set_color_field(self, field_name):
        if field_name not in ("Temperature", "Conversion"):
            return
        self.var_campo_3d.set(field_name)
        self._sync_view_and_field_buttons()
        self._on_cambio_campo()

    def _on_cambio_campo(self):
        """Updates 3D/2D/Split colormap, color limits, colorbar label, and plot title."""
        if self._historial is None:
            return
        modo = self.var_modo_vista.get()
        idx = getattr(self, "_anim_current_idx", 0)
        if modo == "3D":
            self._layout_initialized_for = None
            self._ensure_view_layout()
            self._mostrar_frame(idx)
        else:
            self._cbar_field_key = None
            self._mostrar_frame(idx)

    def _on_live_param_slider(self):
        self.v_liq_mL = float(self.var_acid_vol.get())
        self.m_bic_g = float(self.var_bic_mass.get())
        self.V_vaso_total = float(self.var_cup_cap.get())
        self.geom = TruncatedConeGeometry(self.tipo_reactor, self.V_vaso_total)
        self._update_reagent_checkbox_texts()
        if self.var_modo_vista.get() == "3D":
            self._layout_initialized_for = None
        self._simular_completo(preserve_time=True)

    def _on_rpm_slider(self):
        rpm = float(self.var_rpm.get())
        if self._historial is not None:
            self._historial["RPM"] = rpm
        self._mostrar_frame(getattr(self, "_anim_current_idx", 0))

    def _on_reagent_toggle(self):
        if self.tipo_reactor == "reactor_a":
            self.lab_ops["dose_acid_a"] = bool(self.var_chk_acid.get())
            self.lab_ops["dose_bicarb_a"] = bool(self.var_chk_bic.get())
        else:
            self.lab_ops["dose_acid_b"] = bool(self.var_chk_acid.get())
            self.lab_ops["filter_pulp_b"] = bool(self.var_chk_pulp.get())
            self.lab_ops["dose_bicarb_b"] = bool(self.var_chk_bic.get())
        if self.var_modo_vista.get() == "3D":
            self._layout_initialized_for = None
        self._simular_completo(preserve_time=True)

    def trigger_overflow_demo(self):
        """One-click preset demonstrating active CO2 foam overflow in a 350 mL cup."""
        self._slider_lock = True
        self.var_acid_vol.set(100.0)
        self.var_bic_mass.set(10.0)
        self.var_cup_cap.set(350.0)
        self._slider_lock = False
        self._refresh_slider_labels()

        if self.tipo_reactor == "reactor_a":
            self.lab_ops["dose_acid_a"] = True
            self.lab_ops["dose_bicarb_a"] = True
        else:
            self.lab_ops["dose_acid_b"] = True
            self.lab_ops["dose_bicarb_b"] = True
        self.lab_ops["ethanol_auto"] = False
        self.var_chk_eth_auto.set(False)
        self.t_etanol_inyectado = None
        self.marangoni_activo = False
        self._rebuild_active_reagent_checkboxes()

        self.v_liq_mL = 100.0
        self.m_bic_g = 10.0
        self.V_vaso_total = 350.0
        self.geom = TruncatedConeGeometry(self.tipo_reactor, 350.0)
        self._layout_initialized_for = None
        self._simular_completo(preserve_time=False)
        # Jump to t = 22 s where overflow is actively cresting over the rim
        t_peak = min(22.0, self.t_max_sim * 0.5)
        self.var_t_scrubber.set(t_peak)
        self._anim_current_idx = -1
        self._on_scrubber_change(t_peak)
        self.show_toast("⚠ Overflow Demo (350 mL cup): Click 'Drop Ethanol' to collapse foam!", PALETTE["red"])

    def reset_nominal_preset(self):
        """Restores calibrated 1,000 mL cup, 100 mL acid, and 10.0 g NaHCO3."""
        self.t_etanol_inyectado = None
        self.marangoni_activo = False
        self.lab_ops["ethanol_auto"] = False
        self.var_chk_eth_auto.set(False)
        self.lab_ops["thermal_bath"] = "air"
        if self.tipo_reactor == "reactor_a":
            self.lab_ops["dose_acid_a"] = True
            self.lab_ops["dose_bicarb_a"] = True
        else:
            self.lab_ops["dose_acid_b"] = True
            self.lab_ops["filter_pulp_b"] = True
            self.lab_ops["dose_bicarb_b"] = True
        self._sync_params_from_dataset(reset_sliders=True)
        self._refresh_slider_labels()
        self._rebuild_active_reagent_checkboxes()
        self._sync_bath_buttons()
        self._layout_initialized_for = None
        self._simular_completo(preserve_time=False)
        self.show_toast("↺ Restored nominal 1,000 mL benchmark configuration.", PALETTE["cyan"])

    def _on_toggle_etanol_auto(self):
        self.lab_ops["ethanol_auto"] = bool(self.var_chk_eth_auto.get())
        if not self.lab_ops["ethanol_auto"] and not self.marangoni_activo:
            self.t_etanol_inyectado = None
        self._simular_completo(preserve_time=True)
        state_str = "enabled" if self.lab_ops["ethanol_auto"] else "disabled"
        self.show_toast(f"Auto-ethanol rim protection {state_str}.", PALETTE["violet"])

    def _accion_inyectar_etanol(self):
        """Live Marangoni foam collapse injected at current timestamp without freezing playback."""
        if self._historial is None:
            return
        h = self._historial
        t = h["t"]
        t_act = float(self.var_t_scrubber.get())
        idx = max(0, min(int(np.searchsorted(t, t_act, side="right") - 1), len(t) - 1))

        self.t_etanol_inyectado = float(t[idx])
        self.marangoni_activo = True

        # Instant forward foam collapse from idx onward (preserves prior thermal/bath history!)
        v_alim = self._obtener_volumen_alimentado()
        geom = h["geom"]
        h_liq_cm = h["h_liq_cm"]
        area_sup_cm2 = np.pi * (geom.R_sup_cm ** 2)
        v_esp_max = h["v_esp_max"]
        eta_mt = h["eta_mt"]
        t_rxn = max(h["t_rxn"], 0.1)

        for i in range(idx, len(t)):
            tc = t[i]
            if tc <= t_rxn:
                v_esp = v_esp_max * math.sin(0.5 * math.pi * min(tc / t_rxn, 1.0)) * eta_mt
            else:
                v_esp = v_esp_max * math.exp(-(tc - t_rxn) / 180.0) * eta_mt
            dt_et = max(0.0, tc - self.t_etanol_inyectado)
            v_esp = v_esp * math.exp(-dt_et / 0.5)
            v_esp = 0.0 if v_esp < 1e-4 else v_esp
            v_ap_i = v_alim + v_esp
            h["hist_V_espuma"][i] = v_esp
            h["hist_V_aparente"][i] = v_ap_i
            if v_ap_i <= self.V_vaso_total:
                h_ap_i, v_der_i = geom.height_from_volume_cm(v_ap_i), 0.0
            else:
                v_der_i = v_ap_i - self.V_vaso_total
                h_ap_i = geom.H_vaso_cm + (v_der_i / max(area_sup_cm2, 1e-4))
            h["hist_h_aparente"][i] = h_ap_i
            h["hist_h_espuma"][i] = max(0.0, h_ap_i - h_liq_cm)
            h["hist_v_derrame"][i] = v_der_i

        # Record Marangoni event marker on 1D curves
        h["eventos"] = [e for e in h["eventos"] if "Ethanol" not in e.get("nombre", "")]
        h["eventos"].append({"idx": idx, "t": self.t_etanol_inyectado, "nombre": "Ethanol Drop"})

        self._actualizar_resumen_panel_lateral()
        self._refresh_1d_views(idx)
        self._mostrar_frame(idx)
        self.show_toast(
            f"💧 Ethanol drop (~0.05 mL) at t = {self.t_etanol_inyectado:.1f} s — Marangoni foam collapse!",
            PALETTE["violet"],
        )

    def _accion_restaurar_espuma(self):
        """Removes ethanol antifoam suppression and restores natural CO2 foam column."""
        self.t_etanol_inyectado = None
        self.marangoni_activo = False
        self.lab_ops["ethanol_auto"] = False
        self.var_chk_eth_auto.set(False)
        self._simular_completo(preserve_time=True)
        self.show_toast("↺ Ethanol antifoam cleared — natural CO2 foam restored.", PALETTE["cyan"])

    def _aplicar_entorno_termico(self, bath_key):
        """Switches external thermal bath on-the-fly from current timestamp onward."""
        self.lab_ops["thermal_bath"] = bath_key
        is_pp = self.tipo_reactor == "reactor_a"

        if bath_key == "ice":
            new_Text, new_U, ev_name = 0.0, (283.21 if is_pp else 11.85), "Ice Bath (0 °C)"
        elif bath_key == "warm":
            new_Text, new_U, ev_name = 38.0, (150.0 if is_pp else 8.0), "Warm Bath (38 °C)"
        else:
            new_Text, new_U, ev_name = 25.0, (20.0 if is_pp else 5.5), "Lab Air (25 °C)"

        self._sync_bath_buttons()
        t_now = float(self.var_t_scrubber.get())
        if t_now <= 0.05:
            self._simular_completo(preserve_time=False)
        else:
            self._recalcular_on_the_fly(nuevo_Text=new_Text, nuevo_U=new_U, nombre_evento=ev_name)
        if self.var_modo_vista.get() == "3D":
            self._layout_initialized_for = None
            self._ensure_view_layout()
            self._mostrar_frame(getattr(self, "_anim_current_idx", 0))
        self.show_toast(f"Switched thermal boundary to {ev_name} (U = {new_U:.1f} W/m²·K).", PALETTE["amber"])

    def _accion_vaciar_vaso(self):
        """Resets vessel clock and clears dynamic events without blocking popups."""
        self._pausar_animacion()
        self.t_etanol_inyectado = None
        self.marangoni_activo = False
        self._simular_completo(preserve_time=False)
        self.show_toast("🧪 Vessel rinsed and reset to t = 0.0 s.", PALETTE["emerald"])

    def _open_data_editor(self):
        LabDataEditorModal(self, self.datos, on_apply_callback=self._on_custom_data_applied)

    def _on_custom_data_applied(self, updated_data):
        self.datos = updated_data
        self.custom_data_active = True
        self.btn_edit_data.config(text="✎ Lab Data (Custom Active)")
        self._sync_params_from_dataset(reset_sliders=True)
        self._refresh_slider_labels()
        self._rebuild_active_reagent_checkboxes()
        self._layout_initialized_for = None
        self._simular_completo(preserve_time=False)
        self.show_toast("✓ Custom experimental dataset applied to Digital Twin.", PALETTE["emerald"])

    def _open_popout_1d(self):
        if self._popout_1d is not None:
            try:
                self._popout_1d.lift()
                return
            except Exception:
                self._popout_1d = None
        self._popout_1d = PopOut1DPlotsWindow(self, self._historial)
        self._popout_1d.update_cursor(getattr(self, "_anim_current_idx", 0))

    # -----------------------------------------------------------------
    # CORE CALORIMETRY, MASS-BALANCE & FOAM SIMULATION ENGINE
    # -----------------------------------------------------------------
    def _obtener_volumen_alimentado(self):
        if self.tipo_reactor == "reactor_a":
            return float(self.v_liq_mL) if self.lab_ops["dose_acid_a"] else 0.0
        if not self.lab_ops["dose_acid_b"]:
            return 0.0
        pulp_vol_factor = 1.0 if self.lab_ops["filter_pulp_b"] else 1.04
        return float(self.v_liq_mL) * pulp_vol_factor

    def _obtener_masa_solido_alimentado(self):
        if self.tipo_reactor == "reactor_a":
            return float(self.m_bic_g) if self.lab_ops["dose_bicarb_a"] else 0.0
        return float(self.m_bic_g) if self.lab_ops["dose_bicarb_b"] else 0.0

    def _compute_peak_foam_mL(self, n_co2_mol, n_co2_ref):
        """Scales peak CO2 foam physically with actual evolved CO2 moles and pulp retention."""
        if n_co2_mol <= 1e-9:
            return 0.0
        base_foam = max(0.0, float(self.V_ap_max_ref) - float(self.v_liq_ref))
        if base_foam <= 1.0:
            base_foam = 350.0 if self.tipo_reactor == "reactor_a" else 380.0
        pulp_foam_boost = 1.0
        if self.tipo_reactor == "reactor_b" and not self.lab_ops["filter_pulp_b"]:
            pulp_foam_boost = 1.22  # Suspended citrus pulp stabilizes foam lamellae
        return base_foam * (n_co2_mol / max(n_co2_ref, 1e-6)) * pulp_foam_boost

    def _simular_completo(self, preserve_time=False):
        """Integrates the coupled mass, energy, and foam balance from t = 0 to t_max."""
        t_start = time.perf_counter()

        v_alim = self._obtener_volumen_alimentado()
        m_alim = self._obtener_masa_solido_alimentado()

        stoich = compute_reaction_stoichiometry(self.tipo_reactor, v_alim, m_alim)
        n_lim = stoich["n_lim"]
        n_co2 = stoich["n_CO2"]
        nu = stoich["nu"]
        dH = stoich["dH_rxn"]

        eta_mt, ratio_sl, es_pastoso = compute_mass_transfer_factor(v_alim, m_alim)
        t_rxn_act = max(self.t_rxn * max(0.5, (n_co2 / max(stoich["n_CO2_ref"], 1e-6)) ** 0.35), 2.0) if n_co2 > 0 else max(self.t_rxn, 1.0)
        # Preserve exact calibrated t_rxn at nominal loading
        if abs(n_co2 - stoich["n_CO2_ref"]) < 1e-4:
            t_rxn_act = max(self.t_rxn, 0.1)

        k_eff = (1.0 / t_rxn_act) * eta_mt
        X_max_fisico = min(1.0, eta_mt)

        geom = TruncatedConeGeometry(self.tipo_reactor, self.V_vaso_total)
        self.geom = geom
        h_liq_cm = geom.height_from_volume_cm(v_alim)
        h_liq_m = h_liq_cm / 100.0
        A_mojada = geom.wetted_area_m2(v_alim)
        R_liq_m = geom.R_z_m(h_liq_m)

        mat_cfg = VESSEL_MATERIALS[self.material_nombre]
        rho_liq = 1005.0 if self.tipo_reactor == "reactor_a" else 1020.0
        m_liq = (rho_liq * (v_alim * 1e-6)) * 1000.0  # g
        # Bug fix: use actual dosed solid mass m_alim (never hardcoded self.m_bic_g)
        m_sol = max(0.0, m_liq + m_alim - (n_lim * nu * 44.01))
        Cp_sol = 4.05 if self.tipo_reactor == "reactor_a" else 3.98
        mCp_ef = max((m_sol * Cp_sol) + (self.m_vaso * mat_cfg["Cp_cup"]), 1.0)

        bath = self.lab_ops.get("thermal_bath", "air")
        if bath == "ice":
            Text_ini, U_ini = 0.0, mat_cfg["U_ice"]
        elif bath == "warm":
            Text_ini, U_ini = 38.0, mat_cfg["U_warm"]
        else:
            Text_ini, U_ini = 25.0, mat_cfg["U_air"]

        t_max = float(self.t_max_sim)
        n_steps = max(int(round(t_max * 1.0)) + 1, 61)
        t = np.linspace(0.0, t_max, n_steps)
        dt = t[1] - t[0]

        T_bulk = np.zeros(n_steps)
        Xc = np.zeros(n_steps)
        V_gas = np.zeros(n_steps)
        V_espuma = np.zeros(n_steps)
        V_aparente = np.zeros(n_steps)
        hist_Text = np.full(n_steps, Text_ini)

        T_bulk[0] = self.T0
        V_aparente[0] = v_alim

        T_curr = self.T0
        X_curr = 0.0
        lambda_vap = 2440.0
        m_evap_scaled = self.m_evap * (n_co2 / max(stoich["n_CO2_ref"], 1e-6)) if n_co2 > 0 else 0.0
        v_esp_max = self._compute_peak_foam_mL(n_co2, stoich["n_CO2_ref"])

        auto_eth_triggered_at = None

        for i in range(1, n_steps):
            t_curr = t[i]
            reac_activa = (t_curr <= t_rxn_act and n_lim > 1e-9 and X_curr < X_max_fisico)
            if reac_activa:
                dX = k_eff * dt
                X_curr = min(X_curr + dX, X_max_fisico)
                q_rxn_dot = (n_lim * dH) / t_rxn_act
                q_evap_dot = (m_evap_scaled * lambda_vap) / t_rxn_act
            else:
                q_rxn_dot = 0.0
                q_evap_dot = 0.0

            q_transf = U_ini * A_mojada * (Text_ini - T_curr) if v_alim > 0.1 else U_ini * (geom.wetted_area_m2(50.0)) * (Text_ini - T_curr) * 0.25
            dT = ((q_transf - q_rxn_dot - q_evap_dot) / mCp_ef) * dt
            T_curr += float(np.clip(dT, -5.0, 5.0))

            T_bulk[i] = T_curr
            Xc[i] = X_curr
            V_gas[i] = X_curr * (n_lim * 24465.0) * nu

            if v_esp_max > 0.0:
                if t_curr <= t_rxn_act:
                    v_esp = v_esp_max * math.sin(0.5 * math.pi * min(t_curr / t_rxn_act, 1.0)) * eta_mt
                else:
                    v_esp = v_esp_max * math.exp(-(t_curr - t_rxn_act) / 180.0) * eta_mt
            else:
                v_esp = 0.0

            if self.t_etanol_inyectado is not None and t_curr >= self.t_etanol_inyectado:
                v_esp *= math.exp(-(t_curr - self.t_etanol_inyectado) / 0.5)

            if self.lab_ops.get("ethanol_auto", False) and (v_alim + v_esp) >= 0.95 * self.V_vaso_total:
                if auto_eth_triggered_at is None:
                    auto_eth_triggered_at = t_curr
                v_esp *= math.exp(-(t_curr - auto_eth_triggered_at) / 0.5)

            v_esp = 0.0 if v_esp < 1e-4 else max(0.0, v_esp)
            V_espuma[i] = v_esp
            V_aparente[i] = v_alim + v_esp

        T_pared = (U_ini * Text_ini + 50.0 * T_bulk) / (U_ini + 50.0)
        T_min = np.minimum(T_bulk, T_pared)
        T_max = np.maximum(T_bulk, T_pared)

        hist_h_ap = np.zeros(n_steps)
        hist_h_esp = np.zeros(n_steps)
        hist_v_derrame = np.zeros(n_steps)
        area_sup_cm2 = np.pi * (geom.R_sup_cm ** 2)

        for i in range(n_steps):
            v_ap_i = V_aparente[i]
            if v_ap_i <= self.V_vaso_total:
                h_ap_i, v_der_i = geom.height_from_volume_cm(v_ap_i), 0.0
            else:
                v_der_i = v_ap_i - self.V_vaso_total
                h_ap_i = geom.H_vaso_cm + (v_der_i / max(area_sup_cm2, 1e-4))
            hist_h_ap[i] = h_ap_i
            hist_h_esp[i] = max(0.0, h_ap_i - h_liq_cm)
            hist_v_derrame[i] = v_der_i

        # 260 Lagrangian 3D tracer particles inside the truncated cone
        n_part = 260
        rng = np.random.default_rng(42)
        eta_part = np.sqrt(rng.uniform(0.05**2, 0.93**2, n_part))
        theta_part = rng.uniform(0, 2 * np.pi, n_part)
        xi_z = rng.uniform(0.06, 0.94, n_part)
        z_part_m = xi_z * max(h_liq_m, 0.012)
        r_part_m = eta_part * geom.R_z_m(z_part_m)

        # Experimental calibration overlay (shown when near calibrated baseline)
        is_nominal_overlay = (
            abs(v_alim - self.v_liq_ref) < 2.0
            and abs(m_alim - self.m_bic_ref) < 0.5
            and bath == "air"
        )
        if self.tipo_reactor == "reactor_a":
            ref_sheet = self.datos["SysA_Exp3_Calorimetry_PP"]
            pts_exp = ref_sheet.get("serie_tiempo", [])
            t_min_ref = ref_sheet.get("T_min", 19.55)
            etiq_exp = f"Lab Calibration PP (T_min = {t_min_ref:.2f} °C)"
            nom_reactor = "System A: Thin-Wall PP Cup (1:1 Acetic Acid)"
        else:
            ref_sheet = self.datos["SysB_Exp3_Calorimetry_EPS"]
            pts_exp = ref_sheet.get("serie_tiempo", [])
            t_min_ref = ref_sheet.get("T_min", 20.70)
            etiq_exp = f"Lab Calibration EPS (T_min = {t_min_ref:.2f} °C)"
            nom_reactor = "System B: Quasi-Adiabatic EPS Cup (1:3 Citric Acid)"

        eventos = []
        if self.t_etanol_inyectado is not None:
            idx_e = max(0, min(int(np.searchsorted(t, self.t_etanol_inyectado, side="right") - 1), n_steps - 1))
            eventos.append({"idx": idx_e, "t": self.t_etanol_inyectado, "nombre": "Ethanol Drop"})
        elif auto_eth_triggered_at is not None:
            idx_e = max(0, min(int(np.searchsorted(t, auto_eth_triggered_at, side="right") - 1), n_steps - 1))
            eventos.append({"idx": idx_e, "t": auto_eth_triggered_at, "nombre": "Auto Ethanol"})

        self._historial = dict(
            sistema="1 L Bench-Scale Acid-Base Calorimetry",
            tipo_reactor=self.tipo_reactor,
            nombre_reactor=nom_reactor,
            t=t, dt=dt, n_steps=n_steps,
            T_prom=T_bulk, T_min=T_min, T_max=T_max,
            Xc_prom=Xc, hist_V_gas=V_gas, hist_V_aparente=V_aparente,
            hist_V_espuma=V_espuma, hist_Text_dinamica=hist_Text,
            hist_h_aparente=hist_h_ap, hist_h_espuma=hist_h_esp,
            hist_v_derrame=hist_v_derrame,
            r_part=r_part_m, theta_part=theta_part, z_part=z_part_m,
            eta_part=eta_part, xi_z=xi_z,
            geom=geom,
            v_alim=v_alim, m_alim=m_alim,
            v_esp_max=v_esp_max, m_evap_scaled=m_evap_scaled,
            h_liq=h_liq_m, h_liq_cm=h_liq_cm,
            R=R_liq_m, R_inf_cm=geom.R_inf_cm, R_sup_cm=geom.R_sup_cm,
            H_vaso_cm=geom.H_vaso_cm, alpha=geom.alpha,
            RPM=float(self.var_rpm.get()),
            U=U_ini, Text=Text_ini, Text_ini=Text_ini,
            m_sol=m_sol, mCp_ef=mCp_ef, A_mojada=A_mojada,
            n_lim=n_lim, n_co2=n_co2, nu=nu,
            reactivo_limitante=stoich["limiting_reagent"],
            reactivo_exceso=stoich["excess_reagent"],
            pct_exceso=stoich["pct_excess"],
            dH=dH, t_rxn=t_rxn_act, eta_mt=eta_mt,
            ratio_sl=ratio_sl, es_pastoso=es_pastoso,
            material_vaso=self.material_nombre,
            V_vaso_total=self.V_vaso_total,
            puntos_experimentales=pts_exp,
            T_min_referencia=t_min_ref,
            etiqueta_exp=etiq_exp,
            show_exp_overlay=is_nominal_overlay,
            tiempo_computo=time.perf_counter() - t_start,
            eventos=eventos,
        )

        self._actualizar_resumen_panel_lateral()
        self._ensure_view_layout()
        self._configurar_frames(n_steps, tiempos=t, preserve_time=preserve_time)
        self._refresh_1d_views(self._anim_current_idx)
        self._mostrar_frame(self._anim_current_idx)

    def _recalcular_on_the_fly(self, nuevo_Text=None, nuevo_U=None, nombre_evento="Thermal Step"):
        """Consistent forward-in-time recalculation using actual dosed v_alim and m_alim."""
        if self._historial is None:
            return
        h = self._historial
        t = h["t"]
        n_steps = len(t)
        t_val = float(self.var_t_scrubber.get())
        idx = max(0, min(int(np.searchsorted(t, t_val, side="right") - 1), n_steps - 1))
        if idx >= n_steps - 1:
            return

        if nuevo_Text is not None:
            h["Text"] = float(nuevo_Text)
        if nuevo_U is not None:
            h["U"] = float(nuevo_U)

        Text_act = h["Text"]
        U_act = h["U"]
        h["eventos"].append({"idx": idx, "t": t[idx], "nombre": nombre_evento, "Text": Text_act, "U": U_act})

        v_alim = self._obtener_volumen_alimentado()
        geom = h["geom"]
        A_mojada = geom.wetted_area_m2(v_alim)
        h["A_mojada"] = A_mojada

        T_curr = h["T_prom"][idx]
        X_curr = h["Xc_prom"][idx]
        dt = h["dt"]
        mCp_ef = h["mCp_ef"]
        dH = h["dH"]
        n_lim = h["n_lim"]
        nu = h["nu"]
        t_rxn = max(h["t_rxn"], 0.1)
        eta_mt = h["eta_mt"]
        k_eff = (1.0 / t_rxn) * eta_mt
        X_max_fisico = min(1.0, eta_mt)
        h_liq_cm = h["h_liq_cm"]
        v_esp_max = h["v_esp_max"]
        m_evap_scaled = h["m_evap_scaled"]
        area_sup_cm2 = np.pi * (geom.R_sup_cm ** 2)

        for i in range(idx + 1, n_steps):
            t_curr = t[i]
            reac_activa = (t_curr <= t_rxn and n_lim > 1e-9 and X_curr < X_max_fisico)
            if reac_activa:
                X_curr = min(X_curr + k_eff * dt, X_max_fisico)
                q_rxn_dot = (n_lim * dH) / t_rxn
                q_evap_dot = (m_evap_scaled * 2440.0) / t_rxn
            else:
                q_rxn_dot = 0.0
                q_evap_dot = 0.0

            q_transf = U_act * A_mojada * (Text_act - T_curr) if v_alim > 0.1 else U_act * geom.wetted_area_m2(50.0) * (Text_act - T_curr) * 0.25
            dT = ((q_transf - q_rxn_dot - q_evap_dot) / mCp_ef) * dt
            T_curr += float(np.clip(dT, -5.0, 5.0))

            h["T_prom"][i] = T_curr
            h["Xc_prom"][i] = X_curr
            h["hist_Text_dinamica"][i] = Text_act
            h["hist_V_gas"][i] = X_curr * (n_lim * 24465.0) * nu

            if v_esp_max > 0.0:
                if t_curr <= t_rxn:
                    v_esp = v_esp_max * math.sin(0.5 * math.pi * min(t_curr / t_rxn, 1.0)) * eta_mt
                else:
                    v_esp = v_esp_max * math.exp(-(t_curr - t_rxn) / 180.0) * eta_mt
            else:
                v_esp = 0.0

            if self.t_etanol_inyectado is not None and t_curr >= self.t_etanol_inyectado:
                v_esp *= math.exp(-(t_curr - self.t_etanol_inyectado) / 0.5)

            v_esp = 0.0 if v_esp < 1e-4 else max(0.0, v_esp)
            v_ap_i = v_alim + v_esp
            h["hist_V_espuma"][i] = v_esp
            h["hist_V_aparente"][i] = v_ap_i

            if v_ap_i <= self.V_vaso_total:
                h_ap_i, v_der_i = geom.height_from_volume_cm(v_ap_i), 0.0
            else:
                v_der_i = v_ap_i - self.V_vaso_total
                h_ap_i = geom.H_vaso_cm + (v_der_i / max(area_sup_cm2, 1e-4))
            h["hist_h_aparente"][i] = h_ap_i
            h["hist_h_espuma"][i] = max(0.0, h_ap_i - h_liq_cm)
            h["hist_v_derrame"][i] = v_der_i

        T_pared = (U_act * Text_act + 50.0 * h["T_prom"]) / (U_act + 50.0)
        h["T_min"][idx:] = np.minimum(h["T_prom"][idx:], T_pared[idx:])
        h["T_max"][idx:] = np.maximum(h["T_prom"][idx:], T_pared[idx:])

        self._refresh_1d_views(idx)
        self._mostrar_frame(idx)

    # -----------------------------------------------------------------
    # SIDEBAR SUMMARY & LIVE 4-CARD KPI STRIP TELEMETRY
    # -----------------------------------------------------------------
    def _actualizar_resumen_panel_lateral(self):
        h = self._historial
        if h is None:
            return
        geom = h["geom"]
        v_alim = h["v_alim"]
        m_alim = h["m_alim"]

        if self.tipo_reactor == "reactor_a":
            rxn_eq = "CH3COOH (aq, 5.0%) + NaHCO3 (s) → CH3COONa + H2O + CO2↑  [1:1]"
            wall_txt = "Thin-Wall PP (e = 0.35 mm, k = 0.22 W/m·K)"
        else:
            rxn_eq = "C6H8O7 (aq, 5.5%) + 3 NaHCO3 (s) → Na3C6H5O7 + 3 H2O + 3 CO2↑  [1:3]"
            wall_txt = "Quasi-Adiabatic EPS + Lid (e = 3.0 mm, k = 0.033 W/m·K)"

        self.lbl_vessel_spec.config(
            text=(
                f"{rxn_eq}\n"
                f"Wall: {wall_txt}\n"
                f"Cone: H = {geom.H_vaso_cm:.1f} cm, R_bot = {geom.R_inf_cm:.2f} cm, "
                f"R_top = {geom.R_sup_cm:.2f} cm (α = {geom.alpha:.4f})"
            )
        )

        v_ap_peak = float(np.max(h["hist_V_aparente"]))
        v_gas_tot = float(h["hist_V_gas"][-1])
        self.lbl_stoich_box.config(
            text=(
                f"• Limiting : {h['reactivo_limitante']}\n"
                f"• Excess   : {h['reactivo_exceso']} (+{h['pct_exceso']:.1f}%)\n"
                f"• CO2 Yield: {h['n_co2']:.4f} mol  ({v_gas_tot:.0f} mL STP)\n"
                f"• Peak Vol : {v_ap_peak:.1f} mL / {self.V_vaso_total:.0f} mL cup"
            )
        )

        if v_ap_peak <= self.V_vaso_total:
            self.lbl_containment_badge.config(
                text=f"✓ SAFE CONTAINMENT  (Min Headspace: {self.V_vaso_total - v_ap_peak:.0f} mL)",
                bg="#064e3b", fg="#6ee7b7",
            )
        else:
            self.lbl_containment_badge.config(
                text=f"⚠ FOAM OVERFLOW PREDICTED  (+{v_ap_peak - self.V_vaso_total:.0f} mL over rim)",
                bg="#7f1d1d", fg="#fecaca",
            )

        # Collapsible full calculation sheet (computed live for current v_alim & m_alim)
        T_min_sim = float(np.min(h["T_prom"]))
        dT_sim = self.T0 - T_min_sim
        q_theo = h["n_lim"] * h["dH"]
        q_obs = h["mCp_ef"] * dT_sim
        tau_curr = h["mCp_ef"] / max(h["U"] * max(h["A_mojada"], 1e-5), 1e-5)
        self.lbl_calc_sheet.config(
            text=(
                f"=== LIVE THERMODYNAMIC & HYDRODYNAMIC BALANCE ===\n"
                f"Dosed Acid   = {v_alim:6.1f} mL  | Dosed NaHCO3 = {m_alim:5.2f} g\n"
                f"Wetted Area  = {h['A_mojada']*1e4:6.2f} cm² | (mCp)_eff    = {h['mCp_ef']:6.2f} J/°C\n"
                f"ΔH°_rxn      = +{h['dH']/1000.0:5.1f} kJ/mol | Q_rxn,theo   = {q_theo:6.1f} J\n"
                f"T_min (sim)  = {T_min_sim:6.2f} °C  | Q_obs (mCpΔT)= {q_obs:6.1f} J\n"
                f"Peak Foam    = {float(np.max(h['hist_V_espuma'])):6.1f} mL  | τ_thermal    = {tau_curr:6.0f} s"
            )
        )

    def _actualizar_telemetria_laboratorio(self, idx):
        """Updates the 4-card live KPI strip above the canvas."""
        h = self._historial
        if h is None or not hasattr(self, "kpi_temp"):
            return

        t_act = h["t"][idx]
        T_act = h["T_prom"][idx]
        dT = T_act - self.T0
        Xc_act = h["Xc_prom"][idx]
        n_lim = h["n_lim"]
        nu = h["nu"]
        Text_act = h["hist_Text_dinamica"][idx]

        # 1. Immersed Thermometer Card
        self.kpi_temp["main"].config(text=f"{T_act:6.2f} °C")
        self.kpi_temp["sub"].config(text=f"ΔT = {dT:+.2f} °C  •  Boundary: {Text_act:.0f} °C")

        # 2. Digital Balance Card
        t_rxn_act = max(h["t_rxn"], 0.1)
        if 0.0 < t_act <= t_rxn_act and n_lim > 1e-9 and Xc_act < 1.0:
            q_co2 = h["hist_V_gas"][-1] / t_rxn_act
            mevap_act = h["m_evap_scaled"] * (t_act / t_rxn_act)
        elif t_act > t_rxn_act and n_lim > 1e-9:
            q_co2 = 0.0
            mevap_act = h["m_evap_scaled"]
        else:
            q_co2 = 0.0
            mevap_act = 0.0

        m_co2_loss = Xc_act * n_lim * nu * 44.01
        v_alim = h["v_alim"]
        m_alim = h["m_alim"]
        rho_liq = 1005.0 if self.tipo_reactor == "reactor_a" else 1020.0
        m_liq_g = (rho_liq * (v_alim * 1e-6)) * 1000.0
        m_balance = max(0.0, self.m_vaso + m_liq_g + m_alim - m_co2_loss - mevap_act)

        self.kpi_mass["main"].config(text=f"{m_balance:6.1f} g")
        self.kpi_mass["sub"].config(text=f"CO2 Loss: {m_co2_loss:.2f} g  ({q_co2:.1f} mL/s)")

        # 3. Foam & Freeboard Card (pulses red on active overflow!)
        v_esp = h["hist_V_espuma"][idx]
        h_ap = h["hist_h_aparente"][idx]
        v_spill = h["hist_v_derrame"][idx]
        geom = h["geom"]
        freeboard_mm = max(0.0, (geom.H_vaso_cm - h_ap) * 10.0)

        if v_spill > 0.05:
            self._pulse_phase = not self._pulse_phase
            bg_alert = "#7f1d1d" if self._pulse_phase else "#450a0a"
            self.kpi_foam["frame"].config(bg=bg_alert, highlightbackground=PALETTE["red"], highlightthickness=2)
            self.kpi_foam["hdr"].config(bg=bg_alert, fg="#fca5a5", text="⚠ FOAM OVERFLOW ACTIVE")
            self.kpi_foam["main"].config(bg=bg_alert, fg="#ffffff", text=f"+{v_spill:.0f} mL SPILL")
            self.kpi_foam["sub"].config(bg=bg_alert, fg="#fecaca", text=f"Foam: {v_esp:.0f} mL  •  Freeboard: 0.0 mm")
        else:
            bg_norm = PALETTE["bg_panel"]
            self.kpi_foam["frame"].config(bg=bg_norm, highlightbackground=PALETTE["violet"], highlightthickness=1)
            hdr_txt = "FOAM & FREEBOARD (MARANGONI)" if self.marangoni_activo else "FOAM & FREEBOARD"
            self.kpi_foam["hdr"].config(bg=bg_norm, fg=PALETTE["violet"], text=hdr_txt)
            self.kpi_foam["main"].config(bg=bg_norm, fg=PALETTE["text_hi"], text=f"{v_esp:5.1f} mL")
            self.kpi_foam["sub"].config(bg=bg_norm, fg=PALETTE["text_mid"], text=f"Freeboard: {freeboard_mm:.1f} mm  (Contained)")

        # 4. Reaction Progress Card
        if self.tipo_reactor == "reactor_a":
            m_salt = Xc_act * n_lim * 82.034
            salt_formula = "CH3COONa"
        else:
            m_salt = Xc_act * n_lim * 258.069
            salt_formula = "Na3C6H5O7"

        self.kpi_conv["main"].config(text=f"{Xc_act * 100.0:5.1f} %")
        self.kpi_conv["sub"].config(text=f"Salt Formed: {m_salt:.2f} g {salt_formula}")

    # -----------------------------------------------------------------
    # MULTI-VIEW LAYOUT & HIGH-IMPACT SCIENTIFIC RENDERING (SPLIT / 3D / 2D)
    # -----------------------------------------------------------------
    def _ensure_view_layout(self):
        modo = self.var_modo_vista.get()
        key = (modo, self.tipo_reactor)
        if self._layout_initialized_for == key:
            return

        self.fig.clf()
        self.fig.patch.set_facecolor(PALETTE["bg_main"])
        self.ax = None
        self._ax_2d = None
        self._cax_2d = None
        self._cax_2d_rect = None
        self._cbar_field_key = None
        self._ax_split_t = None
        self._ax_split_x = None
        self._ax_gas = None
        self._cbar = None
        self._scat_cuerpo = None
        self._scat_brillo = None
        self._linea_aspa_1 = None
        self._linea_aspa_2 = None
        self._hud_3d_text = None
        self._cilindro_espuma_3d = []

        if modo == "SPLIT":
            # Fixed figure-coordinate slots for 2D CFD & its colorbar so ax2.clear() never shrinks _cax_2d
            self._ax_2d = self.fig.add_axes([0.065, 0.10, 0.280, 0.82])
            self._cax_2d_rect = [0.356, 0.11, 0.0135, 0.77]
            gs = GridSpec(
                2, 1, figure=self.fig,
                left=0.482, right=0.935, top=0.92, bottom=0.10, hspace=0.33
            )
            self._ax_split_t = self.fig.add_subplot(gs[0, 0])
            self._ax_split_x = self.fig.add_subplot(gs[1, 0], sharex=self._ax_split_t)
            if self._historial is not None:
                render_1d_profiles_on_axes(
                    self, self._ax_split_t, self._ax_split_x, self._historial,
                    current_idx=getattr(self, "_anim_current_idx", 0), compact=True
                )
        elif modo == "2D":
            self._ax_2d = self.fig.add_axes([0.09, 0.11, 0.735, 0.81])
            self._cax_2d_rect = [0.842, 0.11, 0.018, 0.81]
        else:  # "3D"
            self.ax = self.fig.add_subplot(111, projection="3d")
            self.fig.subplots_adjust(left=0.02, right=0.90, top=0.93, bottom=0.04)
            self._inicializar_escena_3d()

        self._layout_initialized_for = key

    def _refresh_1d_views(self, current_idx=0):
        if self._historial is None:
            return
        if self.var_modo_vista.get() == "SPLIT" and self._ax_split_t is not None and self._ax_split_x is not None:
            render_1d_profiles_on_axes(
                self, self._ax_split_t, self._ax_split_x, self._historial,
                current_idx=current_idx, compact=True
            )
        if self._popout_1d is not None:
            self._popout_1d.load_history(self._historial, current_idx=current_idx)

    def _on_cambio_modo_vista(self):
        self._layout_initialized_for = None
        self._ensure_view_layout()
        self._mostrar_frame(getattr(self, "_anim_current_idx", 0))

    def _mostrar_frame(self, idx):
        if self._historial is None:
            return
        h = self._historial
        idx = max(0, min(int(idx), len(h["t"]) - 1))
        self._anim_current_idx = idx
        t_act = h["t"][idx]

        if hasattr(self, "lbl_tiempo_anim"):
            self.lbl_tiempo_anim.config(text=f"t = {t_act:5.1f} s / {h['t'][-1]:.0f} s")

        self._actualizar_telemetria_laboratorio(idx)

        modo = self.var_modo_vista.get()
        self._ensure_view_layout()

        if modo == "3D":
            self._dibujar_frame_3d(idx)
        elif modo == "2D":
            self._dibujar_frame_2d(idx, compact=False)
        else:  # SPLIT
            update_1d_cursors(self, idx)
            self._dibujar_frame_2d(idx, compact=True)

        if self._popout_1d is not None:
            self._popout_1d.update_cursor(idx)

    # -----------------------------------------------------------------
    # 3D PARTICLE TWIN (TRANSLUCENT/EPS CONICAL SHELL + VIVID TRACERS)
    # -----------------------------------------------------------------
    def _inicializar_escena_3d(self):
        if self.ax is None:
            self.ax = self.fig.add_subplot(111, projection="3d")
        self.ax.clear()
        self.ax.set_facecolor(PALETTE["bg_main"])

        # Dark scientific 3D panes
        for axis_obj in (self.ax.xaxis, self.ax.yaxis, self.ax.zaxis):
            try:
                axis_obj.set_pane_color((0.08, 0.12, 0.21, 0.95))
                axis_obj._axinfo["grid"]["color"] = (0.25, 0.33, 0.45, 0.45)
            except Exception:
                pass

        h = self._historial
        if h is None:
            return

        geom = h["geom"]
        R_inf = geom.R_inf_cm
        R_sup = geom.R_sup_cm
        H_vaso = geom.H_vaso_cm
        H_liq = h["h_liq_cm"]
        R_liq = geom.R_z_cm(H_liq)

        # Semi-transparent truncated-cone cup surface (plot_surface)
        u_th = np.linspace(0, 2 * np.pi, 48)
        v_z = np.linspace(0.0, H_vaso, 18)
        U_th, V_z = np.meshgrid(u_th, v_z)
        R_surf = geom.R_z_cm(V_z)
        X_surf = R_surf * np.cos(U_th)
        Y_surf = R_surf * np.sin(U_th)

        bath = self.lab_ops.get("thermal_bath", "air")

        if self.tipo_reactor == "reactor_a":
            # Sleek translucent polypropylene shell
            self.ax.plot_surface(
                X_surf, Y_surf, V_z, color="#38bdf8", alpha=0.10,
                linewidth=0, antialiased=True, shade=True
            )
            if bath in ("ice", "warm"):
                z_b = np.linspace(0.0, H_vaso * 0.60, 10)
                Ub, Zb = np.meshgrid(u_th, z_b)
                Rb = geom.R_z_cm(Zb) * 1.15
                b_col = "#38bdf8" if bath == "ice" else "#f59e0b"
                self.ax.plot_surface(
                    Rb * np.cos(Ub), Rb * np.sin(Ub), Zb,
                    color=b_col, alpha=0.14, linewidth=0, shade=False
                )
        else:
            # Matte opaque-looking insulated EPS double shell
            self.ax.plot_surface(
                X_surf * 1.14, Y_surf * 1.14, V_z, color="#cbd5e1", alpha=0.20,
                linewidth=0.2, edgecolor="#64748b", antialiased=True, shade=True
            )

        theta_ring = np.linspace(0, 2 * np.pi, 90)
        self.ax.plot(R_inf * np.cos(theta_ring), R_inf * np.sin(theta_ring), 0, color="#64748b", lw=1.6, ls="--")
        if h["v_alim"] > 0.1:
            self.ax.plot(R_liq * np.cos(theta_ring), R_liq * np.sin(theta_ring), H_liq, color="#38bdf8", lw=2.2)

        R_lip = 1.07 * R_sup
        self.ax.plot(R_sup * np.cos(theta_ring), R_sup * np.sin(theta_ring), H_vaso, color="#94a3b8", lw=2.0)
        self.ax.plot(R_lip * np.cos(theta_ring), R_lip * np.sin(theta_ring), H_vaso + 0.32, color="#e2e8f0", lw=2.2)

        # Immersed digital thermometer stem + red tip
        x_probe = 0.54 * R_sup
        z_tip = max(H_liq * 0.35, 1.0)
        self.ax.plot([x_probe, x_probe], [0, 0], [z_tip, H_vaso + 1.6], color="#cbd5e1", lw=2.6)
        self.ax.scatter([x_probe], [0], [z_tip], color="#ef4444", s=85, edgecolors="#fecaca", lw=1.2, depthshade=False)

        # Agitator shaft + blades
        self.ax.plot([0, 0], [0, 0], [0.4, H_vaso + 1.5], color="#94a3b8", lw=3.0)
        z_blade = max(H_liq * 0.35, 0.8)
        r_blade = 0.65 * geom.R_z_cm(z_blade)
        (self._linea_aspa_1,) = self.ax.plot([-r_blade, r_blade], [0, 0], [z_blade, z_blade], color="#f8fafc", lw=3.8)
        (self._linea_aspa_2,) = self.ax.plot([0, 0], [-r_blade, r_blade], [z_blade, z_blade], color="#38bdf8", lw=3.8)

        # Conical Lagrangian particles with dark edge accents so 25 °C never blends into background
        eta_part = h["eta_part"]
        pz = np.clip(h["z_part"] * 100.0, 0.05 * max(H_liq, 0.5), 0.95 * max(H_liq, 0.6))
        r_cone = eta_part * geom.R_z_cm(pz)
        px = r_cone * np.cos(h["theta_part"])
        py = r_cone * np.sin(h["theta_part"])

        campo = self.var_campo_3d.get()
        if campo == "Conversion":
            c_ini = np.full(len(px), h["Xc_prom"][0] * 100.0)
            cmap_act, vmin_act, vmax_act = "viridis", 0.0, 100.0
            lbl_cbar = "Conversion X [%]"
        else:
            c_ini = np.full(len(px), h["T_prom"][0])
            cmap_act, vmin_act, vmax_act = "turbo", 14.0, 38.0
            lbl_cbar = "Temperature [°C]"

        alpha_p = 0.90 if h["v_alim"] > 0.1 else 0.0
        self._scat_cuerpo = self.ax.scatter(
            px, py, pz, c=c_ini, cmap=cmap_act, s=145, alpha=alpha_p,
            vmin=vmin_act, vmax=vmax_act, edgecolors="#0b1120", linewidths=0.55, depthshade=False
        )
        self._scat_brillo = self.ax.scatter(
            px + 0.10, py + 0.10, pz + 0.10, color="white", s=16,
            alpha=0.65 if h["v_alim"] > 0.1 else 0.0, edgecolors="none", depthshade=False
        )

        if self._cbar is not None:
            try:
                self._cbar.remove()
            except Exception:
                pass
            self._cbar = None
        self._cbar = self.fig.colorbar(self._scat_cuerpo, ax=self.ax, shrink=0.64, pad=0.06)
        self._cbar.set_label(lbl_cbar, fontsize=9.5, fontweight="bold", color="#f8fafc")
        self._cbar.ax.yaxis.set_tick_params(color="#cbd5e1")
        plt.setp(plt.getp(self._cbar.ax.axes, "yticklabels"), color="#cbd5e1")

        # In-plot live digital thermometer callout HUD
        self._hud_3d_text = self.ax.text2D(
            0.03, 0.92, "", transform=self.ax.transAxes,
            fontsize=9.0, fontweight="bold", color="#f8fafc",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#1e293b", edgecolor="#38bdf8", lw=1.4, alpha=0.92)
        )

        self.ax.set_xlabel("X [cm]", fontsize=9, fontweight="bold", color="#cbd5e1")
        self.ax.set_ylabel("Y [cm]", fontsize=9, fontweight="bold", color="#cbd5e1")
        self.ax.set_zlabel("Z [cm]", fontsize=9, fontweight="bold", color="#cbd5e1")

    def _dibujar_frame_3d(self, idx):
        if self.ax is None or self._scat_cuerpo is None:
            self._inicializar_escena_3d()
        h = self._historial
        t_act = h["t"][idx]
        T_bulk = h["T_prom"][idx]
        dT = T_bulk - self.T0
        RPM_act = max(float(self.var_rpm.get()), 0.0)
        Text_act = h["hist_Text_dinamica"][idx]
        U_act = h["U"]
        geom = h["geom"]
        H_liq = h["h_liq_cm"]

        # Update rotating impeller blades
        ang_blade = 2.0 * np.pi * (RPM_act / 60.0) * float(t_act) if RPM_act > 0 else 0.0
        z_blade = max(H_liq * 0.35, 0.8)
        r_blade = 0.65 * geom.R_z_cm(z_blade)
        c1, s1 = math.cos(ang_blade), math.sin(ang_blade)
        c2, s2 = math.cos(ang_blade + 0.5 * math.pi), math.sin(ang_blade + 0.5 * math.pi)
        if self._linea_aspa_1 is not None:
            self._linea_aspa_1.set_data([-r_blade * c1, r_blade * c1], [-r_blade * s1, r_blade * s1])
            self._linea_aspa_1.set_3d_properties([z_blade, z_blade])
        if self._linea_aspa_2 is not None:
            self._linea_aspa_2.set_data([-r_blade * c2, r_blade * c2], [-r_blade * s2, r_blade * s2])
            self._linea_aspa_2.set_3d_properties([z_blade, z_blade])

        eta_mt = h["eta_mt"]
        swirl = min(1.0, eta_mt * 1.5)
        theta = h["theta_part"] + ang_blade * swirl * 0.25
        eta_part = h["eta_part"]

        if h["v_alim"] > 0.1:
            z_base_cm = h["z_part"] * 100.0
            z_cm = np.clip(z_base_cm + (RPM_act / 600.0) * 0.35 * np.sin(theta * 2.0 + t_act) * swirl, 0.05 * H_liq, 0.95 * H_liq)
            r_cm = eta_part * geom.R_z_cm(z_cm)
            px, py, pz = r_cm * np.cos(theta), r_cm * np.sin(theta), z_cm

            T_pared = (U_act * Text_act + 50.0 * T_bulk) / (U_act + 50.0)
            grad_factor = 1.0 / (1.0 + RPM_act / 100.0)
            T_part = T_bulk + (T_pared - T_bulk) * (eta_part ** 2) * grad_factor

            self._scat_cuerpo._offsets3d = (px, py, pz)
            self._scat_brillo._offsets3d = (px + 0.10, py + 0.10, pz + 0.10)

            if self.var_campo_3d.get() == "Conversion":
                Xc_bulk = float(h["Xc_prom"][idx]) * 100.0
                if Xc_bulk > 0.0:
                    X_part = np.clip(Xc_bulk + 0.04 * (100.0 - Xc_bulk) * (1.0 - eta_part**2) * grad_factor, 0.0, 100.0)
                else:
                    X_part = np.zeros_like(eta_part)
                self._scat_cuerpo.set_array(X_part)
                title_3d = f"3D Particle Twin  |  t = {t_act:.1f} s  |  Conversion X = {Xc_bulk:.1f}%  |  {RPM_act:.0f} RPM"
            else:
                self._scat_cuerpo.set_array(T_part)
                title_3d = f"3D Particle Twin  |  t = {t_act:.1f} s  |  T = {T_bulk:.2f} °C  |  {RPM_act:.0f} RPM"
        else:
            title_3d = f"3D Particle Twin (Empty Vessel)  |  t = {t_act:.1f} s"

        if self._hud_3d_text is not None:
            eth_tag = "  |  Marangoni Active" if self.marangoni_activo else ""
            self._hud_3d_text.set_text(f"Probe: {T_bulk:.2f} °C  (ΔT = {dT:+.2f} °C){eth_tag}")

        # 3D Foam & Overflow Cascade
        for item in self._cilindro_espuma_3d:
            try:
                item.remove()
            except Exception:
                pass
        self._cilindro_espuma_3d.clear()

        h_ap_act = h["hist_h_aparente"][idx]
        h_esp_act = h["hist_h_espuma"][idx]
        v_derrame_act = h["hist_v_derrame"][idx]
        H_vaso = geom.H_vaso_cm
        R_sup = geom.R_sup_cm

        H_esp_max_global = float(np.max(h["hist_h_aparente"]))
        self.ax.set_zlim(0, max(H_vaso * 1.25, H_esp_max_global * 1.15))
        self.ax.set_xlim(-R_sup * 1.45, R_sup * 1.45)
        self.ax.set_ylim(-R_sup * 1.45, R_sup * 1.45)

        if h_esp_act > 0.08 and h["v_alim"] > 0.1:
            theta_ring = np.linspace(0, 2 * np.pi, 60)
            rng_f = np.random.default_rng(101 + (idx % 17))
            z_top_in = min(h_ap_act, H_vaso)
            h_foam_in = max(0.0, z_top_in - H_liq)

            if h_foam_in > 0.05:
                n_burb = 115
                eta_b = np.sqrt(rng_f.uniform(0.06**2, 0.94**2, n_burb))
                theta_b = rng_f.uniform(0, 2 * np.pi, n_burb)
                zb = H_liq + rng_f.uniform(0.02, 0.98, n_burb) * h_foam_in
                rb = eta_b * geom.R_z_cm(zb)
                sc_burb = self.ax.scatter(
                    rb * np.cos(theta_b), rb * np.sin(theta_b), zb,
                    color="#e0f2fe", s=rng_f.uniform(35, 80, n_burb),
                    alpha=0.58, edgecolors="#38bdf8", lw=0.6, depthshade=False
                )
                self._cilindro_espuma_3d.append(sc_burb)

                R_top_in = geom.R_z_cm(z_top_in)
                (l_top,) = self.ax.plot(
                    R_top_in * np.cos(theta_ring), R_top_in * np.sin(theta_ring), z_top_in,
                    color="#38bdf8", lw=1.8, ls="--"
                )
                self._cilindro_espuma_3d.append(l_top)

            if v_derrame_act > 0.05:
                n_dome = 75
                zd = H_vaso + rng_f.uniform(0.0, 1.0, n_dome) * (h_ap_act - H_vaso)
                rd = rng_f.uniform(0.08, 1.08, n_dome) * R_sup
                th_d = rng_f.uniform(0, 2 * np.pi, n_dome)
                sc_dome = self.ax.scatter(
                    rd * np.cos(th_d), rd * np.sin(th_d), zd,
                    color="#fecaca", s=rng_f.uniform(55, 105, n_dome),
                    alpha=0.82, edgecolors="#ef4444", lw=0.8, depthshade=False
                )
                self._cilindro_espuma_3d.append(sc_dome)

                (l_crest,) = self.ax.plot(
                    (1.06 * R_sup) * np.cos(theta_ring), (1.06 * R_sup) * np.sin(theta_ring), h_ap_act,
                    color="#ef4444", lw=2.4
                )
                self._cilindro_espuma_3d.append(l_crest)

                n_spill = 65
                z_spill = rng_f.uniform(0.18 * H_vaso, H_vaso, n_spill)
                r_spill = geom.R_z_cm(z_spill) * rng_f.uniform(1.04, 1.18, n_spill)
                th_s = rng_f.uniform(0, 2 * np.pi, n_spill)
                sc_spill = self.ax.scatter(
                    r_spill * np.cos(th_s), r_spill * np.sin(th_s), z_spill,
                    color="#fca5a5", s=rng_f.uniform(40, 90, n_spill),
                    alpha=0.82, edgecolors="#dc2626", lw=0.8, depthshade=False
                )
                self._cilindro_espuma_3d.append(sc_spill)

                title_3d = f"⚠ FOAM OVERFLOW (+{v_derrame_act:.0f} mL)  |  t = {t_act:.1f} s  |  T = {T_bulk:.2f} °C"
                self.ax.set_title(title_3d, fontsize=10.5, fontweight="bold", color="#f87171")
                self.canvas.draw_idle()
                return

        self.ax.set_title(title_3d, fontsize=10.5, fontweight="bold", color="#f8fafc")
        self.canvas.draw_idle()

    # -----------------------------------------------------------------
    # 2D MERIDIONAL CFD (STANDALONE & SPLIT-VIEW LEFT PANEL)
    # -----------------------------------------------------------------
    def _sync_2d_colorbar(self, campo, cmap_act, vmin_act, vmax_act, lbl_cbar, compact):
        """Creates or updates the 2D colorbar in a locked figure-coordinate slot without per-frame shrinkage."""
        key = (self.var_modo_vista.get(), campo, compact)
        if self._cbar is not None and self._cax_2d is not None and self._cbar_field_key == key:
            return

        if self._cax_2d is not None:
            try:
                self._cax_2d.remove()
            except Exception:
                pass
            self._cax_2d = None
            self._cbar = None

        rect = self._cax_2d_rect or ([0.356, 0.11, 0.0135, 0.77] if compact else [0.842, 0.11, 0.018, 0.81])
        self._cax_2d = self.fig.add_axes(rect)
        levels = np.linspace(vmin_act, vmax_act, 26)
        cmap_obj = plt.get_cmap(cmap_act)
        norm = mcolors.BoundaryNorm(levels, cmap_obj.N, extend="both")
        sm = mcm.ScalarMappable(norm=norm, cmap=cmap_obj)
        self._cbar = self.fig.colorbar(sm, cax=self._cax_2d, extend="both")
        if not compact:
            self._cbar.set_label(lbl_cbar, fontsize=9.5, fontweight="bold", color="#f8fafc")
        else:
            self._cax_2d.set_title("°C" if campo != "Conversion" else "%", fontsize=8.0, fontweight="bold", color="#cbd5e1", pad=4)
        self._cbar.ax.yaxis.set_tick_params(color="#cbd5e1", labelsize=7.8)
        plt.setp(plt.getp(self._cbar.ax.axes, "yticklabels"), color="#cbd5e1")
        self._cbar_field_key = key

    def _dibujar_frame_2d(self, idx, compact=False):
        ax2 = self._ax_2d
        if ax2 is None:
            return
        ax2.clear()
        ax2.set_facecolor("#111827")

        h = self._historial
        t_act = h["t"][idx]
        T_bulk = h["T_prom"][idx]
        RPM_act = max(float(self.var_rpm.get()), 0.0)
        Text_act = h["hist_Text_dinamica"][idx]
        U_act = h["U"]

        geom = h["geom"]
        R_inf = geom.R_inf_cm
        R_sup = geom.R_sup_cm
        H_vaso = geom.H_vaso_cm
        H_liq = h["h_liq_cm"]
        R_liq = geom.R_z_cm(H_liq)

        campo = self.var_campo_3d.get()
        if campo == "Conversion":
            cmap_act, vmin_act, vmax_act = "viridis", 0.0, 100.0
            lbl_cbar = "Conversion X [%]"
            Xc_bulk = float(h["Xc_prom"][idx]) * 100.0
            title_2d = f"2D Meridional CFD  •  t={t_act:.1f}s  •  X={Xc_bulk:.1f}%"
        else:
            cmap_act, vmin_act, vmax_act = "turbo", 14.0, 38.0
            lbl_cbar = "Temperature [°C]"
            title_2d = f"2D Meridional CFD  •  t={t_act:.1f}s  •  T={T_bulk:.2f} °C"

        # 1. Curvilinear liquid-phase contour map inside truncated cone
        if h["v_alim"] > 0.1 and H_liq > 0.05:
            nr, nz = 56, 40
            s_arr = np.linspace(-1.0, 1.0, nr)
            z_arr = np.linspace(0.0, H_liq, nz)
            S_grid, Z_grid = np.meshgrid(s_arr, z_arr)
            R_grid = S_grid * geom.R_z_cm(Z_grid)
            r_norm = np.abs(S_grid)

            grad_factor = 1.0 / (1.0 + RPM_act / 100.0)
            z_norm = Z_grid / max(H_liq, 1e-4)
            dead_zone = (np.abs(z_norm - 0.35) ** 1.5) * grad_factor

            if campo == "Conversion":
                Xc_bulk = float(h["Xc_prom"][idx]) * 100.0
                field_2d = np.clip(Xc_bulk + (1.0 - r_norm**2) * grad_factor * 6.0 - dead_zone * 4.0, 0.0, 100.0)
            else:
                T_pared = (U_act * Text_act + 50.0 * T_bulk) / (U_act + 50.0)
                field_2d = T_bulk + (T_pared - T_bulk) * (r_norm ** 2) * grad_factor + (T_pared - T_bulk) * dead_zone * 0.3

            ax2.contourf(
                R_grid, Z_grid, field_2d,
                levels=np.linspace(vmin_act, vmax_act, 26),
                cmap=cmap_act, vmin=vmin_act, vmax=vmax_act, extend="both", zorder=3
            )
            ax2.contour(R_grid, Z_grid, field_2d, levels=7, colors="white", linewidths=0.35, alpha=0.28, zorder=4)

        self._sync_2d_colorbar(campo, cmap_act, vmin_act, vmax_act, lbl_cbar, compact)

        # 2. Dynamic CO2 Foam Column & Rim Overflow Cascade
        h_ap_act = h["hist_h_aparente"][idx]
        v_derrame_act = h["hist_v_derrame"][idx]
        h_esp_act = max(0.0, h_ap_act - H_liq)
        H_esp_max_global = float(np.max(h["hist_h_aparente"]))

        if h_esp_act > 0.05 and h["v_alim"] > 0.1:
            z_top_in = min(h_ap_act, H_vaso)
            R_top_in = geom.R_z_cm(z_top_in)
            foam_verts = [(-R_liq, H_liq), (R_liq, H_liq), (R_top_in, z_top_in), (-R_top_in, z_top_in)]
            ax2.add_patch(
                Polygon(
                    foam_verts, closed=True, facecolor="#bae6fd", edgecolor="#38bdf8",
                    lw=1.5, ls="--", alpha=0.32, zorder=5
                )
            )

            rng_2d = np.random.RandomState(42 + (idx % 19))
            n_bub = 34
            z_bub = rng_2d.uniform(H_liq, z_top_in, n_bub)
            r_max_z = np.array([geom.R_z_cm(zb) for zb in z_bub]) * 0.90
            r_bub = rng_2d.uniform(-1.0, 1.0, n_bub) * r_max_z
            ax2.scatter(
                r_bub, z_bub, s=rng_2d.uniform(16, 48, n_bub),
                color="#e0f2fe", alpha=0.72, edgecolors="#38bdf8", lw=0.7, zorder=6
            )

            if v_derrame_act <= 0.05 and (z_top_in - H_liq) > 1.1:
                ax2.text(
                    0, 0.5 * (H_liq + z_top_in), "CO2 FOAM LAYER",
                    ha="center", va="center", fontsize=7.6 if compact else 8.4,
                    fontweight="bold", color="#e0f2fe", zorder=7
                )

            if v_derrame_act > 0.05:
                r_dome = np.linspace(-R_sup * 1.08, R_sup * 1.08, 40)
                h_dome_peak = h_ap_act - H_vaso
                z_dome = H_vaso + h_dome_peak * np.sqrt(np.maximum(0.0, 1.0 - (r_dome / (R_sup * 1.08))**2))
                verts_dome = list(zip(r_dome, z_dome)) + [(R_sup * 1.08, H_vaso), (-R_sup * 1.08, H_vaso)]
                ax2.add_patch(
                    Polygon(verts_dome, closed=True, facecolor="#fca5a5", edgecolor="#ef4444", lw=2.0, alpha=0.55, zorder=7)
                )

                n_db = 20
                ax2.scatter(
                    rng_2d.uniform(-R_sup * 0.95, R_sup * 0.95, n_db),
                    rng_2d.uniform(H_vaso, h_ap_act, n_db),
                    s=rng_2d.uniform(20, 55, n_db), color="#fef2f2", alpha=0.85, edgecolors="#ef4444", lw=0.8, zorder=8
                )

                z_spill = np.linspace(H_vaso * 0.18, H_vaso, 24)
                r_w = np.array([geom.R_z_cm(zs) for zs in z_spill])
                ax2.plot(-r_w - 0.25, z_spill, color="#f87171", lw=2.8, alpha=0.88, zorder=7)
                ax2.plot(r_w + 0.25, z_spill, color="#f87171", lw=2.8, alpha=0.88, zorder=7)
                ax2.plot(-r_w - 0.48, z_spill * 0.90, color="#fecaca", lw=1.6, ls="--", alpha=0.75, zorder=7)
                ax2.plot(r_w + 0.48, z_spill * 0.90, color="#fecaca", lw=1.6, ls="--", alpha=0.75, zorder=7)

                y_alert = max(h_ap_act + 0.65, H_vaso + 0.95)
                ax2.text(
                    0, y_alert, f"⚠ FOAM OVERFLOW: +{v_derrame_act:.0f} mL",
                    ha="center", va="center", fontsize=8.0 if compact else 8.8, fontweight="bold",
                    color="#fecaca", bbox=dict(boxstyle="round,pad=0.3", facecolor="#7f1d1d", edgecolor="#ef4444", lw=1.5),
                    zorder=12
                )

        # 3. Truncated-Cone Walls, Rim, Lid & Thermal Boundary / EPS Double-Wall
        ax2.plot([-R_inf, R_inf], [0, 0], color="#e2e8f0", lw=2.3, zorder=6)
        ax2.plot([-R_inf, -R_sup], [0, H_vaso], color="#e2e8f0", lw=2.3, zorder=6)
        ax2.plot([R_inf, R_sup], [0, H_vaso], color="#e2e8f0", lw=2.3, zorder=6)
        if h["v_alim"] > 0.1:
            ax2.plot([-R_liq, R_liq], [H_liq, H_liq], color="#38bdf8", lw=1.7, ls="--", zorder=6)

        R_lip = 1.06 * R_sup
        ax2.plot([-R_lip, -R_sup], [H_vaso, H_vaso], color="#e2e8f0", lw=2.0, zorder=6)
        ax2.plot([R_sup, R_lip], [H_vaso, H_vaso], color="#e2e8f0", lw=2.0, zorder=6)
        ax2.plot([-R_lip, -R_lip], [H_vaso, H_vaso + 0.35], color="#e2e8f0", lw=1.8, zorder=6)
        ax2.plot([R_lip, R_lip], [H_vaso, H_vaso + 0.35], color="#e2e8f0", lw=1.8, zorder=6)
        r_orif = 0.90
        ax2.plot([-R_lip, -r_orif], [H_vaso + 0.35, H_vaso + 0.35], color="#94a3b8", lw=2.0, zorder=6)
        ax2.plot([r_orif, R_lip], [H_vaso + 0.35, H_vaso + 0.35], color="#94a3b8", lw=2.0, zorder=6)

        bath = self.lab_ops.get("thermal_bath", "air")
        if self.tipo_reactor == "reactor_a":
            # Graduated volumetric ticks along right PP wall
            for frac in [0.20, 0.40, 0.60, 0.80, 1.00]:
                vt = int(round(frac * self.V_vaso_total))
                zt = geom.height_from_volume_cm(vt)
                rt = geom.R_z_cm(zt)
                ax2.plot([rt - 0.32, rt], [zt, zt], color="#94a3b8", lw=1.3, zorder=6)
                ax2.text(rt + 0.16, zt, f"{vt}", fontsize=7.0, color="#94a3b8", va="center", zorder=6)

            if bath == "ice":
                z_b = H_vaso * 0.60
                r_b = geom.R_z_cm(z_b) * 1.20
                verts_b = [(-1.24 * R_inf, -0.3), (1.24 * R_inf, -0.3), (r_b, z_b), (-r_b, z_b)]
                ax2.add_patch(Polygon(verts_b, closed=True, facecolor="#0284c7", edgecolor="#38bdf8", lw=1.6, alpha=0.22, zorder=2))
                ax2.text(-r_b * 0.95, z_b * 0.48, "ICE-WATER BATH (0 °C)", rotation=90, ha="center", va="center", fontsize=7.2, fontweight="bold", color="#7dd3fc", zorder=7)
            elif bath == "warm":
                z_b = H_vaso * 0.60
                r_b = geom.R_z_cm(z_b) * 1.20
                verts_b = [(-1.24 * R_inf, -0.3), (1.24 * R_inf, -0.3), (r_b, z_b), (-r_b, z_b)]
                ax2.add_patch(Polygon(verts_b, closed=True, facecolor="#d97706", edgecolor="#f59e0b", lw=1.6, alpha=0.22, zorder=2))
                ax2.text(-r_b * 0.95, z_b * 0.48, "WARM WATER BATH (38 °C)", rotation=90, ha="center", va="center", fontsize=7.2, fontweight="bold", color="#fcd34d", zorder=7)
            else:
                ax2.text(-1.32 * R_inf, H_vaso * 0.42, "AMBIENT LAB AIR (25 °C)", rotation=90, ha="center", va="center", fontsize=7.2, fontweight="bold", color="#94a3b8", zorder=7)
        else:
            # Hatched EPS insulating double-wall & lid
            e_vis = 0.85
            v_left = [(-R_inf, 0), (-R_inf - e_vis, 0), (-R_sup - e_vis, H_vaso), (-R_sup, H_vaso)]
            v_right = [(R_inf, 0), (R_inf + e_vis, 0), (R_sup + e_vis, H_vaso), (R_sup, H_vaso)]
            ax2.add_patch(Polygon(v_left, closed=True, facecolor="#1e293b", edgecolor="#94a3b8", hatch="//", lw=1.4, zorder=6))
            ax2.add_patch(Polygon(v_right, closed=True, facecolor="#1e293b", edgecolor="#94a3b8", hatch="//", lw=1.4, zorder=6))
            v_lid = [(-R_sup - e_vis, H_vaso + 0.35), (R_sup + e_vis, H_vaso + 0.35), (R_sup + e_vis, H_vaso + 0.80), (-R_sup - e_vis, H_vaso + 0.80)]
            ax2.add_patch(Polygon(v_lid, closed=True, facecolor="#1e293b", edgecolor="#cbd5e1", hatch="//", lw=1.4, zorder=6))
            ax2.text(0, H_vaso + 1.12, "EPS INSULATION + LID (k = 0.033 W/m·K)", ha="center", va="center", fontsize=7.4 if compact else 8.0, fontweight="bold", color="#fcd34d", zorder=7)

        # 4. Immersed Digital Thermometer & Impeller
        x_probe = 0.52 * R_sup
        z_tip = max(H_liq * 0.35, 1.0)
        ax2.plot([x_probe, x_probe], [z_tip, H_vaso + 1.35], color="#cbd5e1", lw=2.3, zorder=8)
        ax2.scatter([x_probe], [z_tip], color="#ef4444", s=55, zorder=9, edgecolors="white", lw=0.8)
        ax2.text(
            x_probe * 0.92, H_vaso * 0.82 if H_liq < H_vaso * 0.55 else z_tip + 1.2,
            f"T = {T_bulk:.2f} °C",
            fontsize=7.6 if compact else 8.4, fontweight="bold", color="#f8fafc",
            ha="center",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#0f172a", edgecolor="#fb7185", lw=1.2, alpha=0.90),
            zorder=10,
        )

        ax2.plot([0, 0], [0.4, H_vaso + 1.2], color="#94a3b8", lw=2.6, zorder=7)
        z_blade = max(H_liq * 0.35, 0.8)
        ang_proj = abs(math.cos(2.0 * math.pi * (RPM_act / 60.0) * float(t_act))) if RPM_act > 0 else 1.0
        r_blade = 0.65 * geom.R_z_cm(z_blade) * (0.35 + 0.65 * ang_proj)
        ax2.add_patch(Rectangle((-r_blade, z_blade - 0.18), 2 * r_blade, 0.36, facecolor="#38bdf8", edgecolor="#f8fafc", lw=1.0, zorder=8))

        # Status badge inside top-left of 2D frame
        if self.marangoni_activo:
            ax2.text(-R_sup * 0.95, H_vaso * 0.92, "Ethanol Drop (Marangoni)", fontsize=7.3, fontweight="bold", color="white", bbox=dict(boxstyle="round,pad=0.22", facecolor="#7c3aed", edgecolor="none", alpha=0.92), zorder=11)
        elif h_esp_act > 0.15 and v_derrame_act <= 0.05:
            ax2.text(-R_sup * 0.95, H_vaso * 0.92, "CO2 Effervescence", fontsize=7.3, fontweight="bold", color="#0f172a", bbox=dict(boxstyle="round,pad=0.22", facecolor="#f59e0b", edgecolor="none", alpha=0.92), zorder=11)

        ylim_max = max(H_vaso * 1.24, H_esp_max_global * 1.15)
        ax2.set_xlim(-R_sup * 1.45, R_sup * 1.45)
        ax2.set_ylim(-H_vaso * 0.05, ylim_max)
        ax2.set_xlabel("Radius r [cm]", fontsize=8.8 if compact else 9.8, fontweight="bold", color="#f8fafc")
        ax2.set_ylabel("Axial Height z [cm]", fontsize=8.8 if compact else 9.8, fontweight="bold", color="#f8fafc")
        ax2.set_title(
            title_2d, fontsize=9.3 if compact else 10.4, fontweight="bold",
            color="#f87171" if v_derrame_act > 0.05 else "#f8fafc", pad=6
        )

        self.canvas.draw_idle()


# =====================================================================
# ROOT APPLICATION WINDOW & UNIFIED DARK TTK THEME CONFIGURATION
# =====================================================================
def configure_dark_ttk_styles(root):
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except Exception:
        pass

    style.configure(".", background=PALETTE["bg_panel"], foreground=PALETTE["text_hi"], font=("Segoe UI", 9))
    style.configure("TFrame", background=PALETTE["bg_panel"])
    style.configure("TLabel", background=PALETTE["bg_panel"], foreground=PALETTE["text_hi"])
    style.configure(
        "Dark.TCheckbutton",
        background=PALETTE["bg_panel"],
        foreground=PALETTE["text_hi"],
        indicatorbackground=PALETTE["bg_deep"],
        indicatorforeground=PALETTE["cyan"],
        focuscolor=PALETTE["bg_panel"],
        font=("Segoe UI", 8, "bold"),
    )
    style.map(
        "Dark.TCheckbutton",
        background=[("active", PALETTE["bg_panel"])],
        foreground=[("active", PALETTE["cyan"])],
        indicatorbackground=[("selected", PALETTE["cyan"]), ("!selected", PALETTE["bg_deep"])],
    )
    style.configure(
        "Dark.TEntry",
        fieldbackground=PALETTE["bg_deep"],
        foreground=PALETTE["text_hi"],
        insertcolor="white",
        bordercolor=PALETTE["border"],
        padding=3,
    )
    style.configure(
        "Dark.Horizontal.TScale",
        background=PALETTE["bg_panel"],
        troughcolor=PALETTE["bg_deep"],
        bordercolor=PALETTE["bg_elev"],
        lightcolor=PALETTE["cyan"],
        darkcolor=PALETTE["cyan_btn"],
        sliderlength=16,
        sliderthickness=11,
    )
    style.configure(
        "Dark.Vertical.TScrollbar",
        background=PALETTE["bg_elev"],
        troughcolor=PALETTE["bg_deep"],
        bordercolor=PALETTE["bg_deep"],
        arrowcolor=PALETTE["text_mid"],
    )
    style.configure("Dark.TNotebook", background=PALETTE["bg_main"], borderwidth=0)
    style.configure(
        "Dark.TNotebook.Tab",
        background=PALETTE["bg_panel"],
        foreground=PALETTE["text_mid"],
        padding=(12, 6),
        font=("Segoe UI", 9, "bold"),
    )
    style.map(
        "Dark.TNotebook.Tab",
        background=[("selected", PALETTE["cyan_btn"])],
        foreground=[("selected", "white")],
    )


class LabCalorimetryApp(tk.Tk):
    """Root application launching directly into the interactive workbench."""

    def __init__(self):
        super().__init__()
        self.title(
            "1 L Calorimetric Reactor Digital Twin — Bench-Scale Acid-Base Neutralization | Author: Dr. Abissaid Martínez Séptimo"
        )
        self.configure(bg=PALETTE["bg_deep"])
        self.geometry("1360x740")
        self.minsize(1080, 650)
        try:
            self.state("zoomed")
        except Exception:
            pass

        configure_dark_ttk_styles(self)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self.workbench = CalorimetryDigitalTwinWorkbench(self, initial_system="reactor_a")
        self.workbench.pack(fill=tk.BOTH, expand=True)

    def _on_close(self):
        if hasattr(self, "workbench") and self.workbench is not None:
            self.workbench._pausar_animacion()
            if getattr(self.workbench, "_toast_after_id", None) is not None:
                try:
                    self.workbench.after_cancel(self.workbench._toast_after_id)
                except Exception:
                    pass
                self.workbench._toast_after_id = None
        try:
            plt.close("all")
        except Exception:
            pass
        try:
            self.quit()
            self.destroy()
        except Exception:
            pass


# =====================================================================
# AUTOMATED SELF-TEST SUITE (--test)
# =====================================================================
def run_automated_self_test():
    """Verifies initialization, view/field/system switching, physics, playback, and Marangoni collapse."""
    print("[TEST] Initializing LabCalorimetryApp...")
    app = LabCalorimetryApp()
    app.update_idletasks()
    wb = app.workbench

    # 1. Verify default launch state (Split View, System A, nominal 100 mL / 10 g / 1000 mL)
    assert wb.var_modo_vista.get() == "SPLIT", "Default view should be SPLIT"
    assert wb.tipo_reactor == "reactor_a", "Default system should be reactor_a"
    assert abs(wb._historial["T_prom"][0] - 25.0) < 1e-3
    t_min_a = float(np.min(wb._historial["T_prom"]))
    assert 18.8 <= t_min_a <= 20.3, f"Unexpected System A T_min: {t_min_a}"
    wb.canvas.draw()
    print(f"[PASS] Launch & System A baseline calorimetry (T_min = {t_min_a:.2f} °C)")

    # 2. Switch all 3 view modes & toggle color field (Temperature <-> Conversion)
    for mode in ("3D", "2D", "SPLIT"):
        wb.set_view_mode(mode)
        wb.canvas.draw()
        wb.set_color_field("Conversion")
        wb.canvas.draw()
        wb.set_color_field("Temperature")
        wb.canvas.draw()
    print("[PASS] All 3 view modes (SPLIT, 3D, 2D) and Color Field toggles (Temperature <-> Conversion) succeeded")

    # 3. Switch to System B (EPS, 1:3 Citric Acid) and verify physics + active reagent checkboxes
    wb.switch_system("reactor_b")
    wb.canvas.draw()
    t_min_b = float(np.min(wb._historial["T_prom"]))
    assert 20.0 <= t_min_b <= 21.5, f"Unexpected System B T_min: {t_min_b}"
    assert len(wb.reagent_chk_box.winfo_children()) == 3, "System B should show 3 active reagent checkboxes"
    wb.switch_system("reactor_a")
    wb.canvas.draw()
    assert len(wb.reagent_chk_box.winfo_children()) == 2, "System A should show 2 active reagent checkboxes"
    print(f"[PASS] System switching & dynamic active-only sidebar controls (System B T_min = {t_min_b:.2f} °C)")

    # 4. Verify zero-bicarbonate mass balance & zero-foam fix
    wb.var_chk_bic.set(False)
    wb._on_reagent_toggle()
    assert float(np.max(wb._historial["hist_V_espuma"])) == 0.0, "Foam must be 0 mL when NaHCO3 is unchecked"
    wb.var_chk_bic.set(True)
    wb._on_reagent_toggle()
    print("[PASS] Mass-balance & zero-reagent foam check passed")

    # 5. Play/Pause stepping, speed control & locked colorbar geometry invariance
    wb.set_view_mode("SPLIT")
    wb.canvas.draw()
    cbar_bounds_init = tuple(round(v, 8) for v in wb._cax_2d.get_position().bounds)
    cbar_ticks_init = [t.get_text() for t in wb._cax_2d.get_yticklabels()]
    for spd in (1.0, 2.0, 5.0, 10.0):
        wb._cambiar_velocidad(spd)
        wb._reproducir_animacion()
        assert wb._anim_playing is True
        wb.step_playback_by(3.0)
        wb._tick_animacion()
        wb.canvas.draw()
        assert tuple(round(v, 8) for v in wb._cax_2d.get_position().bounds) == cbar_bounds_init, "Colorbar shrunk during playback!"
        assert [t.get_text() for t in wb._cax_2d.get_yticklabels()] == cbar_ticks_init, "Colorbar ticks drifted!"
    assert wb.var_t_scrubber.get() > 12.0
    wb._pausar_animacion()
    assert wb._anim_playing is False
    print("[PASS] Play/Pause engine, speeds (1x-10x), and locked colorbar bounds invariance passed")

    # 6. Trigger Overflow Demo & Live Ethanol Marangoni Collapse
    wb.trigger_overflow_demo()
    wb.canvas.draw()
    idx_ov = wb._anim_current_idx
    spill_before = float(wb._historial["hist_v_derrame"][idx_ov])
    assert spill_before > 50.0, f"Expected active overflow in 350 mL demo, got {spill_before}"
    wb._accion_inyectar_etanol()
    wb.step_playback_by(3.0)
    wb.canvas.draw()
    idx_after = wb._anim_current_idx
    foam_after = float(wb._historial["hist_V_espuma"][idx_after])
    assert foam_after < 5.0, f"Expected Marangoni foam collapse < 5 mL, got {foam_after}"
    print(f"[PASS] Overflow Demo (+{spill_before:.0f} mL spill) & live Marangoni collapse ({foam_after:.2f} mL) passed")

    # 7. Thermal bath switching on-the-fly (0 °C Ice Bath & 38 °C Warm Bath)
    wb.reset_nominal_preset()
    wb.step_playback_by(20.0)
    T_at_20 = float(wb._historial["T_prom"][wb._anim_current_idx])
    wb._aplicar_entorno_termico("warm")
    T_end_warm = float(wb._historial["T_prom"][-1])
    wb._aplicar_entorno_termico("ice")
    T_end_ice = float(wb._historial["T_prom"][-1])
    assert T_end_warm > T_at_20 and T_end_ice < T_at_20, "Thermal baths must heat/cool physically"
    print(f"[PASS] Thermal bath switching passed (T_20s={T_at_20:.2f}°C -> Warm={T_end_warm:.2f}°C / Ice={T_end_ice:.2f}°C)")

    # 8. Pop-out 1D window & Lab Data Editor instantiation
    wb._open_popout_1d()
    app.update_idletasks()
    assert wb._popout_1d is not None
    wb._popout_1d._on_close()
    modal = LabDataEditorModal(wb, wb.datos, wb._on_custom_data_applied, grab=False)
    app.update_idletasks()
    modal._apply_and_close()
    app.update_idletasks()
    print("[PASS] Pop-Out 1D Plots window and Lab Data Editor modal verified")

    app._on_close()
    print("ALL AUTOMATED DIGITAL TWIN TESTS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    if "--test" in sys.argv:
        run_automated_self_test()
    else:
        app = LabCalorimetryApp()
        app.mainloop()
