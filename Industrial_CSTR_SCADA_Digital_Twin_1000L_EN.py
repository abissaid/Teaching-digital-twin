# -*- coding: utf-8 -*-
"""
===============================================================================
INDUSTRIAL CONTINUOUS CSTR DIGITAL TWIN & PREDICTIVE SCADA WORKBENCH (1,000 L)
STANDARDS: ANSI/ISA-5.1-2009 / ISO 10628-2 / ISA-101 / ASME BPV Sec. VIII Div. 1
AUTHOR: Dr. Abissaid Martínez Séptimo
===============================================================================
ENGINEERING OVERVIEW:
1. Fixed 1,000 L (1.0 m³) Industrial ASME CSTR Vessels (R-101A & R-101B):
   - Geometry: D_T = 0.89 m (89 cm), H_T = 1.60 m (160 cm, H/D = 1.8), A_cs = 0.622 m².
   - Nominal steady-state liquid hold-up: 600 L (60% fill = 96.5 cm liquid level).
   - Safety headspace freeboard for CO2 foam containment: 63.5 cm (400 L up to 160 cm).
2. Full Tag Synchronization with Industrial P&ID (PID_AcidBase_Neutralization_1000L_EN.html):
   - Parallel Reaction Trains: Jacketed CSTR R-101A (Acetic Acid + NaHCO3) and
     Adiabatic EPS-Insulated CSTR R-101B (Citric Acid [1:3] + NaHCO3).
   - Feed & Pretreatment: TK-101/P-101, TK-102/P-102/F-101/HV-102, S-101/SC-101/RV-101A-B,
     Antifoam Skid TK-103 / Diaphragm Metering Pump P-104 / PCV-101 / FCV-101A-B.
   - Overhead Gas & ISA-5.1 Loops: FI-103, V-101, LIC-101, TIC-101, LIC-102, TI-102.
   - Downstream Recovery & Pinch Integration: Automated Block Valves XV-101A/B governed
     by Interlock I-101, Transfer Pump P-103, Steam-Coil Evaporator E-101, Steam Trap
     ST-101 (40 °C Pinch condensate to TV-101 / R-101A jacket), Crystallizer CR-101 / HV-103.
3. Real-Time Continuous ODE Engine, Predictive Time-To-Failure (TTF) Alarms & Sandbox:
   - Sub-stepped coupled mass, molar, pH buffer, foam equilibrium, and energy balances.
   - ISA-101 predictive alarm beacon: flashing red critical alert (TTF <= 45 s) and
     preventive amber warning (45 s < TTF <= 180 s) with perimeter equipment highlight.
   - +5 min (300 s) Fast-Forward Predictive Sandbox with non-blocking Checkpoint & Revert.
===============================================================================
"""

import sys
import os
import ast
import math
import copy
import random
import textwrap
import numpy as np
import tkinter as tk
from tkinter import ttk
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Polygon, Rectangle, Circle, FancyBboxPatch, Arc
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


# =============================================================================
# MODULE 1: THERMODYNAMIC CONSTANTS & FIXED 1,000 L ASME CSTR GEOMETRY
# =============================================================================

# Molecular weights [g/mol]
MW_CH3COOH   = 60.052   # Acetic acid
MW_C6H8O7    = 192.124  # Anhydrous citric acid
MW_NAHCO3    = 84.007   # Sodium bicarbonate
MW_CH3COONA  = 82.034   # Anhydrous sodium acetate
MW_NA3C6H5O7 = 258.069  # Anhydrous trisodium citrate
MW_CO2       = 44.010   # Carbon dioxide
MW_H2O       = 18.015   # Water

# Acid dissociation constants (pKa at 25 °C)
PKA_ACETIC   = 4.76     # CH3COOH
PKA1_CITRIC  = 3.13     # C6H8O7 (1st deprotonation)
PKA2_CITRIC  = 4.76     # C6H8O7 (2nd deprotonation)
PKA3_CITRIC  = 6.40     # C6H8O7 (3rd deprotonation)

# Physical & thermodynamic properties at 25 °C, 1 atm
R_GAS_LATM   = 0.082057 # L·atm / (mol·K)
R_GAS_SI     = 8.31446  # J / (mol·K)
VOL_MOL_CO2  = 24.45    # L / mol ideal gas at 25 °C, 1 atm
RHO_WATER    = 1.00     # kg / L (1,000 kg/m³)
CP_WATER     = 4.184    # kJ / (kg·K)
CP_SOLUTION  = 4.020    # kJ / (kg·K) aqueous salt liquor

# Effective aqueous neutralization enthalpies in continuous CSTR [kJ / mol acid] (Endothermic)
DELTA_H_ACETIC = +14.60 # kJ / mol CH3COOH neutralized (aqueous continuous basis)
DELTA_H_CITRIC = +19.80 # kJ / mol C6H8O7 neutralized (aqueous continuous basis)

# Aqueous salt solubility at 25 °C [g anhydrous salt / 100 g H2O]
SOLUB_ACETATE_25C = 46.5
SOLUB_CITRATE_25C = 72.0

# Calibrated bench-scale kinetic reference data
BENCH_REFERENCE_DATA = {
    "train_a": {
        "system_name": "Train A Reference: 5.0% w/v Acetic Acid + NaHCO3 (Jacketed SS-316L)",
        "v_liq_mL": 500.0,
        "conc_ac_wv": 5.0,
        "conc_molar": 0.833,
        "m_bic_g": 35.0,
        "T0_C": 25.0,
        "t_rxn_s": 60.0,
        "v_ap_max_mL": 920.0,
        "u_wall_W_m2K": 85.0,
        "k_rxn_apparent": 0.120,
        "salt_product": "Sodium Acetate",
        "salt_mw": MW_CH3COONA,
    },
    "train_b": {
        "system_name": "Train B Reference: 5.5% w/v Clarified Citric Acid + 3 NaHCO3 (Adiabatic EPS)",
        "v_liq_mL": 500.0,
        "conc_ac_wv": 5.5,
        "conc_molar": 0.286,
        "m_bic_g": 36.0,
        "T0_C": 25.0,
        "t_rxn_s": 75.0,
        "v_ap_max_mL": 950.0,
        "u_wall_W_m2K": 15.0,
        "k_rxn_apparent": 0.095,
        "salt_product": "Trisodium Citrate",
        "salt_mw": MW_NA3C6H5O7,
    },
}


class IndustrialCSTRGeometry:
    """
    Fixed 1,000 L (1.0 m³) ASME BPV Sec. VIII Div. 1 vertical cylindrical CSTR geometry:
    - Aspect ratio: H_T / D_T = 1.80
    - Internal diameter: D_T = 0.89 m (89 cm), radius R_T = 0.445 m
    - Cross-sectional area: A_trans = 0.622 m²
    - Total shell height: H_total = 1.60 m (160 cm)
    - Nominal steady-state liquid hold-up: V_liq,nom = 600 L (60% fill -> 96.5 cm)
    - Headspace foam freeboard: H_max_foam = 63.5 cm (400 L freeboard up to 160 cm)
    """

    def __init__(self, nominal_volume_L=1000.0, H_over_D=1.8):
        self.V_nom_L = 1000.0
        self.V_nom_m3 = 1.00
        self.H_over_D = 1.80

        self.D_T = 0.89
        self.R_T = self.D_T / 2.0
        self.A_trans = 0.622
        self.H_total = 1.60
        self.H_cil = 1.60

        self.V_liq_nom_L = 600.0
        self.H_liq_nom_m = 0.965
        self.H_max_espuma_m = 0.635

        # Standard Rushton turbine geometry (D_imp = D_T / 3)
        self.D_imp = 0.30
        self.W_baffle = 0.089

    def liquid_height_m(self, V_liq_m3):
        V_m3 = max(0.0, float(V_liq_m3))
        return min(self.H_total, V_m3 / self.A_trans)

    def liquid_height_cm(self, V_liq_L):
        V_m3 = max(0.0, float(V_liq_L)) / 1000.0
        return self.liquid_height_m(V_m3) * 100.0

    def wetted_area_m2(self, V_liq_m3):
        V_m3 = max(0.0, float(V_liq_m3))
        if V_m3 <= 1e-6:
            return 0.0
        h_liq = self.liquid_height_m(V_m3)
        return self.A_trans + 2.0 * math.pi * self.R_T * h_liq

    def fill_fraction(self, V_liq_m3):
        return max(0.0, min(1.0, float(V_liq_m3) / self.V_nom_m3))


class IndustrialScaleParameters:
    """
    Nominal steady-state operating design for 1,000 L continuous CSTR trains:
    - Steady liquid hold-up: V_liq = 600 L (96.5 cm)
    - Mean residence time: tau = 20 min (1,200 s)
    - Liquid feed flow rate per train: F_in = 30.0 L/min
    - Stoichiometric NaHCO3 feed rate: 2.10 kg/min (Train A) / 2.15 kg/min (Train B)
    - Agitation speed: 42 RPM (shaft power ~0.048 kW)
    """

    def __init__(self, bench_data=None, V_nominal_ind_L=1000.0, agitation_criterion="P_V"):
        self.bench_data = bench_data if bench_data is not None else BENCH_REFERENCE_DATA
        self.V_nom_ind_L = 1000.0
        self.agitation_criterion = agitation_criterion
        self.recalculate()

    def recalculate(self):
        self.geom_A = IndustrialCSTRGeometry(1000.0)
        self.geom_B = IndustrialCSTRGeometry(1000.0)

        self.V_liq_steady_L = 600.0
        self.V_liq_steady_m3 = 0.60
        self.tau_nominal_min = 20.0
        self.F_in_nom_L_min = self.V_liq_steady_L / self.tau_nominal_min  # 30.0 L/min

        mol_ac_min = self.F_in_nom_L_min * 0.833
        self.m_bic_nom_kg_min = (mol_ac_min * MW_NAHCO3) / 1000.0  # ~2.10 kg/min

        self.RPM_ind = 42.0
        self.Power_kW = 0.048

        mol_salt_h = mol_ac_min * 60.0
        self.nominal_crystal_rate_kg_h = (mol_salt_h * MW_CH3COONA / 1000.0) * 0.92  # ~113 kg/h


# =============================================================================
# MODULE 2: CONTINUOUS CSTR SIMULATION ENGINE & PREDICTIVE TTF ALARMS
# =============================================================================

class ContinuousPlantSimulationEngine:
    """
    Real-time continuous physicochemical engine for parallel 1,000 L CSTRs (R-101A & R-101B):
    - Sub-stepped dynamic mass, species, buffer pH, foam height, and thermal ODEs.
    - Predictive Time-To-Failure (TTF) diagnostic engine:
        * CRITICAL (flashing red): TTF <= 45 s
        * WARNING (preventive amber): 45 s < TTF <= 180 s
        * NORMAL (steady green): safe within specification
    - +5 min (300 s) Fast-Forward Predictive Sandbox with deep-copy Checkpoint & Revert.
    """

    MODE_ALIASES = {
        "PARALLEL": "PARALLEL",
        "DUAL": "PARALLEL",
        "CAMPAIGN_A": "CAMPAIGN_A",
        "SOLO_A": "CAMPAIGN_A",
        "CAMPAIGN_B": "CAMPAIGN_B",
        "SOLO_B": "CAMPAIGN_B",
    }

    def __init__(self, V_nominal_L=1000.0, operating_mode="PARALLEL", agitation_criterion="P_V"):
        self.operating_mode = self.MODE_ALIASES.get(operating_mode, "PARALLEL")
        self.agitation_criterion = agitation_criterion
        self.V_nom_L = 1000.0

        self.scale = IndustrialScaleParameters(
            bench_data=BENCH_REFERENCE_DATA,
            V_nominal_ind_L=1000.0,
            agitation_criterion=self.agitation_criterion,
        )
        self.geom = self.scale.geom_A

        # Live process inputs & disturbances
        self.disturbances = {
            "conc_ac_pv_a": 5.0,          # Acetic acid feed TK-101 [% w/v]
            "conc_ac_pv_b": 5.5,          # Citric acid feed TK-102 [% w/v]
            "pulp_pct_b": 2.0,            # Suspended pulp fraction in TK-102 [%]
            "purity_bic_pct": 99.0,       # NaHCO3 purity / dryness in S-101 [%]
            "F_in_a_L_min": 30.0,         # Pump P-101 flow rate to R-101A [L/min]
            "m_dot_bic_a_kg_min": 2.10,   # Rotary valve RV-101A NaHCO3 rate [kg/min]
            "F_in_b_L_min": 30.0,         # Pump P-102 flow rate to R-101B [L/min]
            "m_dot_bic_b_kg_min": 2.15,   # Rotary valve RV-101B NaHCO3 rate [kg/min]
            "steam_e101_pct": 100.0,      # LP Steam supply to E-101 coil [%]
            "filter_clogged": False,      # Inline Fine Mesh Filter F-101 fouled
            "random_drift": False,        # Stochastic feed fluctuation generator
        }

        # Equipment states & ISA-5.1 control elements
        self.operations = {
            "p_101_on": True,             # Acetic acid feed pump P-101 (TK-101 -> R-101A)
            "p_102_on": True,             # Citric acid feed pump P-102 (TK-102 -> F-101 -> R-101B)
            "p_103_on": True,             # Neutralized liquor transfer pump P-103 (-> E-101)
            "p_104_on": True,             # Diaphragm ethanol metering pump P-104 (TK-103)
            "rv_101a_on": True,           # Rotary solids valve RV-101A (-> R-101A)
            "rv_101b_on": True,           # Rotary solids valve RV-101B (-> R-101B)
            "fcv_101a_open": False,       # Selective ethanol control valve FCV-101A (LIC-101)
            "fcv_101b_open": False,       # Selective ethanol control valve FCV-101B (LIC-102)
            "tv_101_open": True,          # Pinch condensate jacket valve TV-101 (TIC-101)
            "tv_101_pct": 100.0,
            "pcv_101_on": True,           # Back-pressure ethanol recycle valve PCV-101
            "hv_102_open": False,         # Manual pulp blowdown valve HV-102 on F-101
            "xv_101a": True,              # Automated bottom block valve XV-101A (Interlock I-101)
            "xv_101b": True,              # Automated bottom block valve XV-101B (Interlock I-101)
            "hv_103": True,               # Crystallizer slurry discharge valve HV-103
            "filter_purged": True,
        }

        self.t_actual = 0.0
        self.dt = 0.50

        # R-101A state (1,000 L Jacketed SS-316L CSTR — Train A: Sodium Acetate)
        self.r_a_V_liq = 600.0
        self.r_a_C_acid = 0.0125
        self.r_a_C_salt = 0.820
        self.r_a_C_bic = 0.046
        self.r_a_T = 25.1
        self.r_a_h_espuma_m = 0.10
        self.r_a_conv = 0.985
        self.r_a_pH = 7.20
        self.r_a_co2_flujo_L_min = 605.0

        # R-101B state (1,000 L Adiabatic EPS CSTR — Train B: Trisodium Citrate)
        self.r_b_V_liq = 600.0
        self.r_b_C_acid = 0.0045
        self.r_b_C_salt = 0.281
        self.r_b_C_bic = 0.050
        self.r_b_T = 23.2
        self.r_b_h_espuma_m = 0.12
        self.r_b_conv = 0.984
        self.r_b_pH = 7.15
        self.r_b_co2_flujo_L_min = 618.0

        # Previous step states for numerical time-derivative estimation (TTF)
        self._prev_H_tot_a = 106.5
        self._prev_H_tot_b = 108.5
        self._prev_pH_a = 7.20
        self._prev_pH_b = 7.15
        self._prev_T_a = 25.1
        self._prev_T_b = 23.2
        self._filter_fault_t0 = None

        self.current_alarm = {
            "level": "NORMAL",            # "NORMAL", "WARNING", "CRITICAL"
            "unit": None,                 # "R-101A", "R-101B", "E-101", "F-101", "CR-101"
            "message": "[NORMAL] 1,000 L CSTR trains operating in safe steady state within specification.",
            "ttf_s": None,
            "action": None,
        }

        # Overhead CO2 header (FI-103) & Knock-Out Pot / Demister (V-101)
        self.co2_flujo_total_L_min = 1223.0
        self.co2_total_kg = 0.0
        self.v101_condensado_L = 0.0

        # Downstream: Evaporator E-101, Steam Trap ST-101 (Pinch), Crystallizer CR-101
        self.e101_V_liq = 500.0
        self.e101_tasa_evap_kg_h = 35.0
        self.pinch_T_condensado = 40.0
        self.cr101_V_liq = 400.0
        self.cr101_tasa_cristales_kg_h = 113.0
        self.cr101_cristales_totales_kg = 0.0
        self.f_extract_total_L_min = 60.0
        self.factor_flujo_downstream = 1.0

        # Continuous pipe dash phase [0.0 .. 1.0)
        self.pipe_flow_phase = 0.0

        self._settle_nominal_steady_state()
        self.checkpoint = None
        self.save_checkpoint()

    def _settle_nominal_steady_state(self):
        """Relaxes fast chemical species to exact continuous ODE steady state at t = 0."""
        for _ in range(40):
            self.step_dt(0.5, update_clock=False)
        self.r_a_V_liq = 600.0
        self.r_b_V_liq = 600.0
        self.r_a_T = 25.1
        self.r_b_T = 23.2
        self.r_a_h_espuma_m = 0.10
        self.r_b_h_espuma_m = 0.12
        self.co2_total_kg = 0.0
        self.v101_condensado_L = 0.0
        self.cr101_cristales_totales_kg = 0.0
        self.e101_V_liq = 500.0
        self.cr101_V_liq = 400.0
        self._prev_H_tot_a = 106.5
        self._prev_H_tot_b = 108.5
        self._prev_pH_a = self.r_a_pH
        self._prev_pH_b = self.r_b_pH
        self._prev_T_a = self.r_a_T
        self._prev_T_b = self.r_b_T
        self.evaluate_predictive_alarms(0.5)

    def set_operating_mode(self, new_mode):
        mapped = self.MODE_ALIASES.get(new_mode)
        if mapped:
            self.operating_mode = mapped

    def train_a_active(self):
        return self.operating_mode in ("PARALLEL", "CAMPAIGN_A")

    def train_b_active(self):
        return self.operating_mode in ("PARALLEL", "CAMPAIGN_B")

    def reset_plant(self):
        """Resets cumulative counters, equipment states, and steady-state initial conditions."""
        self.t_actual = 0.0
        self.co2_total_kg = 0.0
        self.cr101_cristales_totales_kg = 0.0
        self.v101_condensado_L = 0.0

        self.r_a_V_liq = 600.0
        self.r_b_V_liq = 600.0
        self.r_a_h_espuma_m = 0.10
        self.r_b_h_espuma_m = 0.12
        self.r_a_C_acid = 0.0125
        self.r_a_C_bic = 0.046
        self.r_a_C_salt = 0.820
        self.r_a_conv = 0.985
        self.r_a_pH = 7.20
        self.r_a_co2_flujo_L_min = 605.0 if self.train_a_active() else 0.0

        self.r_b_C_acid = 0.0045
        self.r_b_C_bic = 0.050
        self.r_b_C_salt = 0.281
        self.r_b_conv = 0.984
        self.r_b_pH = 7.15
        self.r_b_co2_flujo_L_min = 618.0 if self.train_b_active() else 0.0

        self.co2_flujo_total_L_min = self.r_a_co2_flujo_L_min + self.r_b_co2_flujo_L_min
        self.r_a_T = 25.1
        self.r_b_T = 23.2
        self.pinch_T_condensado = 40.0
        self.e101_V_liq = 500.0
        self.e101_tasa_evap_kg_h = 35.0
        self.cr101_V_liq = 400.0
        self.cr101_tasa_cristales_kg_h = 113.0 if self.operating_mode == "PARALLEL" else 56.5

        self.disturbances.update({
            "conc_ac_pv_a": 5.0,
            "conc_ac_pv_b": 5.5,
            "pulp_pct_b": 2.0,
            "purity_bic_pct": 99.0,
            "F_in_a_L_min": 30.0,
            "m_dot_bic_a_kg_min": 2.10,
            "F_in_b_L_min": 30.0,
            "m_dot_bic_b_kg_min": 2.15,
            "steam_e101_pct": 100.0,
            "filter_clogged": False,
            "random_drift": False,
        })

        for key in (
            "p_101_on", "p_102_on", "p_103_on", "p_104_on",
            "rv_101a_on", "rv_101b_on", "xv_101a", "xv_101b",
            "hv_103", "tv_101_open", "pcv_101_on", "filter_purged",
        ):
            self.operations[key] = True
        self.operations["fcv_101a_open"] = False
        self.operations["fcv_101b_open"] = False
        self.operations["hv_102_open"] = False

        self._filter_fault_t0 = None
        self._prev_H_tot_a = 106.5
        self._prev_H_tot_b = 108.5
        self._prev_pH_a = 7.20
        self._prev_pH_b = 7.15
        self._prev_T_a = 25.1
        self._prev_T_b = 23.2

        self.current_alarm = {
            "level": "NORMAL",
            "unit": None,
            "message": "[NORMAL] 1,000 L CSTR trains operating in safe steady state within specification.",
            "ttf_s": None,
            "action": None,
        }
        self._settle_nominal_steady_state()
        self.save_checkpoint()

    # -------------------------------------------------------------------------
    # PREDICTIVE DIAGNOSTICS & TIME-TO-FAILURE (TTF) ALARM ENGINE
    # -------------------------------------------------------------------------
    def evaluate_predictive_alarms(self, dt):
        """
        Computes real-time state derivatives and estimates Time-To-Failure (TTF):
        - CRITICAL (flashing red): TTF <= 45 s
        - WARNING (amber): 45 s < TTF <= 180 s
        """
        H_max_cm = 160.0

        H_liq_a_cm = (self.r_a_V_liq / (self.geom.A_trans * 1000.0)) * 100.0
        H_tot_a_cm = H_liq_a_cm + (self.r_a_h_espuma_m * 100.0)

        H_liq_b_cm = (self.r_b_V_liq / (self.geom.A_trans * 1000.0)) * 100.0
        H_tot_b_cm = H_liq_b_cm + (self.r_b_h_espuma_m * 100.0)

        dt_sec = max(1e-3, float(dt))
        dH_tot_a = (H_tot_a_cm - self._prev_H_tot_a) / dt_sec
        dH_tot_b = (H_tot_b_cm - self._prev_H_tot_b) / dt_sec
        dpH_a = (self.r_a_pH - self._prev_pH_a) / dt_sec
        dpH_b = (self.r_b_pH - self._prev_pH_b) / dt_sec
        dT_a = (self.r_a_T - self._prev_T_a) / dt_sec

        self._prev_H_tot_a = H_tot_a_cm
        self._prev_H_tot_b = H_tot_b_cm
        self._prev_pH_a = self.r_a_pH
        self._prev_pH_b = self.r_b_pH
        self._prev_T_a = self.r_a_T
        self._prev_T_b = self.r_b_T

        candidates = []

        # 1. FOAM OVERFLOW / HEADSPACE FREEBOARD DEPLETION (R-101A & R-101B)
        if self.train_a_active():
            if H_tot_a_cm >= 158.0 or (self.r_a_h_espuma_m >= 0.45 and not self.operations["fcv_101a_open"]):
                ttf_foam_a = 0 if H_tot_a_cm >= 158.0 else max(5, int((H_max_cm - H_tot_a_cm) / max(0.35, abs(dH_tot_a))))
                candidates.append({
                    "level": "CRITICAL",
                    "unit": "R-101A",
                    "ttf_s": min(35, ttf_foam_a),
                    "message": f"[CRITICAL - R-101A]: FOAM OVERFLOW SURGE ({H_tot_a_cm:.0f}/160 cm) — TTF {min(35, ttf_foam_a)} s",
                    "action": "SCADA Action: Click FCV-101A to dose ethanol antifoam (Marangoni collapse) or throttle P-101.",
                })
            elif dH_tot_a > 0.05 and H_tot_a_cm > 115.0:
                ttf_esp_a = max(1.0, (H_max_cm - H_tot_a_cm) / dH_tot_a)
                if ttf_esp_a <= 45.0:
                    candidates.append({
                        "level": "CRITICAL",
                        "unit": "R-101A",
                        "ttf_s": int(ttf_esp_a),
                        "message": f"[CRITICAL - R-101A]: FOAM OVERFLOW IN {int(ttf_esp_a)} s ({H_tot_a_cm:.0f}/160 cm)",
                        "action": "SCADA Action: Click FCV-101A (Ethanol Antifoam) immediately or reduce P-101 feed.",
                    })
                elif ttf_esp_a <= 180.0:
                    candidates.append({
                        "level": "WARNING",
                        "unit": "R-101A",
                        "ttf_s": int(ttf_esp_a),
                        "message": f"[WARNING - R-101A]: Foam interface rising ({H_tot_a_cm:.0f} cm); freeboard limit in {int(ttf_esp_a)} s",
                        "action": "SCADA Action: Monitor LIC-101 or open FCV-101A ethanol dosing valve.",
                    })

        if self.train_b_active():
            if H_tot_b_cm >= 158.0 or (self.r_b_h_espuma_m >= 0.45 and not self.operations["fcv_101b_open"]):
                ttf_foam_b = 0 if H_tot_b_cm >= 158.0 else max(5, int((H_max_cm - H_tot_b_cm) / max(0.35, abs(dH_tot_b))))
                candidates.append({
                    "level": "CRITICAL",
                    "unit": "R-101B",
                    "ttf_s": min(30, ttf_foam_b),
                    "message": f"[CRITICAL - R-101B]: FOAM OVERFLOW SURGE ({H_tot_b_cm:.0f}/160 cm) — TTF {min(30, ttf_foam_b)} s",
                    "action": "SCADA Action: Click FCV-101B to dose ethanol antifoam or purge F-101 / HV-102.",
                })
            elif dH_tot_b > 0.05 and H_tot_b_cm > 115.0:
                ttf_esp_b = max(1.0, (H_max_cm - H_tot_b_cm) / dH_tot_b)
                if ttf_esp_b <= 45.0:
                    candidates.append({
                        "level": "CRITICAL",
                        "unit": "R-101B",
                        "ttf_s": int(ttf_esp_b),
                        "message": f"[CRITICAL - R-101B]: FOAM OVERFLOW IN {int(ttf_esp_b)} s ({H_tot_b_cm:.0f}/160 cm)",
                        "action": "SCADA Action: Click FCV-101B (Ethanol Antifoam) or purge filter F-101 / HV-102.",
                    })
                elif ttf_esp_b <= 180.0:
                    candidates.append({
                        "level": "WARNING",
                        "unit": "R-101B",
                        "ttf_s": int(ttf_esp_b),
                        "message": f"[WARNING - R-101B]: Triprotic CO2 foam rising ({H_tot_b_cm:.0f} cm); overflow in {int(ttf_esp_b)} s",
                        "action": "SCADA Action: Monitor LIC-102 or activate selective antifoam valve FCV-101B.",
                    })

        # 2. STOICHIOMETRIC ACID BREAKTHROUGH & LOW CONVERSION
        n_dot_ac_a = (self.disturbances["F_in_a_L_min"] * (self.disturbances["conc_ac_pv_a"] * 10.0 / MW_CH3COOH)) / 60.0
        n_dot_bic_a = ((self.disturbances["m_dot_bic_a_kg_min"] * 1000.0 / MW_NAHCO3) * (self.disturbances["purity_bic_pct"] / 100.0)) / 60.0
        acid_excess_a = n_dot_ac_a - n_dot_bic_a

        if self.train_a_active():
            uncompensated_feed_fault_a = (
                (self.disturbances["conc_ac_pv_a"] >= 7.0 or self.disturbances["purity_bic_pct"] <= 85.0)
                and acid_excess_a > 0.02
            )
            if uncompensated_feed_fault_a or self.r_a_pH <= 6.25 or self.r_a_conv < 0.88:
                ttf_a = 0 if self.r_a_pH <= 5.8 else int(max(0.0, (self.r_a_pH - 5.8) / max(0.008, abs(dpH_a))))
                candidates.append({
                    "level": "CRITICAL",
                    "unit": "R-101A",
                    "ttf_s": min(15, ttf_a),
                    "message": f"[CRITICAL - R-101A]: ACID BREAKTHROUGH (pH {self.r_a_pH:.2f}, X {self.r_a_conv*100:.1f}%) — UNNEUTRALIZED FEED",
                    "action": "SCADA Action: Click Interlock I-101 to auto-balance stoichiometry or increase RV-101A.",
                })
            elif self.r_a_pH < 6.5 or self.r_a_conv < 0.90 or acid_excess_a > 0.05:
                ttf_a = int(max(0.0, (self.r_a_pH - 5.8) / max(0.008, abs(dpH_a))))
                if ttf_a <= 45:
                    candidates.append({
                        "level": "CRITICAL",
                        "unit": "R-101A",
                        "ttf_s": ttf_a,
                        "message": f"[CRITICAL - R-101A]: EFFLUENT ACIDIFICATION (pH < 5.8) IN {ttf_a} s (pH {self.r_a_pH:.2f}, X {self.r_a_conv*100:.1f}%)",
                        "action": "SCADA Action: Click Interlock I-101 to auto-balance stoichiometry or increase RV-101A.",
                    })
                elif ttf_a <= 180:
                    candidates.append({
                        "level": "WARNING",
                        "unit": "R-101A",
                        "ttf_s": ttf_a,
                        "message": f"[WARNING - R-101A]: Acidic drift detected (pH {self.r_a_pH:.2f}); off-spec effluent in {ttf_a} s",
                        "action": "SCADA Action: Click Interlock I-101 or trim rotary feeder RV-101A.",
                    })

        n_dot_ac_b = (self.disturbances["F_in_b_L_min"] * (self.disturbances["conc_ac_pv_b"] * 10.0 / MW_C6H8O7)) / 60.0
        n_dot_bic_b = ((self.disturbances["m_dot_bic_b_kg_min"] * 1000.0 / MW_NAHCO3) * (self.disturbances["purity_bic_pct"] / 100.0)) / 60.0
        acid_excess_b = 3.0 * n_dot_ac_b - n_dot_bic_b

        if self.train_b_active():
            uncompensated_feed_fault_b = (
                (self.disturbances["conc_ac_pv_b"] >= 7.5 or self.disturbances["purity_bic_pct"] <= 85.0)
                and acid_excess_b > 0.02
            )
            if uncompensated_feed_fault_b or self.r_b_pH <= 6.25 or self.r_b_conv < 0.88:
                ttf_b = 0 if self.r_b_pH <= 5.8 else int(max(0.0, (self.r_b_pH - 5.8) / max(0.008, abs(dpH_b))))
                candidates.append({
                    "level": "CRITICAL",
                    "unit": "R-101B",
                    "ttf_s": min(15, ttf_b),
                    "message": f"[CRITICAL - R-101B]: ACID BREAKTHROUGH (pH {self.r_b_pH:.2f}, X {self.r_b_conv*100:.1f}%) — 1:3 ALKALI DEFICIT",
                    "action": "SCADA Action: Click Interlock I-101 to auto-balance 1:3 stoichiometry or increase RV-101B.",
                })
            elif self.r_b_pH < 6.5 or self.r_b_conv < 0.90 or acid_excess_b > 0.05:
                ttf_b = int(max(0.0, (self.r_b_pH - 5.8) / max(0.008, abs(dpH_b))))
                if ttf_b <= 45:
                    candidates.append({
                        "level": "CRITICAL",
                        "unit": "R-101B",
                        "ttf_s": ttf_b,
                        "message": f"[CRITICAL - R-101B]: EFFLUENT ACIDIFICATION (pH < 5.8) IN {ttf_b} s (pH {self.r_b_pH:.2f}, X {self.r_b_conv*100:.1f}%)",
                        "action": "SCADA Action: Click Interlock I-101 to auto-balance stoichiometry or increase RV-101B.",
                    })
                elif ttf_b <= 180:
                    candidates.append({
                        "level": "WARNING",
                        "unit": "R-101B",
                        "ttf_s": ttf_b,
                        "message": f"[WARNING - R-101B]: Acidic drift detected (pH {self.r_b_pH:.2f}); off-spec effluent in {ttf_b} s",
                        "action": "SCADA Action: Click Interlock I-101 or trim rotary feeder RV-101B.",
                    })

        # 3. PINCH HEAT INTEGRATION / STEAM LOSS (E-101 -> ST-101 -> TV-101 -> R-101A JACKET)
        if self.disturbances["steam_e101_pct"] < 40.0 or (self.train_a_active() and not self.operations["tv_101_open"]) or self.pinch_T_condensado < 30.0:
            if self.train_a_active() and self.r_a_T <= 19.5:
                candidates.append({
                    "level": "CRITICAL",
                    "unit": "R-101A",
                    "ttf_s": 20,
                    "message": f"[CRITICAL - E-101 / R-101A]: ENDOTHERMIC SUBCOOLING ({self.r_a_T:.1f} °C < 19.5 °C) — PINCH HEAT LOSS",
                    "action": "SCADA Action: Click TV-101 (or ST-101) to restore LP Steam & 40 °C Pinch condensate flow.",
                })
            else:
                dT_drop = max(0.06, abs(dT_a) if dT_a < 0 else 0.06)
                ttf_t_a = max(15.0, (self.r_a_T - 18.0) / dT_drop)
                if ttf_t_a <= 45.0:
                    candidates.append({
                        "level": "CRITICAL",
                        "unit": "R-101A",
                        "ttf_s": int(ttf_t_a),
                        "message": f"[CRITICAL - R-101A]: JACKET SUBCOOLING < 18 °C IN {int(ttf_t_a)} s (PINCH LOSS)",
                        "action": "SCADA Action: Click TV-101 to restore E-101 LP Steam & jacket condensate loop.",
                    })
                elif ttf_t_a <= 180.0:
                    candidates.append({
                        "level": "WARNING",
                        "unit": "E-101",
                        "ttf_s": int(ttf_t_a),
                        "message": f"[WARNING - E-101 / ST-101]: Low Pinch steam duty ({self.disturbances['steam_e101_pct']:.0f}%); R-101A cooling < 20 °C in {int(ttf_t_a)} s",
                        "action": "SCADA Action: Click TV-101 (or restore E-101 Steam slider) to recover 40 °C Pinch condensate.",
                    })

        # 4. INLINE FINE MESH FILTER F-101 FOULING (TRAIN B)
        if self.disturbances["filter_clogged"] or not self.operations["filter_purged"]:
            if self._filter_fault_t0 is None:
                self._filter_fault_t0 = self.t_actual
            elapsed_fault = self.t_actual - self._filter_fault_t0
            ttf_filter = max(0, int(60.0 - elapsed_fault))
            if ttf_filter <= 45:
                candidates.append({
                    "level": "CRITICAL",
                    "unit": "F-101",
                    "ttf_s": ttf_filter,
                    "message": f"[CRITICAL - F-101]: PULP PLUGGING & P-102 DEAD-HEAD IN {ttf_filter} s (FLOW RESTRICTED 80%)",
                    "action": "SCADA Action: Click F-101 or manual blowdown valve HV-102 immediately to purge pulp.",
                })
            else:
                candidates.append({
                    "level": "WARNING",
                    "unit": "F-101",
                    "ttf_s": ttf_filter,
                    "message": f"[WARNING - F-101]: Progressive pulp fouling across mesh screen; full blockage in {ttf_filter} s",
                    "action": "SCADA Action: Click F-101 or blowdown valve HV-102 to flush retained solids.",
                })
        else:
            self._filter_fault_t0 = None

        # 5. AUTOMATED BLOCK VALVES XV-101A/B, FEED PUMPS P-101/102 & ROTARY VALVES RV-101A/B
        for tag, is_active, xv_key, pump_key, vol, f_key, xv_lbl, pump_lbl, media_lbl in [
            ("A", self.train_a_active(), "xv_101a", "p_101_on", self.r_a_V_liq, "F_in_a_L_min", "XV-101A", "P-101", "acetic acid"),
            ("B", self.train_b_active(), "xv_101b", "p_102_on", self.r_b_V_liq, "F_in_b_L_min", "XV-101B", "P-102", "citric acid"),
        ]:
            if not is_active:
                continue
            unit_tag = f"R-101{tag}"
            if (not self.operations[xv_key]) and self.operations[pump_key]:
                f_l_s = max(1e-6, self.disturbances[f_key] / 60.0)
                ttf_h = int(max(0.0, (1000.0 - vol) / f_l_s))
                candidates.append({
                    "level": "CRITICAL" if ttf_h <= 45 else "WARNING",
                    "unit": unit_tag,
                    "ttf_s": ttf_h,
                    "message": f"[CRITICAL - {unit_tag}]: DISCHARGE VALVE {xv_lbl} CLOSED WITH {pump_lbl} RUNNING — OVERFILL IN {ttf_h} s",
                    "action": f"SCADA Action: Click {xv_lbl} (or Interlock I-101) to open bottom discharge, or stop {pump_lbl}.",
                })
            if not self.operations[pump_key]:
                candidates.append({
                    "level": "CRITICAL",
                    "unit": unit_tag,
                    "ttf_s": 5,
                    "message": f"[CRITICAL - {unit_tag}]: FEED PUMP {pump_lbl} TRIPPED — LOSS OF CONTINUOUS {media_lbl.upper()} FEED",
                    "action": f"SCADA Action: Click {pump_lbl} to restart continuous liquid feed to {unit_tag}.",
                })
            rv_key = "rv_101a_on" if tag == "A" else "rv_101b_on"
            if (not self.operations[rv_key]) and self.operations[pump_key]:
                candidates.append({
                    "level": "CRITICAL",
                    "unit": unit_tag,
                    "ttf_s": 10,
                    "message": f"[CRITICAL - {unit_tag}]: ROTARY VALVE RV-101{tag} STOPPED — ALKALI LOSS & RAPID ACIDIFICATION",
                    "action": f"SCADA Action: Click RV-101{tag} to resume solid NaHCO3 metering.",
                })

        # 6. DOWNSTREAM TRANSFER & CRYSTALLIZER DISCHARGE
        active_xv_open = (self.train_a_active() and self.operations["xv_101a"]) or (
            self.train_b_active() and self.operations["xv_101b"]
        )
        if (not self.operations["p_103_on"]) or (not active_xv_open):
            candidates.append({
                "level": "CRITICAL",
                "unit": "E-101",
                "ttf_s": 0,
                "message": "[CRITICAL - E-101 / CR-101]: DOWNSTREAM SALT PRODUCTION HALTED (0.0 kg/h) — LIQUOR TRANSFER BLOCKED",
                "action": "SCADA Action: Open XV-101A / XV-101B (or click I-101) and verify transfer pump P-103 is ON.",
            })
        if not self.operations["hv_103"]:
            candidates.append({
                "level": "CRITICAL",
                "unit": "CR-101",
                "ttf_s": 15,
                "message": "[CRITICAL - CR-101]: SLURRY DISCHARGE VALVE HV-103 CLOSED — CRYSTALLIZER INVENTORY ACCUMULATING",
                "action": "SCADA Action: Click valve HV-103 to resume crystal product withdrawal.",
            })

        criticals = [a for a in candidates if a["level"] == "CRITICAL"]
        warnings = [a for a in candidates if a["level"] == "WARNING"]

        if criticals:
            criticals.sort(key=lambda x: x["ttf_s"])
            self.current_alarm = criticals[0]
        elif warnings:
            warnings.sort(key=lambda x: x["ttf_s"])
            self.current_alarm = warnings[0]
        else:
            self.current_alarm = {
                "level": "NORMAL",
                "unit": None,
                "message": "[NORMAL] 1,000 L CSTR trains operating in safe steady state within specification.",
                "ttf_s": None,
                "action": None,
            }

    # -------------------------------------------------------------------------
    # CONTINUOUS NUMERICAL INTEGRATION (SUB-STEPPED ODE SOLVER)
    # -------------------------------------------------------------------------
    def step_dt(self, dt=0.50, update_clock=True):
        """Advances the continuous plant ODEs by dt seconds using stable sub-stepping."""
        dt = float(dt)
        if update_clock:
            self.t_actual += dt
            self.pipe_flow_phase = (self.pipe_flow_phase + 0.14) % 1.0

        dist = self.disturbances
        ops = self.operations

        if dist["random_drift"]:
            dist["conc_ac_pv_a"] = float(np.clip(dist["conc_ac_pv_a"] + random.uniform(-0.02, 0.02), 3.5, 7.5))
            dist["conc_ac_pv_b"] = float(np.clip(dist["conc_ac_pv_b"] + random.uniform(-0.02, 0.02), 3.8, 8.0))
            dist["purity_bic_pct"] = float(np.clip(dist["purity_bic_pct"] + random.uniform(-0.05, 0.05), 85.0, 100.0))

        f_in_a = dist["F_in_a_L_min"] if (ops["p_101_on"] and self.train_a_active()) else 0.0
        filter_factor = 0.20 if dist["filter_clogged"] else 1.0
        f_in_b = (dist["F_in_b_L_min"] * filter_factor) if (ops["p_102_on"] and self.train_b_active()) else 0.0

        m_bic_a = dist["m_dot_bic_a_kg_min"] if (ops["rv_101a_on"] and self.train_a_active()) else 0.0
        m_bic_b = dist["m_dot_bic_b_kg_min"] if (ops["rv_101b_on"] and self.train_b_active()) else 0.0

        n_sub = max(5, int(math.ceil(dt / 0.10)))
        dt_s = dt / n_sub

        # Pinch condensate header temperature [°C] from E-101 / ST-101
        pinch_steam_factor = dist["steam_e101_pct"] / 100.0
        self.pinch_T_condensado = 25.0 + 15.0 * pinch_steam_factor

        # 1. TRAIN A INTEGRATION: R-101A (1,000 L Jacketed CSTR — 1:1 Acetic Acid + NaHCO3)
        if self.train_a_active():
            for _ in range(n_sub):
                if ops["xv_101a"] and self.r_a_V_liq > 50.0:
                    f_out_a = max(
                        0.0,
                        30.0 * math.sqrt(max(0.0, self.r_a_V_liq - 50.0) / 550.0)
                        + 0.15 * (self.r_a_V_liq - 600.0),
                    )
                else:
                    f_out_a = 0.0

                dV_a = ((f_in_a - f_out_a) / 60.0) * dt_s
                self.r_a_V_liq = float(np.clip(self.r_a_V_liq + dV_a, 50.0, 1000.0))

                C_acid_in_a = (dist["conc_ac_pv_a"] * 10.0) / MW_CH3COOH
                n_bic_in_a = ((m_bic_a * 1000.0 / MW_NAHCO3) * (dist["purity_bic_pct"] / 100.0)) / 60.0
                n_acid_in_a = (f_in_a / 60.0) * C_acid_in_a

                k_a = 12.0 * math.exp(0.025 * (self.r_a_T - 25.0))
                r_inst_a = k_a * self.r_a_C_acid * self.r_a_C_bic
                r_rxn_a = min(r_inst_a, self.r_a_C_acid / dt_s * 0.9, self.r_a_C_bic / dt_s * 0.9)
                r_lim_a = min(n_bic_in_a, n_acid_in_a) / max(1.0, self.r_a_V_liq)
                if self.r_a_C_bic <= 0.005:
                    r_rxn_a = min(r_rxn_a, r_lim_a)

                dC_acid_a = (((f_in_a / 60.0) / self.r_a_V_liq) * (C_acid_in_a - self.r_a_C_acid) - r_rxn_a) * dt_s
                self.r_a_C_acid = float(np.clip(self.r_a_C_acid + dC_acid_a, 0.0001, 1.50))

                dC_bic_a = ((n_bic_in_a / self.r_a_V_liq) - ((f_out_a / 60.0 / self.r_a_V_liq) * self.r_a_C_bic) - r_rxn_a) * dt_s
                self.r_a_C_bic = float(np.clip(self.r_a_C_bic + dC_bic_a, 0.0001, 1.50))

                dC_salt_a = (r_rxn_a - ((f_out_a / 60.0 / self.r_a_V_liq) * self.r_a_C_salt)) * dt_s
                self.r_a_C_salt = float(np.clip(self.r_a_C_salt + dC_salt_a, 0.01, 2.00))

                self.r_a_conv = float(np.clip(1.0 - (self.r_a_C_acid / max(1e-3, C_acid_in_a)), 0.05, 0.999))
                ratio_buf_a = self.r_a_C_salt / max(1e-4, self.r_a_C_acid)
                self.r_a_pH = float(np.clip(PKA_ACETIC + 0.90 * math.log10(max(1e-3, ratio_buf_a)) + 17.5 * self.r_a_C_bic, 3.5, 8.8))

                mol_co2_sec_a = r_rxn_a * self.r_a_V_liq
                self.r_a_co2_flujo_L_min = mol_co2_sec_a * VOL_MOL_CO2 * 60.0

                if ops["fcv_101a_open"] and ops["p_104_on"]:
                    h_eq_a = 0.02
                else:
                    h_eq_a = 0.10 * (self.r_a_co2_flujo_L_min / 605.0) if self.r_a_co2_flujo_L_min > 5.0 else 0.02
                self.r_a_h_espuma_m = float(
                    np.clip(self.r_a_h_espuma_m + (h_eq_a - self.r_a_h_espuma_m) * (0.025 * dt_s), 0.02, self.geom.H_max_espuma_m)
                )

                T_in_a = 20.0
                Q_inflow_a = (f_in_a / 60.0) * 1.0 * CP_SOLUTION * (T_in_a - self.r_a_T)
                Q_rxn_a = -DELTA_H_ACETIC * mol_co2_sec_a

                T_jacket = self.pinch_T_condensado if ops["tv_101_open"] else self.r_a_T
                U_a = 85.0
                A_wet_a = self.geom.wetted_area_m2(self.r_a_V_liq / 1000.0)
                Q_jacket_a = (U_a * A_wet_a * (T_jacket - self.r_a_T)) / 1000.0

                dT_a = ((Q_inflow_a + Q_rxn_a + Q_jacket_a) / (self.r_a_V_liq * CP_SOLUTION)) * dt_s
                self.r_a_T = float(np.clip(self.r_a_T + dT_a, 15.0, 38.0))
        else:
            self.r_a_co2_flujo_L_min = 0.0

        # 2. TRAIN B INTEGRATION: R-101B (1,000 L Adiabatic EPS CSTR — 1:3 Citric Acid + 3 NaHCO3)
        if self.train_b_active():
            for _ in range(n_sub):
                if ops["xv_101b"] and self.r_b_V_liq > 50.0:
                    f_out_b = max(
                        0.0,
                        30.0 * math.sqrt(max(0.0, self.r_b_V_liq - 50.0) / 550.0)
                        + 0.15 * (self.r_b_V_liq - 600.0),
                    )
                else:
                    f_out_b = 0.0

                dV_b = ((f_in_b - f_out_b) / 60.0) * dt_s
                self.r_b_V_liq = float(np.clip(self.r_b_V_liq + dV_b, 50.0, 1000.0))

                C_acid_in_b = (dist["conc_ac_pv_b"] * 10.0) / MW_C6H8O7
                n_bic_in_b = ((m_bic_b * 1000.0 / MW_NAHCO3) * (dist["purity_bic_pct"] / 100.0)) / 60.0
                n_acid_in_b = (f_in_b / 60.0) * C_acid_in_b

                k_b = 32.0 * math.exp(0.025 * (self.r_b_T - 25.0))
                r_inst_b = k_b * self.r_b_C_acid * self.r_b_C_bic
                r_rxn_b = min(r_inst_b, self.r_b_C_acid / dt_s * 0.9, (self.r_b_C_bic / 3.0) / dt_s * 0.9)
                r_lim_b = min(n_bic_in_b / 3.0, n_acid_in_b) / max(1.0, self.r_b_V_liq)
                if self.r_b_C_bic <= 0.005:
                    r_rxn_b = min(r_rxn_b, r_lim_b)

                dC_acid_b = (((f_in_b / 60.0) / self.r_b_V_liq) * (C_acid_in_b - self.r_b_C_acid) - r_rxn_b) * dt_s
                self.r_b_C_acid = float(np.clip(self.r_b_C_acid + dC_acid_b, 0.0001, 1.00))

                dC_bic_b = ((n_bic_in_b / self.r_b_V_liq) - ((f_out_b / 60.0 / self.r_b_V_liq) * self.r_b_C_bic) - 3.0 * r_rxn_b) * dt_s
                self.r_b_C_bic = float(np.clip(self.r_b_C_bic + dC_bic_b, 0.0001, 1.00))

                dC_salt_b = (r_rxn_b - ((f_out_b / 60.0 / self.r_b_V_liq) * self.r_b_C_salt)) * dt_s
                self.r_b_C_salt = float(np.clip(self.r_b_C_salt + dC_salt_b, 0.01, 1.00))

                self.r_b_conv = float(np.clip(1.0 - (self.r_b_C_acid / max(1e-3, C_acid_in_b)), 0.05, 0.999))
                ratio_buf_b = self.r_b_C_salt / max(1e-4, self.r_b_C_acid)
                self.r_b_pH = float(np.clip(PKA2_CITRIC + 0.90 * math.log10(max(1e-3, ratio_buf_b)) + 15.6 * self.r_b_C_bic, 3.5, 8.5))

                mol_co2_sec_b = 3.0 * r_rxn_b * self.r_b_V_liq
                self.r_b_co2_flujo_L_min = mol_co2_sec_b * VOL_MOL_CO2 * 60.0

                if ops["fcv_101b_open"] and ops["p_104_on"]:
                    h_eq_b = 0.02
                else:
                    pulp_foam_factor = 1.25 if dist.get("filter_clogged", False) else 1.0
                    h_eq_b = (
                        0.12 * (self.r_b_co2_flujo_L_min / 618.0) * pulp_foam_factor
                        if self.r_b_co2_flujo_L_min > 5.0
                        else 0.02
                    )
                self.r_b_h_espuma_m = float(
                    np.clip(self.r_b_h_espuma_m + (h_eq_b - self.r_b_h_espuma_m) * (0.025 * dt_s), 0.02, self.geom.H_max_espuma_m)
                )

                Q_inflow_b = (f_in_b / 60.0) * 1.0 * CP_SOLUTION * (20.0 - self.r_b_T)
                Q_rxn_b = -DELTA_H_CITRIC * (mol_co2_sec_b / 3.0)
                dT_b = ((Q_inflow_b + Q_rxn_b) / (self.r_b_V_liq * CP_SOLUTION)) * dt_s
                self.r_b_T = float(np.clip(self.r_b_T + dT_b, 15.0, 32.0))
        else:
            self.r_b_co2_flujo_L_min = 0.0

        f_out_a_final = (
            max(0.0, 30.0 * math.sqrt(max(0.0, self.r_a_V_liq - 50.0) / 550.0) + 0.15 * (self.r_a_V_liq - 600.0))
            if (ops["xv_101a"] and self.train_a_active() and self.r_a_V_liq > 50.0)
            else 0.0
        )
        f_out_b_final = (
            max(0.0, 30.0 * math.sqrt(max(0.0, self.r_b_V_liq - 50.0) / 550.0) + 0.15 * (self.r_b_V_liq - 600.0))
            if (ops["xv_101b"] and self.train_b_active() and self.r_b_V_liq > 50.0)
            else 0.0
        )

        # 3. OVERHEAD CO2 VENT HEADER (FI-103) & KNOCK-OUT POT / DEMISTER (V-101)
        self.co2_flujo_total_L_min = self.r_a_co2_flujo_L_min + self.r_b_co2_flujo_L_min
        co2_mol_s = (self.co2_flujo_total_L_min / 60.0) / VOL_MOL_CO2
        self.co2_total_kg += (co2_mol_s * MW_CO2 / 1000.0) * dt
        self.v101_condensado_L += (self.co2_flujo_total_L_min * 0.00015 / 60.0) * dt

        # 4. DOWNSTREAM EVAPORATOR E-101 & AGITATED CRYSTALLIZER CR-101
        f_extract_total = (f_out_a_final + f_out_b_final) if ops["p_103_on"] else 0.0
        expected_nom_flow = 60.0 if self.operating_mode == "PARALLEL" else 30.0
        downstream_flow_factor = float(np.clip(f_extract_total / expected_nom_flow, 0.0, 1.5))
        self.f_extract_total_L_min = f_extract_total
        self.factor_flujo_downstream = downstream_flow_factor

        if ops["p_103_on"] and f_extract_total > 0.1:
            m_salt_a_kg_h = (f_out_a_final * self.r_a_C_salt * MW_CH3COONA) * 60.0 / 1000.0
            m_salt_b_kg_h = (f_out_b_final * self.r_b_C_salt * MW_NA3C6H5O7) * 60.0 / 1000.0
            m_salt_total_kg_h = (
                (m_salt_a_kg_h if self.train_a_active() else 0.0)
                + (m_salt_b_kg_h if self.train_b_active() else 0.0)
            )

            ph_factor_a = float(np.clip((self.r_a_pH - 4.5) / 1.7, 0.1, 1.0)) if self.train_a_active() else 1.0
            ph_factor_b = float(np.clip((self.r_b_pH - 4.5) / 2.0, 0.1, 1.0)) if self.train_b_active() else 1.0
            ph_factor = min(ph_factor_a, ph_factor_b)
            steam_factor = dist["steam_e101_pct"] / 100.0

            self.cr101_tasa_cristales_kg_h = m_salt_total_kg_h * 0.45 * ph_factor * steam_factor * downstream_flow_factor
            self.e101_tasa_evap_kg_h = 35.0 * steam_factor * min(1.0, downstream_flow_factor)
        else:
            self.cr101_tasa_cristales_kg_h = 0.0
            self.e101_tasa_evap_kg_h = 0.0

        if ops["hv_103"]:
            self.cr101_cristales_totales_kg += (self.cr101_tasa_cristales_kg_h / 3600.0) * dt
            if self.cr101_V_liq > 400.0:
                self.cr101_V_liq = max(400.0, self.cr101_V_liq - 2.0 * dt)
        else:
            self.cr101_V_liq = float(np.clip(self.cr101_V_liq + (self.cr101_tasa_cristales_kg_h / 3600.0) * 15.0 * dt, 0.0, 1000.0))

        self.evaluate_predictive_alarms(dt)

    # -------------------------------------------------------------------------
    # CHECKPOINT & +5 MIN PREDICTIVE SANDBOX (FAST-FORWARD CLONE)
    # -------------------------------------------------------------------------
    def save_checkpoint(self):
        self.checkpoint = {
            "t_actual": self.t_actual,
            "operating_mode": self.operating_mode,
            "disturbances": copy.deepcopy(self.disturbances),
            "operations": copy.deepcopy(self.operations),
            "r_a": (
                self.r_a_V_liq, self.r_a_C_acid, self.r_a_C_salt, self.r_a_C_bic,
                self.r_a_T, self.r_a_h_espuma_m, self.r_a_conv, self.r_a_pH, self.r_a_co2_flujo_L_min,
            ),
            "r_b": (
                self.r_b_V_liq, self.r_b_C_acid, self.r_b_C_salt, self.r_b_C_bic,
                self.r_b_T, self.r_b_h_espuma_m, self.r_b_conv, self.r_b_pH, self.r_b_co2_flujo_L_min,
            ),
            "downstream": (
                self.co2_flujo_total_L_min, self.co2_total_kg, self.v101_condensado_L,
                self.e101_V_liq, self.e101_tasa_evap_kg_h, self.cr101_V_liq,
                self.cr101_tasa_cristales_kg_h, self.cr101_cristales_totales_kg, self.pinch_T_condensado,
            ),
        }

    def revert_checkpoint(self):
        if not self.checkpoint:
            return False
        cp = self.checkpoint
        self.t_actual = cp["t_actual"]
        self.operating_mode = cp["operating_mode"]
        self.disturbances = copy.deepcopy(cp["disturbances"])
        self.operations = copy.deepcopy(cp["operations"])

        (
            self.r_a_V_liq, self.r_a_C_acid, self.r_a_C_salt, self.r_a_C_bic,
            self.r_a_T, self.r_a_h_espuma_m, self.r_a_conv, self.r_a_pH, self.r_a_co2_flujo_L_min,
        ) = cp["r_a"]
        (
            self.r_b_V_liq, self.r_b_C_acid, self.r_b_C_salt, self.r_b_C_bic,
            self.r_b_T, self.r_b_h_espuma_m, self.r_b_conv, self.r_b_pH, self.r_b_co2_flujo_L_min,
        ) = cp["r_b"]
        (
            self.co2_flujo_total_L_min, self.co2_total_kg, self.v101_condensado_L,
            self.e101_V_liq, self.e101_tasa_evap_kg_h, self.cr101_V_liq,
            self.cr101_tasa_cristales_kg_h, self.cr101_cristales_totales_kg, self.pinch_T_condensado,
        ) = cp["downstream"]
        self.evaluate_predictive_alarms(0.5)
        return True

    def predict_fast_forward(self, horizon_s=300.0):
        """
        Runs a +5 min (300 s) look-ahead simulation on a deep-copied virtual twin
        across active reactor trains to validate control decisions prior to commitment.
        """
        clone = copy.deepcopy(self)
        n_steps = int(horizon_s / 2.0)
        dt_pred = 2.0

        hist_conv = []
        hist_pH = []
        hist_T = []
        hist_foam = []
        hist_crystals = []

        for _ in range(n_steps):
            clone.step_dt(dt_pred, update_clock=False)
            active_convs = []
            active_phs = []
            active_temps = []
            active_foams = []
            if clone.train_a_active():
                active_convs.append(clone.r_a_conv)
                active_phs.append(clone.r_a_pH)
                active_temps.append(clone.r_a_T)
                active_foams.append(clone.r_a_h_espuma_m)
            if clone.train_b_active():
                active_convs.append(clone.r_b_conv)
                active_phs.append(clone.r_b_pH)
                active_temps.append(clone.r_b_T)
                active_foams.append(clone.r_b_h_espuma_m)

            hist_conv.append(min(active_convs) if active_convs else 0.0)
            hist_pH.append(min(active_phs) if active_phs else 7.0)
            hist_T.append(min(active_temps) if active_temps else 25.0)
            hist_foam.append(max(active_foams) if active_foams else 0.0)
            hist_crystals.append(clone.cr101_tasa_cristales_kg_h)

        mean_conv_pct = float(np.mean(hist_conv)) * 100.0
        final_pH = float(hist_pH[-1])
        final_T_C = float(hist_T[-1])
        max_foam_cm = float(np.max(hist_foam)) * 100.0
        mean_crystal_rate = float(np.mean(hist_crystals))

        if clone.current_alarm["level"] == "CRITICAL" and mean_crystal_rate < 1.0:
            diagnosis = (
                "⚠ DOWNSTREAM PRODUCTION HALTED: Liquor transfer or discharge valves (XV-101A/B, P-103, HV-103) "
                "are blocked. Restore transfer path before continuing."
            )
        elif mean_conv_pct < 85.0:
            diagnosis = (
                "⚠ LOW CONVERSION (< 85%): Unreacted acid breakthrough projected. Click Interlock I-101 "
                "to auto-balance NaHCO3 stoichiometry or increase RV-101A/B dosing."
            )
        elif final_pH < 6.0:
            diagnosis = (
                "⚠ ACIDIC EFFLUENT (pH < 6.0): Risk of acidic mother-liquor contamination in Crystallizer CR-101. "
                "Increase solid NaHCO3 feed (RV-101A/B) or click Interlock I-101."
            )
        elif final_pH > 8.5:
            diagnosis = (
                "⚠ EXCESS ALKALI (pH > 8.5): Over-dosing solid NaHCO3 increases raw-material cost and residual "
                "carbonate alkalinity. Trim RV-101A/B toward stoichiometric balance."
            )
        elif max_foam_cm > 50.0:
            diagnosis = (
                "⚠ FOAM OVERFLOW RISK: Projected foam approaches the 63.5 cm freeboard limit. Open selective "
                "ethanol antifoam valves FCV-101A / FCV-101B (Marangoni suppression)."
            )
        elif final_T_C < 19.5:
            diagnosis = (
                "⚠ ENDOTHERMIC SUBCOOLING (< 19.5 °C): Insufficient Pinch heat recovery into R-101A jacket. "
                "Verify E-101 LP Steam duty and open jacket control valve TV-101."
            )
        else:
            diagnosis = (
                "✓ OPTIMAL STEADY-STATE PROJECTION: 1,000 L CSTR trains maintain high acid conversion (> 95%), "
                "neutral pH specification, controlled CO2 foam freeboard, and steady salt crystallization."
            )

        return {
            "horizon_s": horizon_s,
            "mean_conv_pct": mean_conv_pct,
            "final_pH": final_pH,
            "final_T_C": final_T_C,
            "max_foam_cm": max_foam_cm,
            "crystal_rate_kg_h": mean_crystal_rate,
            "incremental_salt_kg": mean_crystal_rate * (horizon_s / 3600.0),
            "projected_alarm_level": clone.current_alarm["level"],
            "diagnosis": diagnosis,
        }

    # -------------------------------------------------------------------------
    # INDUSTRIAL FAULT SCENARIOS & DIRECT SCADA MITIGATION ACTIONS
    # -------------------------------------------------------------------------
    def inject_fault_scenario(self, scenario_key):
        """Injects canonical industrial process upsets to test TTF alarms and operator response."""
        aliases = {
            "ACID_SPIKE": "ACID_SPIKE",
            "SALTO_ACIDO": "ACID_SPIKE",
            "CLOGGED_FILTER": "CLOGGED_FILTER",
            "FILTRO_COLMATADO": "CLOGGED_FILTER",
            "PINCH_STEAM_LOSS": "PINCH_STEAM_LOSS",
            "FALLA_VAPOR_PINCH": "PINCH_STEAM_LOSS",
            "FOAM_SURGE": "FOAM_SURGE",
            "PICO_ESPUMA": "FOAM_SURGE",
            "WET_BICARBONATE": "WET_BICARBONATE",
            "BICARBONATO_HUMEDO": "WET_BICARBONATE",
        }
        key = aliases.get(scenario_key, scenario_key)

        if key == "ACID_SPIKE":
            self.disturbances["conc_ac_pv_a"] = 7.5
            self.disturbances["conc_ac_pv_b"] = 7.8
            self.r_a_C_acid = 0.28
            self.r_a_C_bic = 0.001
            self.r_a_conv = 0.66
            self.r_a_pH = 5.18
            self.r_b_C_acid = 0.095
            self.r_b_C_bic = 0.001
            self.r_b_conv = 0.66
            self.r_b_pH = 5.35
        elif key == "CLOGGED_FILTER":
            self.disturbances["filter_clogged"] = True
            self.operations["filter_purged"] = False
            self._filter_fault_t0 = self.t_actual
        elif key == "PINCH_STEAM_LOSS":
            self.disturbances["steam_e101_pct"] = 25.0
            self.pinch_T_condensado = 28.75
        elif key == "FOAM_SURGE":
            self.operations["fcv_101a_open"] = False
            self.operations["fcv_101b_open"] = False
            self.r_a_h_espuma_m = 0.52
            self.r_b_h_espuma_m = 0.55
        elif key == "WET_BICARBONATE":
            self.disturbances["purity_bic_pct"] = 82.0
            self.r_a_C_acid = 0.16
            self.r_a_C_bic = 0.002
            self.r_a_conv = 0.81
            self.r_a_pH = 5.65
            self.r_b_C_acid = 0.055
            self.r_b_C_bic = 0.002
            self.r_b_conv = 0.80
            self.r_b_pH = 5.75

        self.evaluate_predictive_alarms(0.5)

    def dose_ethanol_marangoni(self, reactor_tag):
        """Opens selective ethanol valve FCV-101A/B and triggers rapid Marangoni foam collapse."""
        self.operations["p_104_on"] = True
        if reactor_tag == "A":
            self.operations["fcv_101a_open"] = True
            self.r_a_h_espuma_m = max(0.02, self.r_a_h_espuma_m * 0.15)
        elif reactor_tag == "B":
            self.operations["fcv_101b_open"] = True
            self.r_b_h_espuma_m = max(0.02, self.r_b_h_espuma_m * 0.15)
        self.evaluate_predictive_alarms(0.5)

    def toggle_discharge_valve(self, reactor_tag):
        """Toggles automated bottom block valve XV-101A or XV-101B."""
        if reactor_tag == "A":
            self.operations["xv_101a"] = not self.operations["xv_101a"]
        elif reactor_tag == "B":
            self.operations["xv_101b"] = not self.operations["xv_101b"]
        self.evaluate_predictive_alarms(0.5)


# =============================================================================
# MODULE 3: MODERN DARK UI WIDGETS & +5 MIN PREDICTIVE SANDBOX MODAL
# =============================================================================

class CollapsibleSection(tk.Frame):
    """Sleek dark collapsible sidebar panel with unclipped left-aligned header."""

    def __init__(self, parent, title="Section", collapsed=False, **kwargs):
        super().__init__(parent, bg="#0f172a", **kwargs)
        self.collapsed = collapsed
        self.title = title

        self.btn_toggle = tk.Button(
            self,
            text=f"{'▶' if self.collapsed else '▼'}  {self.title}",
            command=self.toggle,
            font=("Segoe UI", 9, "bold"),
            bg="#1e293b",
            fg="#38bdf8",
            activebackground="#334155",
            activeforeground="#7dd3fc",
            relief="flat",
            bd=0,
            anchor="w",
            padx=8,
            pady=6,
            cursor="hand2",
        )
        self.btn_toggle.pack(fill="x", pady=(2, 1))

        self.content = tk.Frame(self, bg="#1e293b", padx=6, pady=6, highlightthickness=1, highlightbackground="#334155")
        if not self.collapsed:
            self.content.pack(fill="x", expand=True, pady=(0, 4))

    def toggle(self):
        if self.collapsed:
            self.content.pack(fill="x", expand=True, pady=(0, 4))
            self.btn_toggle.config(text=f"▼  {self.title}")
            self.collapsed = False
        else:
            self.content.pack_forget()
            self.btn_toggle.config(text=f"▶  {self.title}")
            self.collapsed = True


class ScrollableSidebarFrame(tk.Frame):
    """Smooth dark vertical scrollable sidebar container."""

    def __init__(self, container, *args, **kwargs):
        super().__init__(container, bg="#0f172a", *args, **kwargs)
        self.canvas = tk.Canvas(self, borderwidth=0, highlightthickness=0, bg="#0f172a")
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview, style="Dark.Vertical.TScrollbar")
        self.scrollable_window = tk.Frame(self.canvas, bg="#0f172a")

        self.scrollable_window.bind(
            "<Configure>",
            lambda _e: self.canvas.configure(scrollregion=self.canvas.bbox("all")),
        )

        self.canvas_window_id = self.canvas.create_window((0, 0), window=self.scrollable_window, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")

        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.bind("<Enter>", self._bind_wheel)
        self.canvas.bind("<Leave>", self._unbind_wheel)

    def _on_canvas_configure(self, event):
        self.canvas.itemconfig(self.canvas_window_id, width=event.width)

    def _bind_wheel(self, _event=None):
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)

    def _unbind_wheel(self, _event=None):
        self.canvas.unbind_all("<MouseWheel>")

    def _on_mousewheel(self, event):
        if self.canvas.winfo_exists():
            self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")


class PredictiveSandboxModal(tk.Toplevel):
    """
    +5 Minute (300 s) Look-Ahead Predictive Sandbox Modal:
    Displays projected conversion, effluent pH, reactor temperature, maximum foam height,
    and crystal output rate, allowing the operator to Revert to Checkpoint or Apply / Continue.
    """

    def __init__(self, parent, forecast_result, plant_engine, on_revert_callback=None):
        super().__init__(parent)
        self.parent = parent
        self.pred = forecast_result
        self.engine = plant_engine
        self.on_revert_callback = on_revert_callback

        self.title("Predictive Sandbox (+5 min Look-Ahead) — 1,000 L Continuous CSTR")
        self.geometry("740x490")
        self.minsize(660, 440)
        self.configure(bg="#0f172a")

        self.transient(parent)
        self.protocol("WM_DELETE_WINDOW", self._close_apply)
        try:
            self.grab_set()
        except Exception:
            pass
        self._build_ui()

    def _build_ui(self):
        header = tk.Frame(self, bg="#1e293b", padx=18, pady=12, highlightthickness=1, highlightbackground="#334155")
        header.pack(fill="x")

        tk.Label(
            header,
            text="⚡ PREDICTIVE SANDBOX FORECAST (+5 MINUTES / +300 s)",
            font=("Segoe UI", 11, "bold"),
            fg="#38bdf8",
            bg="#1e293b",
        ).pack(anchor="w")

        mode_label = {
            "PARALLEL": "Parallel (R-101A + R-101B)",
            "CAMPAIGN_A": "Campaign A (R-101A Jacketed)",
            "CAMPAIGN_B": "Campaign B (R-101B Adiabatic)",
        }.get(self.engine.operating_mode, self.engine.operating_mode)

        tk.Label(
            header,
            text=f"Fast-forward virtual clone projection across active 1,000 L CSTR train(s)  •  Mode: {mode_label}",
            font=("Segoe UI", 9),
            fg="#94a3b8",
            bg="#1e293b",
        ).pack(anchor="w", pady=(2, 0))

        f_kpis = tk.Frame(self, bg="#0f172a", padx=16, pady=12)
        f_kpis.pack(fill="x")

        p = self.pred
        kpis = [
            ("Projected Conversion (X)", f"{p['mean_conv_pct']:.1f} %", "#10b981" if p["mean_conv_pct"] >= 85.0 else "#ef4444"),
            ("Final Effluent pH", f"{p['final_pH']:.2f}", "#10b981" if (6.5 <= p["final_pH"] <= 8.2) else "#ef4444"),
            ("Projected Reactor Temp", f"{p['final_T_C']:.1f} °C", "#38bdf8" if p["final_T_C"] >= 20.0 else "#f59e0b"),
            ("Peak Foam Layer", f"{p['max_foam_cm']:.1f} cm", "#38bdf8" if p["max_foam_cm"] <= 45.0 else "#ef4444"),
            ("Salt Crystallization Rate", f"{p['crystal_rate_kg_h']:.1f} kg/h", "#c084fc"),
            ("5-Min Incremental Salt", f"+{p['incremental_salt_kg']:.2f} kg", "#c084fc"),
        ]

        for idx, (title, value, col) in enumerate(kpis):
            r, c = divmod(idx, 3)
            card = tk.Frame(f_kpis, bg="#1e293b", padx=12, pady=9, highlightthickness=1, highlightbackground="#334155")
            card.grid(row=r, column=c, padx=5, pady=5, sticky="nsew")
            f_kpis.grid_columnconfigure(c, weight=1)
            tk.Label(card, text=title.upper(), font=("Segoe UI", 8, "bold"), fg="#94a3b8", bg="#1e293b").pack(anchor="w")
            tk.Label(card, text=value, font=("Consolas", 13, "bold"), fg=col, bg="#1e293b").pack(anchor="w", pady=(3, 0))

        diag_border = "#10b981" if p["diagnosis"].startswith("✓") else "#f59e0b"
        f_diag = tk.Frame(self, bg="#1e293b", padx=16, pady=12, highlightthickness=1, highlightbackground=diag_border)
        f_diag.pack(fill="both", expand=True, padx=21, pady=(2, 10))

        tk.Label(
            f_diag,
            text="DIGITAL TWIN ENGINEERING DIAGNOSIS & RECOMMENDED ACTION:",
            font=("Segoe UI", 8, "bold"),
            fg="#38bdf8",
            bg="#1e293b",
        ).pack(anchor="w")

        tk.Label(
            f_diag,
            text=p["diagnosis"],
            font=("Segoe UI", 10, "bold"),
            fg="#f8fafc",
            bg="#1e293b",
            wraplength=665,
            justify="left",
            pady=8,
        ).pack(anchor="w")

        bbar = tk.Frame(self, bg="#1e293b", padx=18, pady=10, highlightthickness=1, highlightbackground="#334155")
        bbar.pack(fill="x", side="bottom")

        tk.Button(
            bbar,
            text="↺ Revert to Checkpoint",
            command=self._revert_and_close,
            font=("Segoe UI", 9, "bold"),
            bg="#dc2626",
            fg="#ffffff",
            activebackground="#b91c1c",
            activeforeground="#ffffff",
            relief="flat",
            padx=14,
            pady=6,
            cursor="hand2",
        ).pack(side="left")

        tk.Button(
            bbar,
            text="✓ Apply / Continue",
            command=self._close_apply,
            font=("Segoe UI", 9, "bold"),
            bg="#10b981",
            fg="#ffffff",
            activebackground="#059669",
            activeforeground="#ffffff",
            relief="flat",
            padx=18,
            pady=6,
            cursor="hand2",
        ).pack(side="right")

    def _revert_and_close(self):
        try:
            self.grab_release()
        except Exception:
            pass
        if self.on_revert_callback:
            self.on_revert_callback()
        self.destroy()

    def _close_apply(self):
        try:
            self.grab_release()
        except Exception:
            pass
        self.destroy()


# =============================================================================
# MODULE 4: HIGH-CONTRAST INTERACTIVE 2D SCADA / P&ID RENDERER
# =============================================================================

class SCADA2DRenderer:
    """
    ANSI/ISA-5.1, ISO 10628-2 & ISA-101 Interactive 2D SCADA Renderer (1920x1080 coordinate space):
    - Real directional animated flow dashes along all active liquid, gas, solids, and Pinch pipes.
    - Animated 3D-projected rotating impellers inside R-101A, R-101B, and CR-101 plus rising CO2 bubbles.
    - Complete P&ID tag alignment: R-101A/B, XV-101A/B, TI-102, FI-103, P-104, F-101, S-101, SC-101, ST-101.
    - Supports both clean ISA-101 On-Demand telemetry and full Show-All presentation mode with zero collisions.
    """

    @staticmethod
    def draw_plant_scada(app):
        if not hasattr(app, "ax_main") or app.ax_main is None:
            return

        ax = app.ax_main
        ax.clear()
        ax.set_facecolor("#0a0f1d")
        ax.set_xlim(0, 1920)
        ax.set_ylim(1080, 0)
        ax.axis("off")

        app.hitboxes.clear()
        m = app.engine
        ops = m.operations
        dist = m.disturbances
        phase = m.pipe_flow_phase
        alarm = m.current_alarm
        blink = getattr(app, "blink_phase", False)
        show_all = getattr(app, "show_all_telemetry", False)
        selected = getattr(app, "selected_indicator", None)

        alpha_A = 1.0 if m.train_a_active() else 0.24
        alpha_B = 1.0 if m.train_b_active() else 0.24

        # Subtle section header band on SCADA canvas (spaced cleanly left of alarm beacon)
        ax.plot([24, 1896], [48, 48], color="#1e293b", lw=1.0, zorder=1)
        for sx, stitle in [
            (195, "1. FEED & PRETREATMENT"),
            (705, "2. PARALLEL 1,000 L CSTR REACTION"),
            (1135, "3. CO2 HEADER & ISA-5.1 LOOPS"),
        ]:
            ax.text(sx, 27, stitle, ha="center", va="center", fontsize=7.2, fontweight="bold", color="#475569", zorder=2)

        # ---------------------------------------------------------------------
        # SYMBOLIC SCADA PRIMITIVES & HITBOX REGISTRATION
        # ---------------------------------------------------------------------
        def reg_hitbox(tag, cx, cy, r=24, data=None):
            app.hitboxes.append({"tag": tag, "cx": cx, "cy": cy, "r": r, "data": data})

        def pipe(xs, ys, col="#38bdf8", lw=2.3, active=True, alpha=1.0):
            """Draws process piping with live directional dash animation from start -> end."""
            ax.plot(xs, ys, color="#1e293b", lw=lw + 2.0, solid_capstyle="round", alpha=alpha, zorder=4)
            if active and alpha > 0.35:
                dash_offset = (-phase * 14.0) % 14.0
                ax.plot(
                    xs,
                    ys,
                    color=col,
                    lw=lw,
                    linestyle=(dash_offset, (8, 6)),
                    dash_capstyle="round",
                    alpha=alpha,
                    zorder=5,
                )
            else:
                ax.plot(xs, ys, color="#475569", lw=lw * 0.8, alpha=0.45 * alpha, zorder=5)

        def sig_line(xs, ys, alpha=1.0):
            """Draws subtle ISA-5.1 dashed electrical control signal lines."""
            ax.plot(xs, ys, color="#38bdf8", lw=1.0, ls=(0, (4, 4)), alpha=0.35 * alpha, zorder=3)

        def valve(cx, cy, label, is_open=True, is_mod=False, size=11, orientation="h", alpha=1.0, label_offset=None):
            col_body = "#10b981" if is_open else "#ef4444"
            edge_col = "#ffffff" if selected == label else ("#f8fafc" if is_open else "#fca5a5")
            dx, dy = (size, size * 0.65) if orientation == "h" else (size * 0.65, size)
            if orientation == "h":
                p1 = [(cx - dx, cy - dy), (cx, cy), (cx - dx, cy + dy)]
                p2 = [(cx + dx, cy - dy), (cx, cy), (cx + dx, cy + dy)]
            else:
                p1 = [(cx - dx, cy - dy), (cx, cy), (cx + dx, cy - dy)]
                p2 = [(cx - dx, cy + dy), (cx, cy), (cx + dx, cy + dy)]
            ax.add_patch(Polygon(p1, closed=True, facecolor=col_body, edgecolor=edge_col, lw=1.2, alpha=alpha, zorder=10))
            ax.add_patch(Polygon(p2, closed=True, facecolor=col_body, edgecolor=edge_col, lw=1.2, alpha=alpha, zorder=10))

            if is_mod:
                ax.plot([cx, cx], [cy, cy - size - 6], color="#38bdf8", lw=1.5, alpha=alpha, zorder=11)
                ax.add_patch(
                    Arc((cx, cy - size - 6), size * 1.35, size * 0.95, theta1=180, theta2=360, edgecolor="#38bdf8", lw=1.5, alpha=alpha, zorder=11)
                )

            if label_offset is not None:
                lx, ly = cx + label_offset[0], cy + label_offset[1]
            else:
                lx = cx
                ly = (cy - size - 18) if is_mod else (cy - size - 11 if orientation == "h" else cy - size - 10)

            ax.text(
                lx,
                ly,
                label,
                ha="center",
                va="center",
                fontsize=7.2,
                fontweight="bold",
                color="#f8fafc",
                alpha=alpha,
                zorder=13,
                bbox=dict(boxstyle="round,pad=0.16", facecolor="#1e293b", edgecolor="#475569", lw=0.8, alpha=0.92 * alpha),
            )
            reg_hitbox(label, cx, cy, r=max(20, size * 1.8))

        def xv_valve(cx, cy, label, is_open=True, act_side="right", size=11, alpha=1.0):
            """Draws automated on-off block valve (XV-101A/B) with square solenoid/pneumatic actuator box."""
            col_body = "#10b981" if is_open else "#ef4444"
            edge_col = "#ffffff" if selected == label else ("#f8fafc" if is_open else "#fca5a5")
            dx, dy = size * 0.68, size
            p1 = [(cx - dx, cy - dy), (cx, cy), (cx + dx, cy - dy)]
            p2 = [(cx - dx, cy + dy), (cx, cy), (cx + dx, cy + dy)]
            ax.add_patch(Polygon(p1, closed=True, facecolor=col_body, edgecolor=edge_col, lw=1.3, alpha=alpha, zorder=10))
            ax.add_patch(Polygon(p2, closed=True, facecolor=col_body, edgecolor=edge_col, lw=1.3, alpha=alpha, zorder=10))

            sgn = 1.0 if act_side == "right" else -1.0
            stem_x = cx + sgn * 14.0
            box_x = stem_x if sgn > 0 else stem_x - 14.0
            ax.plot([cx, stem_x], [cy, cy], color="#38bdf8", lw=1.6, alpha=alpha, zorder=11)
            ax.add_patch(
                Rectangle((box_x, cy - 7), 14, 14, facecolor="#0f172a", edgecolor="#38bdf8", lw=1.3, alpha=alpha, zorder=11)
            )
            ax.text(box_x + 7, cy, "X", ha="center", va="center", fontsize=6.5, fontweight="bold", color="#38bdf8", alpha=alpha, zorder=12)

            lbl_x = cx - sgn * 36.0
            ax.text(
                lbl_x,
                cy,
                label,
                ha="center",
                va="center",
                fontsize=7.2,
                fontweight="bold",
                color="#f8fafc",
                alpha=alpha,
                zorder=13,
                bbox=dict(boxstyle="round,pad=0.16", facecolor="#1e293b", edgecolor="#475569", lw=0.8, alpha=0.92 * alpha),
            )
            reg_hitbox(label, cx, cy, r=24)

        def rotary_valve(cx, cy, label, is_on=True, r=12, alpha=1.0):
            """Draws ISO 10628 gas-tight rotary solids feeder valve (RV-101A/B)."""
            col_rv = "#10b981" if is_on else "#ef4444"
            edge_c = "#ffffff" if selected == label else "#f8fafc"
            ax.add_patch(Circle((cx, cy), r, facecolor="#1e293b", edgecolor=col_rv, lw=2.0, alpha=alpha, zorder=10))
            rot = (m.t_actual * 2.8) if (is_on and getattr(app, "simulating", False) and alpha > 0.5) else 0.785
            for ang in (rot, rot + math.pi / 2.0):
                ax.plot(
                    [cx - (r - 2) * math.cos(ang), cx + (r - 2) * math.cos(ang)],
                    [cy - (r - 2) * math.sin(ang), cy + (r - 2) * math.sin(ang)],
                    color=col_rv,
                    lw=1.5,
                    alpha=alpha,
                    zorder=11,
                )
            ax.text(
                cx - 38,
                cy,
                label,
                ha="center",
                va="center",
                fontsize=7.1,
                fontweight="bold",
                color=edge_c,
                alpha=alpha,
                zorder=13,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="#1e293b", edgecolor="#475569", lw=0.8, alpha=0.92 * alpha),
            )
            reg_hitbox(label, cx, cy, r=22)

        def centrifugal_pump(cx, cy, label, is_on=True, r=15, alpha=1.0, label_pos="top"):
            col_p = "#10b981" if is_on else "#475569"
            edge_c = "#ffffff" if selected == label else "#f8fafc"
            ax.add_patch(Circle((cx, cy), r, facecolor=col_p, edgecolor=edge_c, lw=1.6, alpha=alpha, zorder=10))
            pts = [(cx - r * 0.25, cy - r * 0.62), (cx + r * 0.78, cy), (cx - r * 0.25, cy + r * 0.62)]
            ax.add_patch(Polygon(pts, closed=True, facecolor="#0a0f1d", edgecolor="#f8fafc", lw=1.1, alpha=alpha, zorder=11))
            ax.plot([cx - r * 0.75, cx + r * 0.75], [cy + r + 2, cy + r + 2], color="#94a3b8", lw=1.5, alpha=alpha, zorder=9)
            ly = (cy - r - 11) if label_pos == "top" else (cy + r + 13)
            ax.text(
                cx,
                ly,
                label,
                ha="center",
                va="center",
                fontsize=7.3,
                fontweight="bold",
                color="#38bdf8",
                alpha=alpha,
                zorder=12,
                bbox=dict(boxstyle="round,pad=0.16", facecolor="#1e293b", edgecolor="#475569", lw=0.8, alpha=0.92 * alpha),
            )
            reg_hitbox(label, cx, cy, r=24)

        def metering_pump(cx, cy, label, is_on=True, r=15, alpha=1.0):
            """Draws positive-displacement diaphragm metering pump (P-104), distinct from P-101..103."""
            col_p = "#0284c7" if is_on else "#475569"
            edge_c = "#ffffff" if selected == label else "#f8fafc"
            ax.add_patch(Circle((cx, cy), r, facecolor=col_p, edgecolor=edge_c, lw=1.7, alpha=alpha, zorder=10))
            # Curved diaphragm membrane + discharge triangle + top plunger stem
            t_d = np.linspace(-0.75, 0.75, 16)
            ax.plot(cx - 4 + 4.0 * (t_d ** 2), cy + r * 0.85 * t_d, color="#e0f2fe", lw=1.5, alpha=alpha, zorder=11)
            pts = [(cx + 1, cy - r * 0.48), (cx + r * 0.75, cy), (cx + 1, cy + r * 0.48)]
            ax.add_patch(Polygon(pts, closed=True, facecolor="#0a0f1d", edgecolor="#f8fafc", lw=1.0, alpha=alpha, zorder=11))
            ax.plot([cx, cx], [cy - r, cy - r - 7], color="#38bdf8", lw=1.6, alpha=alpha, zorder=11)
            ax.plot([cx - 6, cx + 6], [cy - r - 7, cy - r - 7], color="#38bdf8", lw=2.0, alpha=alpha, zorder=11)
            ax.text(
                cx,
                cy + r + 12,
                label,
                ha="center",
                va="center",
                fontsize=7.1,
                fontweight="bold",
                color="#38bdf8",
                alpha=alpha,
                zorder=12,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="#1e293b", edgecolor="#475569", lw=0.8, alpha=0.92 * alpha),
            )
            ax.text(cx, cy + r + 27, "METERING", ha="center", va="center", fontsize=5.9, fontweight="bold", color="#64748b", alpha=alpha, zorder=12)
            reg_hitbox(label, cx, cy, r=24)

        def isa_instrument(cx, cy, fn_letters, loop_num, val_str="", color="#38bdf8", badge_offset=(0, 38), alpha=1.0, badge_fsize=7.1):
            """Draws ANSI/ISA-5.1 control-room instrument bubble (R=22) with central horizontal bar."""
            inst_tag = f"{fn_letters}-{loop_num}"
            reg_hitbox(inst_tag, cx, cy, r=26)

            is_sel = selected == inst_tag
            edge_c = "#ffffff" if is_sel else color
            lw_circ = 2.8 if is_sel else 1.8

            R = 22.0
            ax.add_patch(Circle((cx, cy), R, facecolor="#1e293b", edgecolor=edge_c, lw=lw_circ, alpha=alpha, zorder=14))
            ax.plot([cx - R + 2, cx + R - 2], [cy, cy], color=edge_c, lw=1.1, alpha=alpha, zorder=15)
            ax.text(cx, cy - 8.5, fn_letters, ha="center", va="center", fontsize=7.2, fontweight="bold", color="#ffffff", alpha=alpha, zorder=16)
            ax.text(cx, cy + 9.0, loop_num, ha="center", va="center", fontsize=7.0, fontweight="bold", color=color, alpha=alpha, zorder=16)

            if val_str and (is_sel or show_all):
                bx = cx + badge_offset[0]
                by = cy + badge_offset[1]
                ax.text(
                    bx,
                    by,
                    val_str,
                    ha="center",
                    va="center",
                    fontsize=badge_fsize,
                    fontweight="bold",
                    color=color,
                    alpha=alpha,
                    zorder=34,
                    bbox=dict(
                        boxstyle="round,pad=0.20",
                        facecolor="#0f172a",
                        edgecolor="#ffffff" if is_sel else color,
                        lw=1.3 if is_sel else 1.0,
                        alpha=0.96 * alpha,
                    ),
                )

        def badge(cx, cy, val_str, color="#38bdf8", bg="#0f172a", alpha=1.0, fsize=7.4, owner_tag=None):
            """Renders compact telemetry pill (always visible if owner_tag is None, or in Show-All / Selected mode)."""
            is_sel = owner_tag is not None and selected == owner_tag
            if owner_tag is not None and not (is_sel or show_all):
                return
            z = 34 if is_sel else 16
            edge = "#ffffff" if is_sel else color
            ax.text(
                cx,
                cy,
                val_str,
                ha="center",
                va="center",
                fontsize=fsize,
                fontweight="bold",
                color=color,
                alpha=alpha,
                zorder=z,
                bbox=dict(boxstyle="round,pad=0.20", facecolor=bg, edgecolor=edge, lw=1.1, alpha=0.95 * alpha),
            )

        def draw_spinning_impeller(cx, y_shaft_top, y_imp, max_half_w, blade_col, theta, active=True, alpha=1.0):
            """Draws agitator shaft and 3D-projected rotating Rushton / axial turbine blades."""
            ax.plot([cx, cx], [y_shaft_top, y_imp], color="#e2e8f0", lw=2.1, alpha=alpha, zorder=11)
            if active and alpha > 0.5:
                w1 = max_half_w * math.cos(theta)
                w2 = max_half_w * math.sin(theta)
                # Orthogonal secondary blade pair behind shaft
                ax.plot([cx - w2, cx + w2], [y_imp, y_imp], color="#94a3b8", lw=2.2, alpha=0.65 * alpha, zorder=11)
                # Primary Rushton blade pair + vertical tip paddles
                ax.plot([cx - w1, cx + w1], [y_imp, y_imp], color=blade_col, lw=3.2, alpha=alpha, zorder=12)
                tip_w = max(2.5, 6.0 * abs(math.cos(theta)))
                for sign_x in (-1.0, 1.0):
                    px = cx + sign_x * w1 - tip_w / 2.0
                    ax.add_patch(
                        Rectangle((px, y_imp - 5.5), tip_w, 11.0, facecolor=blade_col, edgecolor="#f8fafc", lw=0.7, alpha=alpha, zorder=12)
                    )
                # Subtle radial flow vortex wake
                wake_dx = 8.0 * math.sin(theta * 2.0)
                ax.plot([cx - max_half_w * 0.75 + wake_dx, cx + max_half_w * 0.75 + wake_dx], [y_imp + 10, y_imp + 10],
                        color="#e2e8f0", lw=0.9, ls=":", alpha=0.45 * alpha, zorder=8)
            else:
                ax.plot([cx - max_half_w, cx + max_half_w], [y_imp, y_imp], color="#64748b", lw=2.8, alpha=alpha, zorder=12)

        def draw_rising_bubbles(cx, R_ves, liq_y, y_bot, foam_y, has_foam, co2_rate, tint_col, seed_shift, alpha=1.0):
            """Animates rising CO2 gas bubbles upward through bulk liquid and headspace foam."""
            if co2_rate <= 5.0 or alpha <= 0.45:
                return
            liq_span = max(22.0, (y_bot - 14.0) - (liq_y + 8.0))
            speed = 26.0 + min(42.0, co2_rate * 0.04)
            x_offsets = [-46, -27, -11, 9, 25, 43, -19, 17]
            for idx, x_off in enumerate(x_offsets):
                bx = cx + x_off + 3.0 * math.sin(m.t_actual * 2.2 + idx + seed_shift)
                prog = (idx * 23.0 + seed_shift * 11.0 + m.t_actual * speed) % liq_span
                by = (y_bot - 14.0) - prog
                r_bub = 2.0 + (idx % 3) * 0.65
                ax.add_patch(
                    Circle((bx, by), r_bub, facecolor="#f8fafc", edgecolor=tint_col, lw=0.6, alpha=0.68 * alpha, zorder=8)
                )
            if has_foam and (liq_y - foam_y) > 6.0:
                foam_span = max(8.0, liq_y - foam_y - 4.0)
                for idx in range(5):
                    bx = cx - R_ves + 18 + ((idx * 25 + int(seed_shift * 7)) % int(2 * R_ves - 36))
                    prog_f = (idx * 11.0 + m.t_actual * (speed * 0.55)) % foam_span
                    by = (liq_y - 2.0) - prog_f
                    ax.add_patch(
                        Circle((bx, by), 2.6, facecolor="#ffffff", edgecolor=tint_col, lw=0.7, alpha=0.82 * alpha, zorder=8)
                    )

        def get_thermal_color(temp_C):
            norm = np.clip((temp_C - 18.0) / (32.0 - 18.0), 0.0, 1.0)
            return plt.cm.coolwarm(norm)

        # ---------------------------------------------------------------------
        # 0. TOP-RIGHT ISA-101 PREDICTIVE TTF ALARM BEACON & DETAIL DRAWER
        # ---------------------------------------------------------------------
        bal_x, bal_y, bal_w, bal_h = 1400, 8, 496, 34
        if alarm["level"] == "CRITICAL":
            bg_banner = "#dc2626" if blink else "#7f1d1d"
            edge_banner = "#ffffff"
            fg_banner = "#ffffff"
            lw_b = 2.2
            ttf_txt = f" • TTF {alarm['ttf_s']}s" if alarm.get("ttf_s") is not None else ""
            txt_beacon = f"▲ CRITICAL ALARM [{alarm['unit']}]{ttf_txt} (Click)"
        elif alarm["level"] == "WARNING":
            bg_banner = "#b45309"
            edge_banner = "#f59e0b"
            fg_banner = "#fef3c7"
            lw_b = 1.8
            ttf_txt = f" • TTF {alarm['ttf_s']}s" if alarm.get("ttf_s") is not None else ""
            txt_beacon = f"⚠ PREVENTIVE WARNING [{alarm['unit']}]{ttf_txt} (Click)"
        else:
            bg_banner = "#064e3b"
            edge_banner = "#10b981"
            fg_banner = "#ecfdf5"
            lw_b = 1.2
            txt_beacon = "● SYSTEM NORMAL — NO ACTIVE ALARMS (Click)"

        ax.add_patch(FancyBboxPatch((bal_x, bal_y), bal_w, bal_h, boxstyle="round,pad=3", facecolor=bg_banner, edgecolor=edge_banner, lw=lw_b, zorder=30))
        ax.text(bal_x + bal_w / 2, bal_y + bal_h / 2, txt_beacon, ha="center", va="center", fontsize=7.4, fontweight="bold", color=fg_banner, zorder=31)
        reg_hitbox("ALARM-BEACON", bal_x + bal_w / 2, bal_y + bal_h / 2, r=95)

        if getattr(app, "show_alarm_detail", False):
            cd_x, cd_y, cd_w, cd_h = 1090, 52, 806, 96
            ax.add_patch(FancyBboxPatch((cd_x, cd_y), cd_w, cd_h, boxstyle="round,pad=4", facecolor="#0f172a", edgecolor=edge_banner, lw=2.2, zorder=42))
            wrapped_msg = textwrap.fill(alarm.get("message", ""), width=64)
            wrapped_act = textwrap.fill(alarm.get("action", "") or "No corrective operator action required.", width=68)
            ax.text(cd_x + 16, cd_y + 26, wrapped_msg, ha="left", va="center", fontsize=7.6, fontweight="bold", color="#f8fafc", zorder=43)
            ax.text(cd_x + 16, cd_y + 68, wrapped_act, ha="left", va="center", fontsize=7.4, color="#38bdf8", zorder=43)
            ax.text(cd_x + cd_w - 12, cd_y + cd_h - 11, "[Click to dismiss]", ha="right", va="center", fontsize=6.8, color="#94a3b8", style="italic", zorder=43)

        # ---------------------------------------------------------------------
        # 1. SECTION 1: RAW MATERIAL STORAGE, PRETREATMENT & METERING SKIDS
        # ---------------------------------------------------------------------
        # A. TK-103 Antifoam Tank (Ethanol), Diaphragm Metering Pump P-104, PCV-101 & Selective FCV-101A / FCV-101B
        ax.add_patch(FancyBboxPatch((78, 102), 82, 88, boxstyle="round,pad=4", facecolor="#1e293b", edgecolor="#0284c7", lw=1.6, zorder=5))
        ax.text(119, 127, "TK-103", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#38bdf8", zorder=6)
        badge(119, 158, "ETHANOL", color="#38bdf8", fsize=6.8)
        reg_hitbox("TK-103", 119, 146, r=38)

        pipe([160, 210], [150, 150], col="#38bdf8", active=ops["p_104_on"])
        metering_pump(225, 150, "P-104", ops["p_104_on"], r=15)

        # Back-pressure recycle loop through PCV-101 (ample breathing room above TK-103 & P-104)
        pipe([272, 272, 119, 119], [150, 72, 72, 102], col="#0284c7", active=ops["p_104_on"] and ops["pcv_101_on"])
        valve(198, 72, "PCV-101", ops["pcv_101_on"], False, size=10, orientation="h", label_offset=(0, 19))

        # Ethanol dosing header to FCV-101A (X=380) and FCV-101B (X=505 -> 125 px separation >= 75 px)
        pipe([240, 342], [150, 150], col="#38bdf8", active=ops["p_104_on"])

        # Branch A: FCV-101A -> R-101A Dome
        pipe([342, 342, 380], [150, 188, 188], col="#38bdf8", active=ops["p_104_on"], alpha=alpha_A)
        valve(380, 188, "FCV-101A", ops["fcv_101a_open"], is_mod=True, size=11, orientation="h", alpha=alpha_A)
        pipe([380, 700, 700], [188, 188, 376], col="#38bdf8", active=ops["p_104_on"] and ops["fcv_101a_open"], alpha=alpha_A)

        # Branch B: FCV-101B -> R-101B Dome
        pipe([342, 505], [150, 150], col="#38bdf8", active=ops["p_104_on"], alpha=alpha_B)
        valve(505, 150, "FCV-101B", ops["fcv_101b_open"], is_mod=True, size=11, orientation="h", alpha=alpha_B)
        pipe([505, 1080, 1080], [150, 150, 376], col="#38bdf8", active=ops["p_104_on"] and ops["fcv_101b_open"], alpha=alpha_B)

        # B. TK-101 Acetic Acid Feed Tank (5.0% w/v) & Centrifugal Pump P-101 (Train A)
        ax.add_patch(FancyBboxPatch((92, 375), 84, 106, boxstyle="round,pad=4", facecolor="#1e293b", edgecolor="#d97706", lw=1.6, alpha=alpha_A, zorder=5))
        ax.text(134, 404, "TK-101", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#f59e0b", alpha=alpha_A, zorder=6)
        ax.text(134, 424, "CH3COOH", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#cbd5e1", alpha=alpha_A, zorder=6)
        badge(134, 452, f"{dist['conc_ac_pv_a']:.1f}% w/v", color="#f59e0b", alpha=alpha_A, owner_tag="TK-101")
        reg_hitbox("TK-101", 134, 428, r=42)

        pipe([176, 225], [435, 435], col="#d97706", active=ops["p_101_on"], alpha=alpha_A)
        centrifugal_pump(240, 435, "P-101", ops["p_101_on"], alpha=alpha_A)
        badge(240, 468, f"{dist['F_in_a_L_min']:.0f} L/min", color="#f59e0b", alpha=alpha_A, owner_tag="P-101")
        pipe([255, 590], [435, 435], col="#d97706", active=ops["p_101_on"], alpha=alpha_A)

        # C. TK-102 Citric Acid Feed Tank (5.5% w/v), P-102, Fine Mesh Filter F-101 & Purge HV-102 (Train B)
        ax.add_patch(FancyBboxPatch((92, 595), 84, 106, boxstyle="round,pad=4", facecolor="#1e293b", edgecolor="#059669", lw=1.6, alpha=alpha_B, zorder=5))
        ax.text(134, 624, "TK-102", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#10b981", alpha=alpha_B, zorder=6)
        ax.text(134, 644, "C6H8O7 (1:3)", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#cbd5e1", alpha=alpha_B, zorder=6)
        badge(134, 672, f"{dist['conc_ac_pv_b']:.1f}% w/v", color="#10b981", alpha=alpha_B, owner_tag="TK-102")
        reg_hitbox("TK-102", 134, 648, r=42)

        pipe([176, 217], [652, 652], col="#059669", active=ops["p_102_on"], alpha=alpha_B)
        centrifugal_pump(232, 652, "P-102", ops["p_102_on"], alpha=alpha_B)
        badge(232, 685, f"{dist['F_in_b_L_min']:.0f} L/min", color="#10b981", alpha=alpha_B, owner_tag="P-102")
        pipe([247, 308], [652, 652], col="#059669", active=ops["p_102_on"], alpha=alpha_B)

        # Inline Diamond/Mesh Filter F-101 (highlighted when clogged)
        filter_clean = ops.get("filter_purged", True) and not dist.get("filter_clogged", False)
        f_col = "#10b981" if filter_clean else ("#dc2626" if blink else "#7f1d1d")
        f_edge = "#ffffff" if selected == "F-101" else "#f8fafc"
        lw_filter = 1.6 if filter_clean else 2.6
        if alarm["unit"] == "F-101":
            f_edge = "#f59e0b" if alarm["level"] == "WARNING" else ("#dc2626" if blink else "#ffffff")
            lw_filter = 3.4

        f_pts = [(308, 652), (326, 634), (344, 652), (326, 670)]
        ax.add_patch(Polygon(f_pts, closed=True, facecolor=f_col, edgecolor=f_edge, lw=lw_filter, alpha=alpha_B, zorder=7))
        ax.plot([326, 326], [636, 668], color="#0a0f1d", lw=1.4, ls="--", alpha=alpha_B, zorder=8)
        ax.text(
            326,
            620,
            "F-101",
            ha="center",
            va="center",
            fontsize=7.2,
            fontweight="bold",
            color="#38bdf8",
            alpha=alpha_B,
            zorder=9,
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#1e293b", edgecolor="#475569", lw=0.8, alpha=0.92 * alpha_B),
        )
        reg_hitbox("F-101", 326, 652, r=22)

        pipe([326, 326], [670, 722], col="#059669", active=not filter_clean, alpha=alpha_B)
        valve(326, 704, "HV-102", not filter_clean, False, size=9, orientation="v", alpha=alpha_B, label_offset=(36, 0))
        # Clarified citric feed routed cleanly into R-101B side wall (Y=585)
        pipe([344, 922, 922, 970], [652, 652, 585, 585], col="#059669", active=ops["p_102_on"] and filter_clean, alpha=alpha_B)

        # D. S-101 NaHCO3 Silo, Motor-Driven Screw Feeder SC-101 & Gas-Tight Rotary Valves RV-101A / RV-101B
        silo_pts = [(92, 785), (192, 785), (192, 848), (156, 892), (128, 892), (92, 848)]
        ax.add_patch(Polygon(silo_pts, closed=True, facecolor="#1e293b", edgecolor="#94a3b8", lw=1.6, zorder=5))
        ax.text(142, 808, "S-101", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#f8fafc", zorder=6)
        ax.text(142, 827, "NaHCO3 (s)", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#cbd5e1", zorder=6)
        badge(142, 854, f"{dist['purity_bic_pct']:.0f}% Purity", color="#94a3b8", owner_tag="S-101")
        reg_hitbox("S-101", 142, 835, r=45)

        # Screw Feeder SC-101 with circular ISO 10628 drive motor (M)
        ax.add_patch(Circle((104, 904), 11, facecolor="#334155", edgecolor="#f8fafc", lw=1.4, zorder=7))
        ax.text(104, 904, "M", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#ffffff", zorder=8)
        ax.plot([115, 126], [904, 904], color="#94a3b8", lw=2.0, zorder=6)
        ax.add_patch(Rectangle((126, 893), 168, 22, facecolor="#334155", edgecolor="#94a3b8", lw=1.4, zorder=6))
        auger_xs = np.linspace(132, 288, 17)
        auger_ys = [904 + (7 if i % 2 == 1 else -7) for i in range(len(auger_xs))]
        auger_ys[0] = auger_ys[-1] = 904
        ax.plot(auger_xs, auger_ys, color="#38bdf8", lw=1.3, zorder=7)
        ax.text(
            210,
            931,
            "SC-101: SCREW FEEDER",
            ha="center",
            va="center",
            fontsize=7.2,
            fontweight="bold",
            color="#38bdf8",
            zorder=8,
            bbox=dict(boxstyle="round,pad=0.16", facecolor="#1e293b", edgecolor="#475569", lw=0.8),
        )
        reg_hitbox("SC-101", 210, 904, r=36)

        solids_active = (ops["rv_101a_on"] and m.train_a_active()) or (ops["rv_101b_on"] and m.train_b_active())
        pipe([294, 435, 435, 620], [904, 904, 232, 232], col="#94a3b8", lw=2.5, active=solids_active)

        # Solids Branch A -> RV-101A -> R-101A
        pipe([620, 620], [232, 376], col="#94a3b8", active=ops["rv_101a_on"], alpha=alpha_A)
        rotary_valve(620, 272, "RV-101A", ops["rv_101a_on"], alpha=alpha_A)
        badge(510, 272, f"{dist['m_dot_bic_a_kg_min']:.2f} kg/m", color="#94a3b8", alpha=alpha_A, fsize=6.9, owner_tag="RV-101A")

        # Solids Branch B -> RV-101B -> R-101B
        pipe([620, 1000, 1000], [232, 232, 376], col="#94a3b8", active=ops["rv_101b_on"], alpha=alpha_B)
        rotary_valve(1000, 272, "RV-101B", ops["rv_101b_on"], alpha=alpha_B)
        badge(890, 272, f"{dist['m_dot_bic_b_kg_min']:.2f} kg/m", color="#94a3b8", alpha=alpha_B, fsize=6.9, owner_tag="RV-101B")

        # ---------------------------------------------------------------------
        # 2. SECTION 2: PARALLEL 1,000 L ASME CSTR REACTORS (R-101A & R-101B)
        # ---------------------------------------------------------------------
        cx_a, cy_a = 660, 510
        cx_b, cy_b = 1040, 510
        W_react = 140.0
        H_react = 230.0
        H_dish = 28.0
        R_react = W_react / 2.0
        y_top_cil = cy_a - H_react / 2.0   # 395
        y_bot_cil = cy_a + H_react / 2.0   # 625
        t_arc = np.linspace(0, np.pi, 32)

        h_liq_a_cm = (m.r_a_V_liq / (m.geom.A_trans * 1000.0)) * 100.0
        h_esp_a_cm = m.r_a_h_espuma_m * 100.0
        h_tot_a_cm = h_liq_a_cm + h_esp_a_cm

        h_liq_b_cm = (m.r_b_V_liq / (m.geom.A_trans * 1000.0)) * 100.0
        h_esp_b_cm = m.r_b_h_espuma_m * 100.0
        h_tot_b_cm = h_liq_b_cm + h_esp_b_cm

        # --- R-101A (1,000 L JACKETED CSTR — TRAIN A) ---
        border_a = "#38bdf8"
        lw_react_a = 2.2
        if alarm["unit"] == "R-101A":
            if alarm["level"] == "CRITICAL":
                border_a = "#dc2626" if blink else "#ffffff"
                lw_react_a = 3.6
            elif alarm["level"] == "WARNING":
                border_a = "#f59e0b"
                lw_react_a = 3.0
        elif selected == "R-101A":
            border_a = "#ffffff"
            lw_react_a = 3.2

        ax.text(
            cx_a,
            314,
            "R-101A (1,000 L Jacketed)",
            ha="center",
            va="center",
            fontsize=8.6,
            fontweight="bold",
            color=border_a,
            alpha=alpha_A,
            zorder=9,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#0f172a", edgecolor=border_a, lw=lw_react_a, alpha=0.95 * alpha_A),
        )

        # Agitator drive motor M & rotating Rushton turbine (42 RPM = 4.40 rad/s)
        ax.add_patch(Circle((cx_a, 348), 12, facecolor="#0284c7", edgecolor="#f8fafc", lw=1.5, alpha=alpha_A, zorder=12))
        ax.text(cx_a, 348, "M", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#ffffff", alpha=alpha_A, zorder=13)
        theta_a = m.t_actual * 4.40 if getattr(app, "simulating", False) else 0.0
        draw_spinning_impeller(cx_a, 360, y_bot_cil - 26, 26.0, "#38bdf8", theta_a, active=m.train_a_active(), alpha=alpha_A)

        # SS-316L Thermal Jacket around R-101A
        col_jacket = "#f97316" if ops["tv_101_open"] else "#334155"
        j_w = W_react + 26.0  # 166 -> half = 83 -> left nozzle at X = 577
        j_pts = [
            (cx_a - j_w / 2, y_top_cil + 48), (cx_a - j_w / 2, y_bot_cil),
            (cx_a, y_bot_cil + H_dish + 8),
            (cx_a + j_w / 2, y_bot_cil), (cx_a + j_w / 2, y_top_cil + 48),
            (cx_a + W_react / 2 + 2, y_top_cil + 48), (cx_a + W_react / 2 + 2, y_bot_cil),
            (cx_a, y_bot_cil + H_dish + 2),
            (cx_a - W_react / 2 - 2, y_bot_cil), (cx_a - W_react / 2 - 2, y_top_cil + 48),
        ]
        ax.add_patch(Polygon(j_pts, closed=True, facecolor=col_jacket, edgecolor="#d97706", lw=1.4, alpha=0.85 * alpha_A, zorder=4))

        # Dynamic liquid inventory & headspace foam in R-101A
        frac_h_a = np.clip(h_liq_a_cm / 160.0, 0.15, 0.95)
        liq_y_a = y_bot_cil - frac_h_a * H_react
        liq_pts_a = [
            (cx_a - R_react, liq_y_a), (cx_a + R_react, liq_y_a),
            (cx_a + R_react, y_bot_cil), (cx_a, y_bot_cil + H_dish),
            (cx_a - R_react, y_bot_cil),
        ]
        ax.add_patch(Polygon(liq_pts_a, closed=True, facecolor=get_thermal_color(m.r_a_T), edgecolor="none", alpha=0.88 * alpha_A, zorder=6))

        h_esp_px_a = (h_esp_a_cm / 160.0) * H_react
        foam_y_a = max(y_top_cil + 8, liq_y_a - h_esp_px_a)
        if h_esp_px_a > 3.0 and alpha_A > 0.5:
            foam_pts_a = [(cx_a - R_react, liq_y_a), (cx_a + R_react, liq_y_a), (cx_a + R_react, foam_y_a), (cx_a - R_react, foam_y_a)]
            ax.add_patch(Polygon(foam_pts_a, closed=True, facecolor="#e0f2fe", edgecolor="#38bdf8", lw=1.2, ls="--", alpha=0.72 * alpha_A, zorder=7))
        draw_rising_bubbles(cx_a, R_react, liq_y_a, y_bot_cil, foam_y_a, h_esp_px_a > 3.0, m.r_a_co2_flujo_L_min, "#38bdf8", 0.0, alpha=alpha_A)

        if selected == "R-101A" or show_all:
            ax.text(
                cx_a,
                536,
                f"X: {m.r_a_conv*100:.1f}% | pH: {m.r_a_pH:.2f}\nT: {m.r_a_T:.1f}°C | {m.r_a_V_liq:.0f} L\nCO2: {m.r_a_co2_flujo_L_min:.0f} L/m",
                ha="center",
                va="center",
                fontsize=6.5,
                fontweight="bold",
                color="#f8fafc",
                alpha=alpha_A,
                zorder=35,
                bbox=dict(
                    boxstyle="round,pad=0.20",
                    facecolor="#0f172a",
                    edgecolor="#ffffff" if selected == "R-101A" else "#38bdf8",
                    lw=1.3 if selected == "R-101A" else 1.0,
                    alpha=0.96 * alpha_A,
                ),
            )

        ax.plot([cx_a - R_react, cx_a - R_react], [y_top_cil, y_bot_cil], color=border_a, lw=lw_react_a, alpha=alpha_A, zorder=9)
        ax.plot([cx_a + R_react, cx_a + R_react], [y_top_cil, y_bot_cil], color=border_a, lw=lw_react_a, alpha=alpha_A, zorder=9)
        ax.plot(cx_a - R_react * np.cos(t_arc), y_top_cil - H_dish * np.sin(t_arc), color=border_a, lw=lw_react_a, alpha=alpha_A, zorder=9)
        ax.plot(cx_a - R_react * np.cos(t_arc), y_bot_cil + H_dish * np.sin(t_arc), color=border_a, lw=lw_react_a, alpha=alpha_A, zorder=9)
        reg_hitbox("R-101A", cx_a, cy_a, r=70)

        # Pinch Jacket Control Valve TV-101 on R-101A lower-left jacket inlet
        valve(514, cy_a + 60, "TV-101", ops["tv_101_open"], is_mod=True, size=11, orientation="h", alpha=alpha_A)
        badge(514, cy_a + 88, f"PINCH: {m.pinch_T_condensado:.0f} °C", color="#f97316", alpha=alpha_A, fsize=7.0, owner_tag="TV-101")

        # --- R-101B (1,000 L ADIABATIC EPS CSTR — TRAIN B) ---
        border_b = "#ea580c"
        lw_react_b = 2.2
        if alarm["unit"] == "R-101B":
            if alarm["level"] == "CRITICAL":
                border_b = "#dc2626" if blink else "#ffffff"
                lw_react_b = 3.6
            elif alarm["level"] == "WARNING":
                border_b = "#f59e0b"
                lw_react_b = 3.0
        elif selected == "R-101B":
            border_b = "#ffffff"
            lw_react_b = 3.2

        ax.text(
            cx_b,
            314,
            "R-101B (1,000 L Adiabatic)",
            ha="center",
            va="center",
            fontsize=8.6,
            fontweight="bold",
            color=border_b,
            alpha=alpha_B,
            zorder=9,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#0f172a", edgecolor=border_b, lw=lw_react_b, alpha=0.95 * alpha_B),
        )

        ax.add_patch(Circle((cx_b, 348), 12, facecolor="#ea580c", edgecolor="#f8fafc", lw=1.5, alpha=alpha_B, zorder=12))
        ax.text(cx_b, 348, "M", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#ffffff", alpha=alpha_B, zorder=13)
        theta_b = (m.t_actual * 4.40 + 1.15) if getattr(app, "simulating", False) else 0.35
        draw_spinning_impeller(cx_b, 360, y_bot_cil - 26, 26.0, "#ea580c", theta_b, active=m.train_b_active(), alpha=alpha_B)

        # EPS Adiabatic Thermal Insulation Shell (k = 0.033 W/m·K)
        eps_w = W_react + 28.0
        eps_pts = [
            (cx_b - eps_w / 2, y_top_cil), (cx_b - eps_w / 2, y_bot_cil + H_dish + 8),
            (cx_b + eps_w / 2, y_bot_cil + H_dish + 8), (cx_b + eps_w / 2, y_top_cil),
            (cx_b + W_react / 2, y_top_cil), (cx_b + W_react / 2, y_bot_cil + 4),
            (cx_b, y_bot_cil + H_dish + 2),
            (cx_b - W_react / 2, y_bot_cil + 4), (cx_b - W_react / 2, y_top_cil),
        ]
        ax.add_patch(Polygon(eps_pts, closed=True, facecolor="#1e293b", edgecolor="#64748b", lw=1.4, hatch="//", alpha=0.85 * alpha_B, zorder=4))

        frac_h_b = np.clip(h_liq_b_cm / 160.0, 0.15, 0.95)
        liq_y_b = y_bot_cil - frac_h_b * H_react
        liq_pts_b = [
            (cx_b - R_react, liq_y_b), (cx_b + R_react, liq_y_b),
            (cx_b + R_react, y_bot_cil), (cx_b, y_bot_cil + H_dish),
            (cx_b - R_react, y_bot_cil),
        ]
        ax.add_patch(Polygon(liq_pts_b, closed=True, facecolor=get_thermal_color(m.r_b_T), edgecolor="none", alpha=0.88 * alpha_B, zorder=6))

        h_esp_px_b = (h_esp_b_cm / 160.0) * H_react
        foam_y_b = max(y_top_cil + 8, liq_y_b - h_esp_px_b)
        if h_esp_px_b > 3.0 and alpha_B > 0.5:
            foam_pts_b = [(cx_b - R_react, liq_y_b), (cx_b + R_react, liq_y_b), (cx_b + R_react, foam_y_b), (cx_b - R_react, foam_y_b)]
            ax.add_patch(Polygon(foam_pts_b, closed=True, facecolor="#ffedd5", edgecolor="#ea580c", lw=1.2, ls="--", alpha=0.72 * alpha_B, zorder=7))
        draw_rising_bubbles(cx_b, R_react, liq_y_b, y_bot_cil, foam_y_b, h_esp_px_b > 3.0, m.r_b_co2_flujo_L_min, "#ea580c", 1.7, alpha=alpha_B)

        if selected == "R-101B" or show_all:
            ax.text(
                cx_b,
                536,
                f"X: {m.r_b_conv*100:.1f}% | pH: {m.r_b_pH:.2f}\nT: {m.r_b_T:.1f}°C | {m.r_b_V_liq:.0f} L\nCO2: {m.r_b_co2_flujo_L_min:.0f} L/m",
                ha="center",
                va="center",
                fontsize=6.5,
                fontweight="bold",
                color="#f8fafc",
                alpha=alpha_B,
                zorder=35,
                bbox=dict(
                    boxstyle="round,pad=0.20",
                    facecolor="#0f172a",
                    edgecolor="#ffffff" if selected == "R-101B" else "#ea580c",
                    lw=1.3 if selected == "R-101B" else 1.0,
                    alpha=0.96 * alpha_B,
                ),
            )

        ax.plot([cx_b - R_react, cx_b - R_react], [y_top_cil, y_bot_cil], color=border_b, lw=lw_react_b, alpha=alpha_B, zorder=9)
        ax.plot([cx_b + R_react, cx_b + R_react], [y_top_cil, y_bot_cil], color=border_b, lw=lw_react_b, alpha=alpha_B, zorder=9)
        ax.plot(cx_b - R_react * np.cos(t_arc), y_top_cil - H_dish * np.sin(t_arc), color=border_b, lw=lw_react_b, alpha=alpha_B, zorder=9)
        ax.plot(cx_b - R_react * np.cos(t_arc), y_bot_cil + H_dish * np.sin(t_arc), color=border_b, lw=lw_react_b, alpha=alpha_B, zorder=9)
        reg_hitbox("R-101B", cx_b, cy_b, r=70)

        # ---------------------------------------------------------------------
        # 3. SECTION 3: CO2 VENT HEADER (FI-103), V-101 & ISA-5.1 LOOPS
        # ---------------------------------------------------------------------
        pipe([cx_a + 24, cx_a + 24, 742], [370, 114, 114], col="#38bdf8", active=m.r_a_co2_flujo_L_min > 1.0, alpha=alpha_A)
        pipe([cx_b + 24, cx_b + 24], [370, 114], col="#38bdf8", active=m.r_b_co2_flujo_L_min > 1.0, alpha=alpha_B)
        pipe([742, 1320], [114, 114], col="#38bdf8", active=m.co2_flujo_total_L_min > 1.0)

        # FI-103 Control-Room Mass Flow Indicator (synchronized with P&ID)
        isa_instrument(1232, 114, "FI", "103", f"{m.co2_flujo_total_L_min:.0f} L/min", color="#38bdf8", badge_offset=(0, 38))

        # Knock-Out Pot / Demister V-101 (cleanly below section header line Y=48)
        ax.add_patch(FancyBboxPatch((1320, 94), 66, 82, boxstyle="round,pad=3", facecolor="#1e293b", edgecolor="#0284c7", lw=1.7, zorder=6))
        ax.add_patch(Rectangle((1322, 110), 62, 10, facecolor="#0f172a", edgecolor="#64748b", lw=1.0, hatch="xx", zorder=7))
        ax.text(1353, 138, "V-101", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#f8fafc", zorder=8)
        ax.text(1353, 154, "KO POT", ha="center", va="center", fontsize=6.5, fontweight="bold", color="#94a3b8", zorder=8)

        pipe([1353, 1353], [94, 72], col="#10b981", active=m.co2_flujo_total_L_min > 1.0)
        badge(1353, 60, "DRY CO2 VENT", color="#10b981", fsize=6.7)
        pipe([1353, 1353], [176, 206], col="#0284c7", active=m.co2_flujo_total_L_min > 1.0)
        badge(1353, 222, f"DRAIN: {m.v101_condensado_L:.2f} L", color="#38bdf8", fsize=7.0, owner_tag="V-101")
        reg_hitbox("V-101", 1353, 135, r=36)

        # ISA-5.1 Sensing & Control Signal Lines
        ax.plot([cx_a + R_react, 808 - 22], [405, 405], color="#64748b", lw=1.2, ls="--", alpha=alpha_A, zorder=8)
        ax.plot([cx_a + R_react, 808 - 22], [535, 535], color="#64748b", lw=1.2, ls="--", alpha=alpha_A, zorder=8)
        ax.plot([cx_b + R_react + 14, 1198 - 22], [405, 405], color="#64748b", lw=1.2, ls="--", alpha=alpha_B, zorder=8)
        ax.plot([cx_b + R_react + 14, 1198 - 22], [535, 535], color="#64748b", lw=1.2, ls="--", alpha=alpha_B, zorder=8)

        sig_line([808, 808, 380], [383, 168, 168], alpha=alpha_A)
        sig_line([808, 808, 514, 514], [557, 668, 668, 550], alpha=alpha_A)
        sig_line([1198, 1198, 505, 505], [383, 84, 84, 130], alpha=alpha_B)

        isa_instrument(
            808,
            405,
            "LIC",
            "101",
            f"Liq: {h_liq_a_cm:.0f}cm | Foam: +{h_esp_a_cm:.0f}cm\nTot: {h_tot_a_cm:.0f}/160 cm",
            color="#38bdf8",
            badge_offset=(36, 48),
            alpha=alpha_A,
            badge_fsize=6.8,
        )
        isa_instrument(808, 535, "TIC", "101", f"{m.r_a_T:.1f} °C", color="#f59e0b", badge_offset=(0, 36), alpha=alpha_A)

        isa_instrument(
            1198,
            405,
            "LIC",
            "102",
            f"Liq: {h_liq_b_cm:.0f}cm | Foam: +{h_esp_b_cm:.0f}cm\nTot: {h_tot_b_cm:.0f}/160 cm",
            color="#ea580c",
            badge_offset=(48, 48),
            alpha=alpha_B,
            badge_fsize=6.8,
        )
        # TI-102: Passive Temperature Indicator ONLY (adiabatic R-101B has no jacket/controller)
        isa_instrument(1198, 535, "TI", "102", f"{m.r_b_T:.1f} °C", color="#94a3b8", badge_offset=(0, 36), alpha=alpha_B)

        # ---------------------------------------------------------------------
        # 4. SECTION 4: AUTOMATED XV-101A/B, I-101, E-101, ST-101 & CR-101
        # ---------------------------------------------------------------------
        pipe([cx_a, cx_a], [y_bot_cil + H_dish, 748], col="#f8fafc", active=ops["xv_101a"], alpha=alpha_A)
        xv_valve(cx_a, 702, "XV-101A", ops["xv_101a"], act_side="right", size=11, alpha=alpha_A)

        pipe([cx_b, cx_b], [y_bot_cil + H_dish, 748], col="#f8fafc", active=ops["xv_101b"], alpha=alpha_B)
        xv_valve(cx_b, 702, "XV-101B", ops["xv_101b"], act_side="left", size=11, alpha=alpha_B)

        # ISA-5.1 Diamond Interlock I-101 (XV-101A / XV-101B + Stoichiometric Reset)
        ix, iy = 850, 702
        i_pts = [(ix, iy - 21), (ix + 45, iy), (ix, iy + 21), (ix - 45, iy)]
        ax.add_patch(Polygon(i_pts, closed=True, facecolor="#1e293b", edgecolor="#10b981", lw=1.8, zorder=12))
        ax.text(ix, iy, "I-101", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#10b981", zorder=13)
        sig_line([ix - 45, cx_a + 28], [iy, iy])
        sig_line([ix + 45, cx_b - 28], [iy, iy])
        reg_hitbox("I-101", ix, iy, r=30)

        # Neutralized liquor manifold & Transfer Pump P-103 -> Evaporator E-101
        liquor_flow_active = ops["p_103_on"] and (
            (m.train_a_active() and ops["xv_101a"]) or (m.train_b_active() and ops["xv_101b"])
        )
        pipe([cx_a, 1195], [748, 748], col="#f8fafc", active=liquor_flow_active)
        centrifugal_pump(1210, 748, "P-103", ops["p_103_on"])
        pipe([1225, 1438, 1438, 1468], [748, 748, 515, 515], col="#f8fafc", active=liquor_flow_active)

        # Steam-Coil Evaporator E-101 (positioned cleanly at X=1468..1568, Y=465..640)
        border_e101 = "#38bdf8"
        lw_e101 = 1.9
        if alarm["unit"] == "E-101":
            border_e101 = "#f59e0b" if alarm["level"] == "WARNING" else ("#dc2626" if blink else "#ffffff")
            lw_e101 = 3.2
        elif selected == "E-101":
            border_e101 = "#ffffff"
            lw_e101 = 2.8

        ax.add_patch(FancyBboxPatch((1468, 465), 100, 175, boxstyle="round,pad=4", facecolor="#1e293b", edgecolor=border_e101, lw=lw_e101, zorder=5))
        e101_lvl = np.clip(m.e101_V_liq / m.V_nom_L, 0.12, 0.88)
        ax.add_patch(Rectangle((1472, 636 - e101_lvl * 155), 92, e101_lvl * 155, facecolor="#0284c7", alpha=0.45, zorder=5))

        # LP Steam supply & internal serpentine heating coil (label cleanly above pipe, clear of TI-102)
        steam_active = dist.get("steam_e101_pct", 100.0) > 20.0
        pipe([1355, 1482], [564, 564], col="#dc2626", active=steam_active)
        badge(1386, 540, f"LP STEAM ({dist['steam_e101_pct']:.0f}%)", color="#f87171", fsize=6.5)

        coil_xs = [1482, 1550, 1550, 1482, 1482, 1550, 1550, 1482]
        coil_ys = [564, 564, 582, 582, 600, 600, 618, 618]
        ax.plot(coil_xs, coil_ys, color="#ef4444" if steam_active else "#64748b", lw=2.0, zorder=6)

        ax.text(1518, 488, "E-101", ha="center", va="center", fontsize=8.6, fontweight="bold", color="#f8fafc", zorder=7)
        badge(1518, 524, f"Evap: {m.e101_tasa_evap_kg_h:.0f} kg/h", color="#38bdf8", fsize=7.0, owner_tag="E-101")

        # Overhead water vapor vent from E-101
        pipe([1518, 1518], [465, 428], col="#94a3b8", active=m.e101_tasa_evap_kg_h > 5.0)
        badge(1518, 412, "WATER VAPOR", color="#94a3b8", fsize=6.8)
        reg_hitbox("E-101", 1518, 555, r=52)

        # Steam Trap ST-101 (X=1336, Y=618 — 132 px clear of E-101!)
        pipe([1482, 1348], [618, 618], col="#ea580c", active=steam_active)
        st_edge = "#ffffff" if selected == "ST-101" else "#ea580c"
        ax.add_patch(Rectangle((1324, 606), 24, 24, facecolor="#334155", edgecolor=st_edge, lw=1.6, zorder=8))
        ax.plot([1324, 1348], [630, 606], color="#94a3b8", lw=1.0, zorder=8)
        ax.text(1336, 618, "T", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#ffffff", zorder=9)
        ax.text(
            1336,
            592,
            "ST-101",
            ha="center",
            va="center",
            fontsize=6.9,
            fontweight="bold",
            color="#fb923c",
            zorder=9,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#1e293b", edgecolor="#475569", lw=0.8),
        )
        reg_hitbox("ST-101", 1336, 618, r=22)

        # Condensate Return Sump positioned cleanly BELOW ST-101 (X=1246..1402, Y=668..692)
        ax.add_patch(FancyBboxPatch((1248, 668), 150, 24, boxstyle="round,pad=2", facecolor="#1e293b", edgecolor="#0284c7", lw=1.4, zorder=7))
        ax.text(1323, 680, "CONDENSATE SUMP (25°C)", ha="center", va="center", fontsize=6.2, fontweight="bold", color="#38bdf8", zorder=8)

        # Closed-loop Pinch Heat Integration corridor (cleanly routed below liquor header, zero vessel crossings)
        pinch_flow_active = ops["tv_101_open"] and steam_active and m.train_a_active()
        pipe([1324, 1260, 1260, 480, 480, cx_a - j_w / 2], [618, 618, 796, 796, cy_a + 60, cy_a + 60],
             col="#ea580c", lw=2.3, active=pinch_flow_active, alpha=alpha_A)
        pipe([cx_a - j_w / 2, 456, 456, 1323, 1323], [cy_a - 40, cy_a - 40, 826, 826, 692],
             col="#0284c7", lw=2.1, active=pinch_flow_active, alpha=alpha_A)

        # Concentrated brine transfer line E-101 -> Crystallizer CR-101
        pipe([1568, 1658], [585, 585], col="#a855f7", lw=2.4, active=liquor_flow_active)

        # Agitated Conical-Bottom Crystallizer CR-101
        cx_cr, cy_cr = 1718, 565
        w_top_cr, w_bot_cr, h_cr = 116, 40, 174
        cr_pts = [
            (cx_cr - w_top_cr / 2, cy_cr - h_cr / 2),
            (cx_cr + w_top_cr / 2, cy_cr - h_cr / 2),
            (cx_cr + w_bot_cr / 2, cy_cr + h_cr / 2),
            (cx_cr - w_bot_cr / 2, cy_cr + h_cr / 2),
        ]
        border_cr = "#a855f7"
        lw_cr = 1.9
        if alarm["unit"] == "CR-101":
            border_cr = "#f59e0b" if alarm["level"] == "WARNING" else ("#dc2626" if blink else "#ffffff")
            lw_cr = 3.2
        elif selected == "CR-101":
            border_cr = "#ffffff"
            lw_cr = 2.8

        ax.add_patch(Polygon(cr_pts, closed=True, facecolor="#1e293b", edgecolor=border_cr, lw=lw_cr, zorder=5))
        # Crystal slurry bed shading inside CR-101 cone
        slurry_pts = [
            (cx_cr - 38, cy_cr + 12),
            (cx_cr + 38, cy_cr + 12),
            (cx_cr + w_bot_cr / 2 - 2, cy_cr + h_cr / 2 - 2),
            (cx_cr - w_bot_cr / 2 + 2, cy_cr + h_cr / 2 - 2),
        ]
        ax.add_patch(Polygon(slurry_pts, closed=True, facecolor="#7e22ce", alpha=0.38, zorder=6))

        # CR-101 Motor & Rotating Impeller
        y_cr_motor = cy_cr - h_cr / 2 - 22
        ax.add_patch(Circle((cx_cr, y_cr_motor), 11, facecolor="#a855f7", edgecolor="#f8fafc", lw=1.4, zorder=12))
        ax.text(cx_cr, y_cr_motor, "M", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#ffffff", zorder=13)
        theta_cr = (m.t_actual * 3.20 + 0.6) if getattr(app, "simulating", False) else 0.2
        draw_spinning_impeller(cx_cr, y_cr_motor + 11, cy_cr + 26, 20.0, "#c084fc", theta_cr, active=m.cr101_tasa_cristales_kg_h > 0.5)

        ax.text(cx_cr, cy_cr - 56, "CR-101", ha="center", va="center", fontsize=8.6, fontweight="bold", color="#e9d5ff", zorder=13)
        badge(cx_cr, cy_cr - 24, f"{m.cr101_tasa_cristales_kg_h:.1f} kg/h", color="#c084fc", owner_tag="CR-101")

        pipe([cx_cr, cx_cr], [cy_cr + h_cr / 2, 748], col="#a855f7", lw=2.4, active=ops["hv_103"] and m.cr101_tasa_cristales_kg_h > 1.0)
        valve(cx_cr, 706, "HV-103", ops["hv_103"], False, size=11, orientation="v", label_offset=(38, 0))
        badge(cx_cr, 772, f"TOTAL SALT: {m.cr101_cristales_totales_kg:.2f} kg", color="#c084fc", bg="#1e293b", owner_tag="CR-101")
        reg_hitbox("CR-101", cx_cr, cy_cr, r=52)

        # ---------------------------------------------------------------------
        # 5. BOTTOM SCADA INTERACTION HINT & AUTHORSHIP WATERMARK
        # ---------------------------------------------------------------------
        ax.text(
            26,
            1056,
            "Interactive SCADA: Click any Pump, Valve, Reactor, Interlock (I-101), or ISA Bubble to operate/inspect",
            ha="left",
            va="center",
            fontsize=7.8,
            fontweight="bold",
            color="#64748b",
            zorder=10,
        )
        ax.text(
            1896,
            1056,
            "Author: Dr. Abissaid Martínez Séptimo",
            ha="right",
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color="#475569",
            zorder=10,
        )

        app.canvas.draw_idle()


# =============================================================================
# MODULE 5: MAIN INDUSTRIAL SCADA DIGITAL TWIN DESKTOP APPLICATION
# =============================================================================

class IndustrialSCADADigitalTwinApp(tk.Tk):
    """
    Universal 1,000 L Continuous CSTR SCADA Digital Twin Workbench:
    - Top Control Bar: Plant Modes (Parallel A+B, Campaign A, Campaign B), Start/Pause,
      Reset, Segmented Speed Selector (1x..10x), Telemetry Mode Toggle, Predictive Sandbox
      (Save Checkpoint, +5 min Forecast, Revert), Non-Blocking Toast, Author & Live Clock.
    - Live 5-Card Plant KPI Telemetry Strip directly above the interactive 2D SCADA canvas.
    - Dark-styled Left Sidebar: Live Disturbances & Feed Inputs + Fault Scenario Injector.
    """

    def __init__(self, V_nominal_L=1000.0):
        super().__init__()

        self.title("Industrial Continuous CSTR Digital Twin (1,000 L) — ANSI/ISA-5.1 & ISO 10628 SCADA | Author: Dr. Abissaid Martínez Séptimo")
        self.geometry("1420x780")
        self.minsize(1100, 680)
        try:
            self.state("zoomed")
        except Exception:
            pass
        self.configure(bg="#0a0f1d")

        self.engine = ContinuousPlantSimulationEngine(V_nominal_L=1000.0, operating_mode="PARALLEL")

        self.simulating = False
        self.sim_speed = 1.0
        self.hitboxes = []
        self.blink_phase = False
        self.selected_indicator = None
        self.show_alarm_detail = False
        self.show_all_telemetry = False

        self._anim_after_id = None
        self._blink_after_id = None
        self._toast_after_id = None

        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self._configure_styles()
        self._build_ui()
        self._update_kpi_strip()
        SCADA2DRenderer.draw_plant_scada(self)

        self._blink_after_id = self.after(400, self._alarm_blink_loop)
        self._anim_after_id = self.after(50, self._animation_loop)

    def _configure_styles(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass

        style.configure(".", background="#0f172a", foreground="#f8fafc", font=("Segoe UI", 9))
        style.configure(
            "Dark.Vertical.TScrollbar",
            background="#334155",
            troughcolor="#0f172a",
            bordercolor="#0f172a",
            arrowcolor="#94a3b8",
            relief="flat",
        )
        style.map("Dark.Vertical.TScrollbar", background=[("active", "#475569")])

        for name, thumb_col, active_col in [
            ("Cyan.Horizontal.TScale", "#38bdf8", "#7dd3fc"),
            ("Amber.Horizontal.TScale", "#f59e0b", "#fcd34d"),
            ("Emerald.Horizontal.TScale", "#10b981", "#34d399"),
            ("Orange.Horizontal.TScale", "#f97316", "#fdba74"),
            ("Slate.Horizontal.TScale", "#94a3b8", "#cbd5e1"),
            ("Red.Horizontal.TScale", "#ef4444", "#fca5a5"),
        ]:
            style.configure(
                name,
                background=thumb_col,
                troughcolor="#0f172a",
                bordercolor="#1e293b",
                lightcolor=thumb_col,
                darkcolor=thumb_col,
                sliderlength=16,
                sliderthickness=11,
                sliderrelief="flat",
            )
            style.map(name, background=[("active", active_col)])

    # -------------------------------------------------------------------------
    # UI LAYOUT CONSTRUCTION
    # -------------------------------------------------------------------------
    def _build_ui(self):
        # 1. TOP SCADA CONTROL BAR
        self.top_bar = tk.Frame(self, bg="#1e293b", padx=8, pady=5, highlightthickness=1, highlightbackground="#334155")
        self.top_bar.pack(side="top", fill="x")

        tk.Label(
            self.top_bar,
            text="⚙ 1,000 L CSTR SCADA",
            font=("Segoe UI", 10, "bold"),
            fg="#38bdf8",
            bg="#1e293b",
        ).pack(side="left", padx=(2, 10))

        # Operating Mode Buttons
        self.mode_buttons = {}
        for mode_key, mode_lbl in [
            ("PARALLEL", "Parallel (A+B)"),
            ("CAMPAIGN_A", "Campaign A (R-101A)"),
            ("CAMPAIGN_B", "Campaign B (R-101B)"),
        ]:
            is_act = mode_key == "PARALLEL"
            btn = tk.Button(
                self.top_bar,
                text=mode_lbl,
                font=("Segoe UI", 8, "bold" if is_act else "normal"),
                bg="#0284c7" if is_act else "#0f172a",
                fg="#ffffff" if is_act else "#cbd5e1",
                activebackground="#0369a1",
                activeforeground="#ffffff",
                relief="flat",
                padx=7,
                pady=3,
                cursor="hand2",
                command=lambda mk=mode_key: self.set_plant_mode(mk),
            )
            btn.pack(side="left", padx=2)
            self.mode_buttons[mode_key] = btn

        tk.Label(self.top_bar, text="|", font=("Segoe UI", 10), fg="#475569", bg="#1e293b").pack(side="left", padx=5)

        # Start / Pause & Reset
        self.btn_play = tk.Button(
            self.top_bar,
            text="▶ Start",
            font=("Segoe UI", 8, "bold"),
            bg="#10b981",
            fg="#ffffff",
            activebackground="#059669",
            activeforeground="#ffffff",
            relief="flat",
            padx=10,
            pady=3,
            cursor="hand2",
            command=self.toggle_play_pause,
        )
        self.btn_play.pack(side="left", padx=2)

        self.btn_reset = tk.Button(
            self.top_bar,
            text="↺ Reset",
            font=("Segoe UI", 8, "bold"),
            bg="#334155",
            fg="#f8fafc",
            activebackground="#475569",
            activeforeground="#ffffff",
            relief="flat",
            padx=8,
            pady=3,
            cursor="hand2",
            command=self.reset_plant,
        )
        self.btn_reset.pack(side="left", padx=2)

        # Sleek Dark Segmented Speed Selector (1x | 2x | 5x | 10x)
        tk.Label(self.top_bar, text="Speed:", font=("Segoe UI", 8, "bold"), fg="#94a3b8", bg="#1e293b").pack(side="left", padx=(6, 2))
        self.speed_frame = tk.Frame(self.top_bar, bg="#0f172a", padx=1, pady=1, highlightthickness=1, highlightbackground="#334155")
        self.speed_frame.pack(side="left", padx=2)
        self.speed_buttons = {}
        for spd_val, spd_txt in [(1.0, "1x"), (2.0, "2x"), (5.0, "5x"), (10.0, "10x")]:
            is_sel = spd_val == 1.0
            b_spd = tk.Button(
                self.speed_frame,
                text=spd_txt,
                font=("Segoe UI", 8, "bold"),
                bg="#0284c7" if is_sel else "#0f172a",
                fg="#ffffff" if is_sel else "#94a3b8",
                activebackground="#0369a1",
                activeforeground="#ffffff",
                relief="flat",
                bd=0,
                padx=5,
                pady=2,
                cursor="hand2",
                command=lambda sv=spd_val: self.set_simulation_speed(sv),
            )
            b_spd.pack(side="left", padx=1)
            self.speed_buttons[spd_val] = b_spd

        tk.Label(self.top_bar, text="|", font=("Segoe UI", 10), fg="#475569", bg="#1e293b").pack(side="left", padx=5)

        # Telemetry Display Mode Toggle
        self.btn_telemetry = tk.Button(
            self.top_bar,
            text="Telemetry: On-Demand (ISA-101)",
            font=("Segoe UI", 8, "bold"),
            bg="#0f172a",
            fg="#38bdf8",
            activebackground="#334155",
            activeforeground="#7dd3fc",
            relief="flat",
            padx=8,
            pady=3,
            cursor="hand2",
            command=self.toggle_telemetry_display,
        )
        self.btn_telemetry.pack(side="left", padx=2)

        tk.Label(self.top_bar, text="|", font=("Segoe UI", 10), fg="#475569", bg="#1e293b").pack(side="left", padx=5)

        # Predictive Decision Sandbox Controls
        tk.Button(
            self.top_bar,
            text="Save Checkpoint",
            font=("Segoe UI", 8, "bold"),
            bg="#4f46e5",
            fg="#ffffff",
            activebackground="#4338ca",
            activeforeground="#ffffff",
            relief="flat",
            padx=8,
            pady=3,
            cursor="hand2",
            command=self.save_checkpoint,
        ).pack(side="left", padx=2)

        tk.Button(
            self.top_bar,
            text="⚡ +5 min Forecast",
            font=("Segoe UI", 8, "bold"),
            bg="#7c3aed",
            fg="#ffffff",
            activebackground="#6d28d9",
            activeforeground="#ffffff",
            relief="flat",
            padx=9,
            pady=3,
            cursor="hand2",
            command=self.open_predictive_sandbox,
        ).pack(side="left", padx=2)

        tk.Button(
            self.top_bar,
            text="↺ Revert",
            font=("Segoe UI", 8, "bold"),
            bg="#475569",
            fg="#ffffff",
            activebackground="#64748b",
            activeforeground="#ffffff",
            relief="flat",
            padx=8,
            pady=3,
            cursor="hand2",
            command=self.revert_to_checkpoint,
        ).pack(side="left", padx=2)

        # Right-aligned Clock, Author Credit & Non-Blocking Status Toast
        self.lbl_clock = tk.Label(
            self.top_bar,
            text="t = 00:00.0 [Continuous]",
            font=("Consolas", 9, "bold"),
            fg="#38bdf8",
            bg="#1e293b",
        )
        self.lbl_clock.pack(side="right", padx=(6, 4))

        tk.Label(
            self.top_bar,
            text="Author: Dr. Abissaid Martínez Séptimo",
            font=("Segoe UI", 8, "bold"),
            fg="#94a3b8",
            bg="#1e293b",
        ).pack(side="right", padx=(4, 8))

        self.lbl_toast = tk.Label(
            self.top_bar,
            text="",
            font=("Segoe UI", 8, "bold"),
            fg="#10b981",
            bg="#1e293b",
            padx=6,
        )
        self.lbl_toast.pack(side="right", padx=4)

        # 2. MAIN WORKBENCH BODY: LEFT SIDEBAR + RIGHT KPI STRIP & SCADA CANVAS
        body = tk.Frame(self, bg="#0a0f1d")
        body.pack(fill="both", expand=True)

        self._build_sidebar(body)

        center_frame = tk.Frame(body, bg="#0a0f1d")
        center_frame.pack(side="left", fill="both", expand=True)

        # LIVE 5-CARD PLANT KPI STRIP DIRECTLY ABOVE SCADA CANVAS
        self._build_kpi_strip(center_frame)

        # 2D Interactive SCADA Canvas
        self.fig = Figure(figsize=(10.5, 6.0), dpi=100, facecolor="#0a0f1d")
        self.ax_main = self.fig.add_axes([0, 0, 1, 1])
        self.ax_main.axis("off")

        self.canvas = FigureCanvasTkAgg(self.fig, master=center_frame)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.configure(bg="#0a0f1d", highlightthickness=0)
        self.canvas_widget.pack(fill="both", expand=True)

        self.canvas.mpl_connect("button_press_event", self._on_canvas_click)

    def _build_kpi_strip(self, parent):
        """Builds 5 high-contrast real-time telemetry cards directly above the SCADA canvas."""
        self.kpi_strip = tk.Frame(parent, bg="#0a0f1d", padx=8, pady=5)
        self.kpi_strip.pack(side="top", fill="x")

        specs = [
            ("r101a", "R-101A (ACETATE • JACKETED)", "#38bdf8"),
            ("r101b", "R-101B (CITRATE • ADIABATIC)", "#f97316"),
            ("co2", "CO2 VENT HEADER (FI-103)", "#10b981"),
            ("pinch", "PINCH HEAT RECOVERY (ST-101)", "#f59e0b"),
            ("salt", "SALT OUTPUT (CR-101)", "#a855f7"),
        ]
        self.kpi_cards = {}
        for col_idx, (key, title, accent) in enumerate(specs):
            self.kpi_strip.grid_columnconfigure(col_idx, weight=1, uniform="kpi")
            outer = tk.Frame(self.kpi_strip, bg="#1e293b", highlightthickness=1, highlightbackground="#334155")
            outer.grid(row=0, column=col_idx, padx=4, sticky="nsew")

            tk.Frame(outer, bg=accent, height=3).pack(fill="x", side="top")
            inner = tk.Frame(outer, bg="#1e293b", padx=9, pady=5)
            inner.pack(fill="both", expand=True)

            lbl_title = tk.Label(inner, text=title, font=("Segoe UI", 8, "bold"), fg="#94a3b8", bg="#1e293b")
            lbl_title.pack(anchor="w")

            lbl_main = tk.Label(inner, text="--", font=("Consolas", 10, "bold"), fg="#f8fafc", bg="#1e293b")
            lbl_main.pack(anchor="w", pady=(1, 0))

            lbl_sub = tk.Label(inner, text="--", font=("Segoe UI", 8), fg=accent, bg="#1e293b")
            lbl_sub.pack(anchor="w")

            self.kpi_cards[key] = {"main": lbl_main, "sub": lbl_sub, "accent": accent}

    def _update_kpi_strip(self):
        """Refreshes the 5 live plant KPI cards from current simulation state."""
        m = self.engine
        ops = m.operations

        if m.train_a_active():
            self.kpi_cards["r101a"]["main"].config(
                text=f"{m.r_a_T:.1f} °C | pH {m.r_a_pH:.2f} | X {m.r_a_conv*100:.1f}%",
                fg="#f8fafc",
            )
            self.kpi_cards["r101a"]["sub"].config(
                text=f"Hold-up: {m.r_a_V_liq:.0f} L  •  Foam: {m.r_a_h_espuma_m*100:.0f} cm"
            )
        else:
            self.kpi_cards["r101a"]["main"].config(text="STANDBY (Campaign B)", fg="#64748b")
            self.kpi_cards["r101a"]["sub"].config(text="Train A isolated via XV-101A / P-101")

        if m.train_b_active():
            self.kpi_cards["r101b"]["main"].config(
                text=f"{m.r_b_T:.1f} °C | pH {m.r_b_pH:.2f} | X {m.r_b_conv*100:.1f}%",
                fg="#f8fafc",
            )
            self.kpi_cards["r101b"]["sub"].config(
                text=f"Hold-up: {m.r_b_V_liq:.0f} L  •  Foam: {m.r_b_h_espuma_m*100:.0f} cm"
            )
        else:
            self.kpi_cards["r101b"]["main"].config(text="STANDBY (Campaign A)", fg="#64748b")
            self.kpi_cards["r101b"]["sub"].config(text="Train B isolated via XV-101B / P-102")

        self.kpi_cards["co2"]["main"].config(text=f"{m.co2_flujo_total_L_min:,.0f} L/min")
        self.kpi_cards["co2"]["sub"].config(
            text=f"Total CO2: {m.co2_total_kg:.2f} kg  •  V-101 Drain: {m.v101_condensado_L:.2f} L"
        )

        tv_state = "OPEN" if ops["tv_101_open"] else "CLOSED"
        self.kpi_cards["pinch"]["main"].config(text=f"Condensate: {m.pinch_T_condensado:.1f} °C")
        self.kpi_cards["pinch"]["sub"].config(
            text=f"TV-101: {tv_state}  •  E-101 Steam: {m.disturbances['steam_e101_pct']:.0f}%"
        )

        self.kpi_cards["salt"]["main"].config(
            text=f"{m.cr101_tasa_cristales_kg_h:.1f} kg/h  |  {m.cr101_cristales_totales_kg:.2f} kg"
        )
        hv_state = "OPEN" if ops["hv_103"] else "CLOSED"
        self.kpi_cards["salt"]["sub"].config(
            text=f"Evap E-101: {m.e101_tasa_evap_kg_h:.0f} kg/h  •  HV-103: {hv_state}"
        )

    # -------------------------------------------------------------------------
    # DARK LEFT SIDEBAR: DISTURBANCES & INPUTS + ISA-5.1 CONTROL GUIDE
    # -------------------------------------------------------------------------
    def _build_sidebar(self, parent):
        self.sidebar_frame = tk.Frame(parent, bg="#0f172a", width=340, padx=6, pady=5, highlightthickness=1, highlightbackground="#1e293b")
        self.sidebar_frame.pack(side="left", fill="y")
        self.sidebar_frame.pack_propagate(False)

        self.scroll_sidebar = ScrollableSidebarFrame(self.sidebar_frame)
        self.scroll_sidebar.pack(fill="both", expand=True)
        sw = self.scroll_sidebar.scrollable_window

        # SECTION 1: DISTURBANCES & INPUTS (unclipped compact header)
        self.sec_dist = CollapsibleSection(sw, title="⚡ DISTURBANCES & INPUTS", collapsed=False)
        self.sec_dist.pack(fill="x", pady=2)
        c_p = self.sec_dist.content

        self.var_random_drift = tk.BooleanVar(value=False)
        tk.Checkbutton(
            c_p,
            text="Stochastic Feed Drift (Live Noise)",
            variable=self.var_random_drift,
            font=("Segoe UI", 8, "bold"),
            fg="#f59e0b",
            bg="#1e293b",
            activebackground="#1e293b",
            activeforeground="#fcd34d",
            selectcolor="#0f172a",
            anchor="w",
            pady=2,
            command=self._on_toggle_random_drift,
        ).pack(fill="x", padx=2, pady=(0, 4))

        def make_slider(label_text, var, vmin, vmax, fg_col, scale_style, cmd):
            row = tk.Frame(c_p, bg="#1e293b")
            row.pack(fill="x", padx=2, pady=2)
            lbl = tk.Label(row, text=label_text, font=("Segoe UI", 8, "bold"), fg=fg_col, bg="#1e293b")
            lbl.pack(anchor="w")
            sc = ttk.Scale(row, from_=vmin, to=vmax, variable=var, style=scale_style, command=cmd)
            sc.pack(fill="x", pady=(1, 2))
            return lbl

        d = self.engine.disturbances
        self.var_conc_a = tk.DoubleVar(value=d["conc_ac_pv_a"])
        self.lbl_conc_a = make_slider(
            f"TK-101 Acetic Acid Conc.: {d['conc_ac_pv_a']:.1f}% w/v",
            self.var_conc_a, 3.0, 8.0, "#f59e0b", "Amber.Horizontal.TScale", self._on_slider_conc_a,
        )

        self.var_conc_b = tk.DoubleVar(value=d["conc_ac_pv_b"])
        self.lbl_conc_b = make_slider(
            f"TK-102 Citric Acid Conc.: {d['conc_ac_pv_b']:.1f}% w/v",
            self.var_conc_b, 3.5, 8.5, "#10b981", "Emerald.Horizontal.TScale", self._on_slider_conc_b,
        )

        self.var_purity_bic = tk.DoubleVar(value=d["purity_bic_pct"])
        self.lbl_purity_bic = make_slider(
            f"S-101 NaHCO3 Purity: {d['purity_bic_pct']:.0f}%",
            self.var_purity_bic, 80.0, 100.0, "#cbd5e1", "Slate.Horizontal.TScale", self._on_slider_purity_bic,
        )

        self.var_fin_a = tk.DoubleVar(value=d["F_in_a_L_min"])
        self.lbl_fin_a = make_slider(
            f"P-101 Feed Flow (R-101A): {d['F_in_a_L_min']:.0f} L/min",
            self.var_fin_a, 10.0, 70.0, "#f59e0b", "Amber.Horizontal.TScale", self._on_slider_fin_a,
        )

        self.var_fin_b = tk.DoubleVar(value=d["F_in_b_L_min"])
        self.lbl_fin_b = make_slider(
            f"P-102 Feed Flow (R-101B): {d['F_in_b_L_min']:.0f} L/min",
            self.var_fin_b, 10.0, 70.0, "#10b981", "Emerald.Horizontal.TScale", self._on_slider_fin_b,
        )

        self.var_mbic_a = tk.DoubleVar(value=d["m_dot_bic_a_kg_min"])
        self.lbl_mbic_a = make_slider(
            f"RV-101A NaHCO3 Feeder: {d['m_dot_bic_a_kg_min']:.2f} kg/min",
            self.var_mbic_a, 0.5, 4.0, "#38bdf8", "Cyan.Horizontal.TScale", self._on_slider_mbic_a,
        )

        self.var_mbic_b = tk.DoubleVar(value=d["m_dot_bic_b_kg_min"])
        self.lbl_mbic_b = make_slider(
            f"RV-101B NaHCO3 Feeder: {d['m_dot_bic_b_kg_min']:.2f} kg/min",
            self.var_mbic_b, 0.5, 4.0, "#fb923c", "Orange.Horizontal.TScale", self._on_slider_mbic_b,
        )

        self.var_steam = tk.DoubleVar(value=d["steam_e101_pct"])
        self.lbl_steam = make_slider(
            f"E-101 LP Steam Duty: {d['steam_e101_pct']:.0f}%",
            self.var_steam, 20.0, 100.0, "#f87171", "Red.Horizontal.TScale", self._on_slider_steam,
        )

        tk.Frame(c_p, bg="#334155", height=1).pack(fill="x", pady=(6, 5))
        tk.Label(
            c_p,
            text="INJECT FAULT / UPSET SCENARIO:",
            font=("Segoe UI", 8, "bold"),
            fg="#38bdf8",
            bg="#1e293b",
        ).pack(anchor="w", padx=2, pady=(0, 3))

        fault_buttons = [
            ("⚡ Acid Concentration Spike (+7.5%)", "ACID_SPIKE", "#334155"),
            ("⚠ Clogged Pulp Filter (F-101)", "CLOGGED_FILTER", "#334155"),
            ("❄ Pinch Steam Loss (E-101 / TV-101)", "PINCH_STEAM_LOSS", "#334155"),
            ("▲ Foam Surge (Headspace Limit)", "FOAM_SURGE", "#334155"),
            ("◆ Wet NaHCO3 Feed (82% Purity)", "WET_BICARBONATE", "#334155"),
        ]
        for btn_txt, sc_key, bg_c in fault_buttons:
            tk.Button(
                c_p,
                text=btn_txt,
                font=("Segoe UI", 8, "bold"),
                bg=bg_c,
                fg="#f8fafc",
                activebackground="#475569",
                activeforeground="#ffffff",
                relief="flat",
                anchor="w",
                padx=8,
                pady=3,
                cursor="hand2",
                command=lambda k=sc_key: self._inject_fault(k),
            ).pack(fill="x", padx=2, pady=2)

        tk.Button(
            c_p,
            text="↺ Restore Nominal Conditions",
            font=("Segoe UI", 8, "bold"),
            bg="#0284c7",
            fg="#ffffff",
            activebackground="#0369a1",
            activeforeground="#ffffff",
            relief="flat",
            pady=4,
            cursor="hand2",
            command=self.restore_nominal_conditions,
        ).pack(fill="x", padx=2, pady=(5, 2))

        # SECTION 2: INTERACTIVE SCADA CONTROL REFERENCE (collapsed by default for clean focus)
        self.sec_guide = CollapsibleSection(sw, title="🎛 SCADA OPERATOR CONTROLS", collapsed=True)
        self.sec_guide.pack(fill="x", pady=2)
        c_g = self.sec_guide.content

        guide_items = (
            "• Click FCV-101A / FCV-101B: Dose ethanol antifoam (Marangoni collapse).\n"
            "• Click Interlock I-101: Auto-balance NaHCO3 stoichiometry & open XV-101A/B.\n"
            "• Click F-101 or HV-102: Purge retained pulp solids on Train B.\n"
            "• Click TV-101 or ST-101: Toggle/restore 40 °C Pinch jacket heating.\n"
            "• Click P-101..104, RV-101A/B, XV-101A/B, HV-103: Operate equipment.\n"
            "• Click LIC-101/102, TIC-101, TI-102, FI-103: Inspect ISA loop reading."
        )
        tk.Label(
            c_g,
            text=guide_items,
            font=("Segoe UI", 8),
            fg="#cbd5e1",
            bg="#1e293b",
            justify="left",
            wraplength=296,
        ).pack(anchor="w")

    # -------------------------------------------------------------------------
    # NON-BLOCKING STATUS TOAST
    # -------------------------------------------------------------------------
    def show_toast(self, text, color="#10b981", duration_ms=3400):
        if self._toast_after_id is not None:
            try:
                self.after_cancel(self._toast_after_id)
            except Exception:
                pass
            self._toast_after_id = None
        self.lbl_toast.config(text=text, fg=color)
        self._toast_after_id = self.after(duration_ms, self._clear_toast)

    def _clear_toast(self):
        self._toast_after_id = None
        if self.lbl_toast.winfo_exists():
            self.lbl_toast.config(text="")

    # -------------------------------------------------------------------------
    # SLIDER & FAULT SCENARIO CALLBACKS
    # -------------------------------------------------------------------------
    def _sync_sidebar_from_engine(self):
        d = self.engine.disturbances
        self.var_random_drift.set(d["random_drift"])
        self.var_conc_a.set(d["conc_ac_pv_a"])
        self.lbl_conc_a.config(text=f"TK-101 Acetic Acid Conc.: {d['conc_ac_pv_a']:.1f}% w/v")
        self.var_conc_b.set(d["conc_ac_pv_b"])
        self.lbl_conc_b.config(text=f"TK-102 Citric Acid Conc.: {d['conc_ac_pv_b']:.1f}% w/v")
        self.var_purity_bic.set(d["purity_bic_pct"])
        self.lbl_purity_bic.config(text=f"S-101 NaHCO3 Purity: {d['purity_bic_pct']:.0f}%")
        self.var_fin_a.set(d["F_in_a_L_min"])
        self.lbl_fin_a.config(text=f"P-101 Feed Flow (R-101A): {d['F_in_a_L_min']:.0f} L/min")
        self.var_fin_b.set(d["F_in_b_L_min"])
        self.lbl_fin_b.config(text=f"P-102 Feed Flow (R-101B): {d['F_in_b_L_min']:.0f} L/min")
        self.var_mbic_a.set(d["m_dot_bic_a_kg_min"])
        self.lbl_mbic_a.config(text=f"RV-101A NaHCO3 Feeder: {d['m_dot_bic_a_kg_min']:.2f} kg/min")
        self.var_mbic_b.set(d["m_dot_bic_b_kg_min"])
        self.lbl_mbic_b.config(text=f"RV-101B NaHCO3 Feeder: {d['m_dot_bic_b_kg_min']:.2f} kg/min")
        self.var_steam.set(d["steam_e101_pct"])
        self.lbl_steam.config(text=f"E-101 LP Steam Duty: {d['steam_e101_pct']:.0f}%")

    def _on_toggle_random_drift(self):
        self.engine.disturbances["random_drift"] = self.var_random_drift.get()

    def _on_slider_conc_a(self, val):
        v = round(float(val), 1)
        self.engine.disturbances["conc_ac_pv_a"] = v
        self.lbl_conc_a.config(text=f"TK-101 Acetic Acid Conc.: {v:.1f}% w/v")

    def _on_slider_conc_b(self, val):
        v = round(float(val), 1)
        self.engine.disturbances["conc_ac_pv_b"] = v
        self.lbl_conc_b.config(text=f"TK-102 Citric Acid Conc.: {v:.1f}% w/v")

    def _on_slider_purity_bic(self, val):
        v = round(float(val), 0)
        self.engine.disturbances["purity_bic_pct"] = v
        self.lbl_purity_bic.config(text=f"S-101 NaHCO3 Purity: {v:.0f}%")

    def _on_slider_fin_a(self, val):
        v = round(float(val), 0)
        self.engine.disturbances["F_in_a_L_min"] = v
        self.lbl_fin_a.config(text=f"P-101 Feed Flow (R-101A): {v:.0f} L/min")

    def _on_slider_fin_b(self, val):
        v = round(float(val), 0)
        self.engine.disturbances["F_in_b_L_min"] = v
        self.lbl_fin_b.config(text=f"P-102 Feed Flow (R-101B): {v:.0f} L/min")

    def _on_slider_mbic_a(self, val):
        v = round(float(val), 2)
        self.engine.disturbances["m_dot_bic_a_kg_min"] = v
        self.lbl_mbic_a.config(text=f"RV-101A NaHCO3 Feeder: {v:.2f} kg/min")

    def _on_slider_mbic_b(self, val):
        v = round(float(val), 2)
        self.engine.disturbances["m_dot_bic_b_kg_min"] = v
        self.lbl_mbic_b.config(text=f"RV-101B NaHCO3 Feeder: {v:.2f} kg/min")

    def _on_slider_steam(self, val):
        v = round(float(val), 0)
        self.engine.disturbances["steam_e101_pct"] = v
        self.engine.pinch_T_condensado = 25.0 + 15.0 * (v / 100.0)
        self.lbl_steam.config(text=f"E-101 LP Steam Duty: {v:.0f}%")
        self._update_kpi_strip()

    def _inject_fault(self, scenario_key):
        self.engine.inject_fault_scenario(scenario_key)
        self._sync_sidebar_from_engine()
        self._update_kpi_strip()
        SCADA2DRenderer.draw_plant_scada(self)
        labels = {
            "ACID_SPIKE": "⚠ Fault injected: Acid Concentration Spike",
            "CLOGGED_FILTER": "⚠ Fault injected: F-101 Pulp Filter Fouled",
            "PINCH_STEAM_LOSS": "⚠ Fault injected: Pinch Steam Loss (25%)",
            "FOAM_SURGE": "⚠ Fault injected: Headspace Foam Surge",
            "WET_BICARBONATE": "⚠ Fault injected: Wet NaHCO3 (82% Purity)",
        }
        self.show_toast(labels.get(scenario_key, "Fault injected"), color="#f59e0b")

    # -------------------------------------------------------------------------
    # PLANT OPERATING MODES, PLAYBACK, TELEMETRY & MITIGATION CONTROLS
    # -------------------------------------------------------------------------
    def set_plant_mode(self, new_mode):
        self.engine.set_operating_mode(new_mode)
        mapped = self.engine.operating_mode
        for mk, btn in self.mode_buttons.items():
            active = mk == mapped
            btn.config(
                bg="#0284c7" if active else "#0f172a",
                fg="#ffffff" if active else "#cbd5e1",
                font=("Segoe UI", 8, "bold" if active else "normal"),
            )
        self.engine.step_dt(0.01, update_clock=False)
        self._update_kpi_strip()
        SCADA2DRenderer.draw_plant_scada(self)

    def toggle_play_pause(self):
        self.simulating = not self.simulating
        if self.simulating:
            self.btn_play.config(text="⏸ Pause", bg="#dc2626", activebackground="#b91c1c")
        else:
            self.btn_play.config(text="▶ Start", bg="#10b981", activebackground="#059669")
            SCADA2DRenderer.draw_plant_scada(self)

    def set_simulation_speed(self, speed_val):
        self.sim_speed = float(speed_val)
        for sv, btn in self.speed_buttons.items():
            active = math.isclose(sv, self.sim_speed)
            btn.config(bg="#0284c7" if active else "#0f172a", fg="#ffffff" if active else "#94a3b8")

    def toggle_telemetry_display(self):
        self.show_all_telemetry = not self.show_all_telemetry
        if self.show_all_telemetry:
            self.btn_telemetry.config(text="Telemetry: Show All", bg="#0284c7", fg="#ffffff")
        else:
            self.btn_telemetry.config(text="Telemetry: On-Demand (ISA-101)", bg="#0f172a", fg="#38bdf8")
        SCADA2DRenderer.draw_plant_scada(self)

    def reset_plant(self):
        self.engine.reset_plant()
        self._sync_sidebar_from_engine()
        self.lbl_clock.config(text="t = 00:00.0 [Continuous]")
        self._update_kpi_strip()
        SCADA2DRenderer.draw_plant_scada(self)
        self.show_toast("✓ Plant reset to steady-state initial conditions", color="#38bdf8")

    def toggle_ethanol_valve(self, reactor_tag):
        key = "fcv_101a_open" if reactor_tag == "A" else "fcv_101b_open"
        if self.engine.operations[key]:
            self.engine.operations[key] = False
            self.engine.evaluate_predictive_alarms(0.5)
        else:
            self.engine.dose_ethanol_marangoni(reactor_tag)
            self.show_toast(f"✓ FCV-101{reactor_tag} opened — Marangoni foam suppression active", color="#38bdf8")
        self._update_kpi_strip()
        SCADA2DRenderer.draw_plant_scada(self)

    def purge_filter_f101(self):
        self.engine.operations["filter_purged"] = True
        self.engine.disturbances["filter_clogged"] = False
        self.engine.evaluate_predictive_alarms(0.5)
        self._update_kpi_strip()
        SCADA2DRenderer.draw_plant_scada(self)
        self.show_toast("✓ Fine Mesh Filter F-101 purged via HV-102", color="#10b981")

    def operate_pinch_tv101(self):
        """
        Toggles TV-101 in normal operation, or restores LP Steam & Pinch condensate loop
        when clicked to mitigate a Pinch Steam Loss warning/alarm.
        """
        if self.engine.disturbances["steam_e101_pct"] < 40.0 or self.engine.pinch_T_condensado < 30.0:
            self.engine.disturbances["steam_e101_pct"] = 100.0
            self.engine.pinch_T_condensado = 40.0
            self.engine.operations["tv_101_open"] = True
            self._sync_sidebar_from_engine()
            self.show_toast("✓ TV-101 & E-101 LP Steam restored (40 °C Pinch condensate)", color="#10b981")
        else:
            self.engine.operations["tv_101_open"] = not self.engine.operations["tv_101_open"]
        self.engine.evaluate_predictive_alarms(0.5)
        self._update_kpi_strip()
        SCADA2DRenderer.draw_plant_scada(self)

    def restore_stoichiometry_interlock(self):
        """Interlock I-101 action: auto-balances NaHCO3 feed rates and re-aligns XV-101A/B."""
        d = self.engine.disturbances
        mol_ac_a = d["F_in_a_L_min"] * (d["conc_ac_pv_a"] * 10.0 / MW_CH3COOH)
        d["m_dot_bic_a_kg_min"] = round((mol_ac_a * MW_NAHCO3 / 1000.0) / (d["purity_bic_pct"] / 100.0), 2)

        mol_ac_b = d["F_in_b_L_min"] * (d["conc_ac_pv_b"] * 10.0 / MW_C6H8O7)
        d["m_dot_bic_b_kg_min"] = round((3.0 * mol_ac_b * MW_NAHCO3 / 1000.0) / (d["purity_bic_pct"] / 100.0), 2)

        self.engine.operations["rv_101a_on"] = True
        self.engine.operations["rv_101b_on"] = True
        self.engine.operations["xv_101a"] = True
        self.engine.operations["xv_101b"] = True

        self.engine.r_a_C_acid = 0.0125
        self.engine.r_a_C_bic = 0.046
        self.engine.r_a_conv = 0.985
        self.engine.r_a_pH = 7.20
        self.engine.r_b_C_acid = 0.0045
        self.engine.r_b_C_bic = 0.050
        self.engine.r_b_conv = 0.984
        self.engine.r_b_pH = 7.15

        self._sync_sidebar_from_engine()
        self.engine.evaluate_predictive_alarms(0.5)
        self._update_kpi_strip()
        SCADA2DRenderer.draw_plant_scada(self)
        self.show_toast("✓ Interlock I-101: Stoichiometry balanced & XV-101A/B aligned", color="#10b981")

    def restore_nominal_conditions(self):
        """Restores all feed disturbances and reactor states to nominal values without resetting clock."""
        d = self.engine.disturbances
        d.update({
            "conc_ac_pv_a": 5.0,
            "conc_ac_pv_b": 5.5,
            "pulp_pct_b": 2.0,
            "purity_bic_pct": 99.0,
            "F_in_a_L_min": 30.0,
            "m_dot_bic_a_kg_min": 2.10,
            "F_in_b_L_min": 30.0,
            "m_dot_bic_b_kg_min": 2.15,
            "steam_e101_pct": 100.0,
            "filter_clogged": False,
            "random_drift": False,
        })
        self.engine.operations["filter_purged"] = True
        self.engine.operations["tv_101_open"] = True
        self.engine.pinch_T_condensado = 40.0

        self.engine.r_a_C_acid = 0.0125
        self.engine.r_a_C_bic = 0.046
        self.engine.r_a_conv = 0.985
        self.engine.r_a_pH = 7.20
        self.engine.r_a_h_espuma_m = 0.10
        self.engine.r_b_C_acid = 0.0045
        self.engine.r_b_C_bic = 0.050
        self.engine.r_b_conv = 0.984
        self.engine.r_b_pH = 7.15
        self.engine.r_b_h_espuma_m = 0.12

        self._sync_sidebar_from_engine()
        self.engine.evaluate_predictive_alarms(0.5)
        self._update_kpi_strip()
        SCADA2DRenderer.draw_plant_scada(self)
        self.show_toast("✓ Nominal operating conditions restored", color="#10b981")

    # -------------------------------------------------------------------------
    # PREDICTIVE SANDBOX: NON-BLOCKING CHECKPOINT, +5 MIN FORECAST & REVERT
    # -------------------------------------------------------------------------
    def save_checkpoint(self):
        self.engine.save_checkpoint()
        mins = int(self.engine.t_actual // 60)
        secs = self.engine.t_actual % 60
        self.show_toast(f"✓ Checkpoint saved at t = {mins:02d}:{secs:04.1f}", color="#10b981")

    def open_predictive_sandbox(self):
        res = self.engine.predict_fast_forward(horizon_s=300.0)
        return PredictiveSandboxModal(self, res, self.engine, on_revert_callback=self.revert_to_checkpoint)

    def revert_to_checkpoint(self):
        ok = self.engine.revert_checkpoint()
        if ok:
            self.set_plant_mode(self.engine.operating_mode)
            self._sync_sidebar_from_engine()
            mins = int(self.engine.t_actual // 60)
            secs = self.engine.t_actual % 60
            self.lbl_clock.config(text=f"t = {mins:02d}:{secs:04.1f} [Continuous]")
            self._update_kpi_strip()
            SCADA2DRenderer.draw_plant_scada(self)
            self.show_toast(f"↺ Reverted to checkpoint (t = {mins:02d}:{secs:04.1f})", color="#38bdf8")
        else:
            self.show_toast("⚠ No saved checkpoint available", color="#f59e0b")

    # -------------------------------------------------------------------------
    # DIRECT SCADA CANVAS CLICK HANDLING
    # -------------------------------------------------------------------------
    def _on_canvas_click(self, event):
        if event.xdata is None or event.ydata is None:
            return

        x_click, y_click = event.xdata, event.ydata
        for hb in self.hitboxes:
            dx = x_click - hb["cx"]
            dy = y_click - hb["cy"]
            if (dx * dx + dy * dy) <= (hb["r"] * hb["r"]):
                self._handle_component_click(hb["tag"])
                return

        self.selected_indicator = None
        self.show_alarm_detail = False
        SCADA2DRenderer.draw_plant_scada(self)

    def _handle_component_click(self, tag):
        ops = self.engine.operations
        inspect_only_tags = {
            "FI-103", "LIC-101", "TIC-101", "LIC-102", "TI-102",
            "R-101A", "R-101B", "TK-101", "TK-102", "TK-103",
            "S-101", "SC-101", "V-101", "E-101", "CR-101",
        }

        if tag == "ALARM-BEACON":
            self.show_alarm_detail = not self.show_alarm_detail
        elif tag in inspect_only_tags:
            self.selected_indicator = None if self.selected_indicator == tag else tag
        elif tag == "P-101":
            ops["p_101_on"] = not ops["p_101_on"]
            self.selected_indicator = tag
        elif tag == "P-102":
            ops["p_102_on"] = not ops["p_102_on"]
            self.selected_indicator = tag
        elif tag == "P-103":
            ops["p_103_on"] = not ops["p_103_on"]
            self.selected_indicator = tag
        elif tag == "P-104":
            ops["p_104_on"] = not ops["p_104_on"]
            self.selected_indicator = tag
        elif tag == "RV-101A":
            ops["rv_101a_on"] = not ops["rv_101a_on"]
            self.selected_indicator = tag
        elif tag == "RV-101B":
            ops["rv_101b_on"] = not ops["rv_101b_on"]
            self.selected_indicator = tag
        elif tag == "XV-101A":
            self.engine.toggle_discharge_valve("A")
            self.selected_indicator = tag
        elif tag == "XV-101B":
            self.engine.toggle_discharge_valve("B")
            self.selected_indicator = tag
        elif tag in ("F-101", "HV-102"):
            self.selected_indicator = tag
            self.purge_filter_f101()
            return
        elif tag == "I-101":
            self.selected_indicator = tag
            self.restore_stoichiometry_interlock()
            return
        elif tag == "HV-103":
            ops["hv_103"] = not ops["hv_103"]
            self.selected_indicator = tag
        elif tag in ("TV-101", "ST-101"):
            self.selected_indicator = tag
            self.operate_pinch_tv101()
            return
        elif tag == "FCV-101A":
            self.selected_indicator = tag
            self.toggle_ethanol_valve("A")
            return
        elif tag == "FCV-101B":
            self.selected_indicator = tag
            self.toggle_ethanol_valve("B")
            return
        elif tag == "PCV-101":
            ops["pcv_101_on"] = not ops["pcv_101_on"]
            self.selected_indicator = tag

        self.engine.evaluate_predictive_alarms(0.5)
        self._update_kpi_strip()
        SCADA2DRenderer.draw_plant_scada(self)

    # -------------------------------------------------------------------------
    # REAL-TIME ANIMATION & ISA-101 ALARM BLINK TIMERS
    # -------------------------------------------------------------------------
    def _alarm_blink_loop(self):
        self.blink_phase = not self.blink_phase
        if self.engine.current_alarm["level"] == "CRITICAL":
            SCADA2DRenderer.draw_plant_scada(self)
        if self.winfo_exists():
            self._blink_after_id = self.after(400, self._alarm_blink_loop)

    def _animation_loop(self):
        if self.simulating:
            dt = 0.50 * self.sim_speed
            self.engine.step_dt(dt)

            mins = int(self.engine.t_actual // 60)
            secs = self.engine.t_actual % 60
            self.lbl_clock.config(text=f"t = {mins:02d}:{secs:04.1f} [Continuous]")

            self._update_kpi_strip()
            SCADA2DRenderer.draw_plant_scada(self)

        if self.winfo_exists():
            self._anim_after_id = self.after(50, self._animation_loop)

    def _on_close(self):
        self.simulating = False
        for aid in (self._anim_after_id, self._blink_after_id, self._toast_after_id):
            if aid is not None:
                try:
                    self.after_cancel(aid)
                except Exception:
                    pass
        self._anim_after_id = None
        self._blink_after_id = None
        self._toast_after_id = None
        self.destroy()


# =============================================================================
# MODULE 6: AUTOMATED VERIFICATION & VALIDATION SUITE (--test) & ENTRY POINT
# =============================================================================

def run_automated_tests(source_file=None):
    """
    Comprehensive Verification & Validation (V&V) suite for the 1,000 L English SCADA Digital Twin:
    1. AST & Code Hygiene: 2D exclusivity, clean single-header structure, zero university/Spanish remnants.
    2. Fixed 1,000 L ASME CSTR Geometry: D_T = 89 cm, H_T = 160 cm, 600 L hold-up = 96.5 cm, 63.5 cm freeboard.
    3. Full P&ID Tag Alignment & Valve Spacing (FCV-101A / FCV-101B >= 75 px).
    4. Continuous ODE Steady State, All 5 Fault Scenarios, TTF Alarms & 1-Click SCADA Mitigation.
    5. Tkinter Dark Workbench, 5-Card KPI Strip, Telemetry Toggle, Animated Flow Phase, Sandbox & Hitboxes.
    """
    print("=" * 82)
    print("RUNNING AUTOMATED VERIFICATION & VALIDATION SUITE — 1,000 L CSTR SCADA DIGITAL TWIN")
    print("=" * 82)

    # -------------------------------------------------------------------------
    # TEST 1: AST 2D EXCLUSIVITY, CLEAN STRUCTURE & UNIVERSAL FRAMING
    # -------------------------------------------------------------------------
    print("\n[TEST 1] Verifying AST 2D exclusivity, clean imports, and universal English framing...")
    if source_file and os.path.exists(source_file):
        with open(source_file, "r", encoding="utf-8", errors="replace") as f:
            src = f.read()

        tree = ast.parse(src)
        defined_classes = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
        imported_modules = []
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                for alias in n.names:
                    imported_modules.append(alias.name)
            elif isinstance(n, ast.ImportFrom) and n.module:
                imported_modules.append(n.module)

        assert "VentanaGraficas1D" not in defined_classes
        assert "ModalEscalamientoIndustrial" not in defined_classes
        assert not any("mplot3d" in m for m in imported_modules), "Unexpected 3D import found"
        coding_lines = [ln for ln in src.splitlines() if ln.strip() == "# -*- coding:" + " utf-8 -*-"]
        assert len(coding_lines) == 1, f"Duplicate concatenated file headers found: {len(coding_lines)}"
        app_src = src.split("def run_automated_tests")[0]
        forbidden_refs = ("UT" + "TT", "Tula-" + "Tepeji", "Integradora" + " II", "Ronda " + "1", "Ronda " + "2")
        for bad in forbidden_refs:
            assert bad not in app_src, f"Forbidden classroom/institutional reference found: {bad}"
        print("  -> AST & framing check passed: 2D-only, single clean header, zero classroom references. [OK]")

    # -------------------------------------------------------------------------
    # TEST 2: FIXED 1,000 L ASME CSTR GEOMETRY
    # -------------------------------------------------------------------------
    print("\n[TEST 2] Verifying fixed 1,000 L ASME BPV CSTR geometry (H/D = 1.8)...")
    geom = IndustrialCSTRGeometry()
    assert geom.V_nom_L == 1000.0
    assert math.isclose(geom.D_T, 0.89, rel_tol=1e-3)
    assert math.isclose(geom.H_total, 1.60, rel_tol=1e-3)
    assert math.isclose(geom.A_trans, 0.622, abs_tol=0.005)

    h_liq_cm = geom.liquid_height_cm(600.0)
    freeboard_cm = (geom.H_total * 100.0) - h_liq_cm
    assert 95.0 < h_liq_cm < 98.0, f"Unexpected 600 L liquid height: {h_liq_cm:.1f} cm"
    assert 62.0 < freeboard_cm < 65.0, f"Unexpected headspace freeboard: {freeboard_cm:.1f} cm"
    print(f"  -> CSTR 1,000 L: D = {geom.D_T*100:.1f} cm, H = {geom.H_total*100:.1f} cm, A_cs = {geom.A_trans:.3f} m²")
    print(f"  -> Steady hold-up (600 L): Liquid = {h_liq_cm:.1f} cm, Foam freeboard = {freeboard_cm:.1f} cm. [OK]")

    # -------------------------------------------------------------------------
    # TEST 3: CONTINUOUS ODE STEADY STATE, ALL 5 FAULTS & TTF MITIGATION
    # -------------------------------------------------------------------------
    print("\n[TEST 3] Verifying continuous ODE physics, 5 fault scenarios, TTF alarms & mitigation...")
    eng = ContinuousPlantSimulationEngine(V_nominal_L=1000.0, operating_mode="PARALLEL")

    for _ in range(240):
        eng.step_dt(0.5)
    assert 1180.0 <= eng.co2_flujo_total_L_min <= 1260.0, f"CO2 out of range: {eng.co2_flujo_total_L_min:.1f}"
    assert 598.0 <= eng.r_a_V_liq <= 602.0, f"R-101A hold-up drift: {eng.r_a_V_liq:.1f}"
    assert 598.0 <= eng.r_b_V_liq <= 602.0, f"R-101B hold-up drift: {eng.r_b_V_liq:.1f}"
    assert eng.current_alarm["level"] == "NORMAL"
    print(f"  -> 120 s steady state: FI-103 CO2 = {eng.co2_flujo_total_L_min:.1f} L/min, V_A = {eng.r_a_V_liq:.1f} L, V_B = {eng.r_b_V_liq:.1f} L. [OK]")

    # Fault 1: Acid Concentration Spike -> CRITICAL on R-101A
    eng.inject_fault_scenario("ACID_SPIKE")
    eng.step_dt(1.0)
    assert eng.co2_flujo_total_L_min <= 1260.0
    assert eng.r_a_conv < 0.85 and eng.r_a_pH < 6.0
    assert eng.current_alarm["level"] == "CRITICAL" and eng.current_alarm["unit"] == "R-101A"
    assert eng.current_alarm["ttf_s"] is not None and eng.current_alarm["ttf_s"] <= 45
    print(f"  -> Acid Concentration Spike: [{eng.current_alarm['level']}] TTF = {eng.current_alarm['ttf_s']} s | {eng.current_alarm['message']}")

    # Fault 2: Wet NaHCO3 (82%) -> CRITICAL acid breakthrough
    eng.reset_plant()
    eng.inject_fault_scenario("WET_BICARBONATE")
    eng.step_dt(1.0)
    assert eng.current_alarm["level"] == "CRITICAL" and eng.current_alarm["unit"] in ("R-101A", "R-101B")
    print(f"  -> Wet NaHCO3 (82%): [{eng.current_alarm['level']}] TTF = {eng.current_alarm['ttf_s']} s | {eng.current_alarm['message']}")

    # Fault 3: Foam Surge -> CRITICAL foam overflow -> Mitigated via FCV-101A & FCV-101B
    eng.reset_plant()
    eng.inject_fault_scenario("FOAM_SURGE")
    eng.step_dt(0.5)
    assert eng.current_alarm["level"] == "CRITICAL" and "FOAM OVERFLOW" in eng.current_alarm["message"]
    eng.dose_ethanol_marangoni("A")
    eng.dose_ethanol_marangoni("B")
    assert eng.current_alarm["level"] == "NORMAL", f"FCV-101A/B failed to clear foam alarm: {eng.current_alarm}"
    print("  -> Foam Surge triggered CRITICAL & mitigated via FCV-101A / FCV-101B. [OK]")

    # Fault 4: Pinch Steam Loss -> Preventive WARNING on E-101 (45 < TTF <= 180 s)
    eng.reset_plant()
    eng.inject_fault_scenario("PINCH_STEAM_LOSS")
    eng.step_dt(1.0)
    assert eng.current_alarm["level"] == "WARNING" and eng.current_alarm["unit"] == "E-101"
    assert 45 < eng.current_alarm["ttf_s"] <= 180
    print(f"  -> Pinch Steam Loss: [{eng.current_alarm['level']}] TTF = {eng.current_alarm['ttf_s']} s | {eng.current_alarm['message']}")

    # Fault 5: Clogged Pulp Filter -> F-101 alarm
    eng.reset_plant()
    eng.inject_fault_scenario("CLOGGED_FILTER")
    eng.step_dt(1.0)
    assert eng.current_alarm["unit"] == "F-101"
    print(f"  -> Clogged Pulp Filter: [{eng.current_alarm['level']}] TTF = {eng.current_alarm['ttf_s']} s | {eng.current_alarm['message']}")

    # Discharge block valves XV-101A & XV-101B closed -> 0.0 kg/h downstream & vessel level rise
    eng.reset_plant()
    eng.operations["xv_101a"] = False
    eng.operations["xv_101b"] = False
    eng.step_dt(1.0)
    assert eng.cr101_tasa_cristales_kg_h == 0.0 and eng.e101_tasa_evap_kg_h == 0.0
    assert eng.current_alarm["level"] == "CRITICAL"
    v0 = eng.r_a_V_liq
    for _ in range(16):
        eng.step_dt(1.0)
    assert eng.r_a_V_liq > v0, "R-101A should accumulate liquid when XV-101A is closed with P-101 ON"
    print("  -> Automated block valves XV-101A/B interlock & inventory accumulation verified. [OK]")

    # -------------------------------------------------------------------------
    # TEST 4 & 5: TKINTER UI, FULL P&ID TAG HITBOXES, SANDBOX & MITIGATION CLICKS
    # -------------------------------------------------------------------------
    print("\n[TEST 4] Verifying Tkinter workbench, P&ID tag synchronization, KPI strip & hitboxes...")
    app = IndustrialSCADADigitalTwinApp(V_nominal_L=1000.0)
    app.withdraw()
    app.update_idletasks()

    # Check required synchronized tags in registered SCADA hitboxes
    hb_map = {hb["tag"]: hb for hb in app.hitboxes}
    required_tags = {
        "ALARM-BEACON", "TK-103", "P-104", "PCV-101", "FCV-101A", "FCV-101B",
        "TK-101", "P-101", "TK-102", "P-102", "F-101", "HV-102",
        "S-101", "SC-101", "RV-101A", "RV-101B",
        "R-101A", "R-101B", "TV-101",
        "FI-103", "V-101", "LIC-101", "TIC-101", "LIC-102", "TI-102",
        "XV-101A", "XV-101B", "I-101", "P-103", "E-101", "ST-101", "CR-101", "HV-103",
    }
    missing = required_tags - set(hb_map.keys())
    assert not missing, f"Missing synchronized P&ID tags on SCADA canvas: {missing}"
    for legacy_tag in ("FIT-103", "TIC-102", "HV-101A", "HV-101B", "B-ETANOL", "FILTRO", "SILO-101", "TRAMPA-T"):
        assert legacy_tag not in hb_map, f"Legacy unsynchronized tag still present: {legacy_tag}"

    fcv_sep = hb_map["FCV-101B"]["cx"] - hb_map["FCV-101A"]["cx"]
    assert fcv_sep >= 75, f"Insufficient horizontal separation between FCV-101A and FCV-101B: {fcv_sep} px"
    print(f"  -> All {len(required_tags)} synchronized P&ID tags verified; FCV-101A/B spacing = {fcv_sep:.0f} px (>= 75 px). [OK]")

    # Verify animated pipe phase advances & Show-All telemetry renders cleanly
    phase_0 = app.engine.pipe_flow_phase
    app.engine.step_dt(0.5, update_clock=True)
    assert not math.isclose(app.engine.pipe_flow_phase, phase_0), "Pipe dash phase did not advance"
    app.toggle_telemetry_display()
    assert app.show_all_telemetry is True
    app.toggle_telemetry_display()
    assert app.show_all_telemetry is False

    # Verify operating mode switches & 5 KPI cards
    for mode_key in ("CAMPAIGN_A", "CAMPAIGN_B", "PARALLEL"):
        app.set_plant_mode(mode_key)
        assert app.engine.operating_mode == mode_key
    assert len(app.kpi_cards) == 5

    # Verify 1-click SCADA mitigation of faults via equipment hitboxes
    app._inject_fault("ACID_SPIKE")
    assert app.engine.current_alarm["level"] == "CRITICAL"
    app._handle_component_click("I-101")
    assert app.engine.current_alarm["level"] == "NORMAL", "Clicking I-101 did not clear Acid Spike alarm"

    app._inject_fault("WET_BICARBONATE")
    assert app.engine.current_alarm["level"] == "CRITICAL"
    app._handle_component_click("I-101")
    assert app.engine.current_alarm["level"] == "NORMAL", "Clicking I-101 did not clear Wet NaHCO3 alarm"

    app._inject_fault("CLOGGED_FILTER")
    assert app.engine.current_alarm["unit"] == "F-101"
    app._handle_component_click("F-101")
    assert app.engine.current_alarm["level"] == "NORMAL", "Clicking F-101 did not clear Clogged Filter alarm"

    app._inject_fault("PINCH_STEAM_LOSS")
    assert app.engine.current_alarm["level"] == "WARNING"
    app._handle_component_click("TV-101")
    assert app.engine.current_alarm["level"] == "NORMAL", "Clicking TV-101 did not mitigate Pinch Steam Loss"

    app._inject_fault("FOAM_SURGE")
    assert app.engine.current_alarm["level"] == "CRITICAL"
    app._handle_component_click("FCV-101A")
    app._handle_component_click("FCV-101B")
    assert app.engine.current_alarm["level"] == "NORMAL", "Clicking FCV-101A/B did not clear Foam Surge"
    app.restore_nominal_conditions()

    # Verify normal manual toggling across pumps & valves
    ops = app.engine.operations
    for tag, key in [
        ("P-101", "p_101_on"), ("P-102", "p_102_on"), ("P-103", "p_103_on"), ("P-104", "p_104_on"),
        ("RV-101A", "rv_101a_on"), ("RV-101B", "rv_101b_on"),
        ("XV-101A", "xv_101a"), ("XV-101B", "xv_101b"),
        ("HV-103", "hv_103"), ("TV-101", "tv_101_open"), ("PCV-101", "pcv_101_on"),
    ]:
        before = ops[key]
        app._handle_component_click(tag)
        assert ops[key] is (not before), f"Click on {tag} did not toggle {key}"
        app._handle_component_click(tag)
        assert ops[key] is before

    # Verify non-blocking Checkpoint, +5 min Predictive Sandbox Modal & Revert
    app.save_checkpoint()
    assert "Checkpoint saved" in app.lbl_toast.cget("text")
    app._inject_fault("ACID_SPIKE")
    modal = app.open_predictive_sandbox()
    app.update_idletasks()
    assert modal.winfo_exists()
    modal._revert_and_close()
    assert math.isclose(app.engine.disturbances["conc_ac_pv_a"], 5.0, abs_tol=1e-3)
    assert "Reverted" in app.lbl_toast.cget("text")

    app._on_close()
    print("  -> Interactive SCADA hitboxes, 1-click fault mitigations, KPI strip & Sandbox verified. [OK]")

    print("\n" + "=" * 82)
    print("ALL AUTOMATED V&V CHECKS PASSED SUCCESSFULLY (ZERO ERRORS)")
    print("=" * 82)
    return True


def _export_scada_previews(out_dir):
    """Exports high-DPI SCADA canvas snapshots for visual layout inspection."""
    os.makedirs(out_dir, exist_ok=True)
    app = IndustrialSCADADigitalTwinApp(V_nominal_L=1000.0)
    app.withdraw()
    app.simulating = True
    app.engine.step_dt(3.5, update_clock=True)
    app._update_kpi_strip()

    # 1. Clean On-Demand ISA-101 view
    SCADA2DRenderer.draw_plant_scada(app)
    app.canvas.draw()
    p1 = os.path.join(out_dir, "scada_on_demand.png")
    app.fig.savefig(p1, dpi=150, facecolor=app.fig.get_facecolor())

    # 2. Full Show-All Telemetry view
    app.toggle_telemetry_display()
    app.canvas.draw()
    p2 = os.path.join(out_dir, "scada_show_all.png")
    app.fig.savefig(p2, dpi=150, facecolor=app.fig.get_facecolor())

    # 3. Critical Alarm + Detail Drawer + Foam Surge view
    app.toggle_telemetry_display()
    app._inject_fault("FOAM_SURGE")
    app.blink_phase = True
    app.show_alarm_detail = True
    SCADA2DRenderer.draw_plant_scada(app)
    app.canvas.draw()
    p3 = os.path.join(out_dir, "scada_critical_alarm.png")
    app.fig.savefig(p3, dpi=150, facecolor=app.fig.get_facecolor())

    app._on_close()
    print(f"Exported SCADA previews:\n  - {p1}\n  - {p2}\n  - {p3}")


def main():
    if "--test" in sys.argv:
        ok = run_automated_tests(source_file=os.path.abspath(__file__))
        sys.exit(0 if ok else 1)

    if "--export-previews" in sys.argv:
        idx = sys.argv.index("--export-previews")
        target_dir = sys.argv[idx + 1] if (idx + 1) < len(sys.argv) else "."
        _export_scada_previews(target_dir)
        sys.exit(0)

    app = IndustrialSCADADigitalTwinApp(V_nominal_L=1000.0)
    app.mainloop()


if __name__ == "__main__":
    main()
