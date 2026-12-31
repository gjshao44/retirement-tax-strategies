import streamlit as st
import pandas as pd
import numpy as np
import json
import os
from config import LANG_MAP

def get_survival_prob(age):
    # Simplified lookup based on actuarial trends (prob of survival for one individual)
    # Returns 1.0 until age 65, then declines
    if age < 65: return 1.0
    if age >= 100: return 0.05
    # Approximate mortality curve (roughly 1% drop per year starting at 65)
    return max(0.05, 1.0 - (age - 65) * 0.02)

def get_rmd_divisor(age, rmd_start_age=73):
    if age < rmd_start_age: return 0.0
    table = {
        73: 26.5, 74: 25.5, 75: 24.6, 76: 23.7, 77: 22.9, 78: 22.0, 79: 21.1,
        80: 20.2, 81: 19.4, 82: 18.5, 83: 17.7, 84: 16.8, 85: 16.0, 86: 15.2,
        87: 14.4, 88: 13.7, 89: 12.9, 90: 12.2, 91: 11.5, 92: 10.8, 93: 10.1,
        94: 9.5, 95: 8.9, 96: 8.4, 97: 7.8, 98: 7.3, 99: 6.8, 100: 6.4
    }
    return table.get(age, max(1.0, 6.4 - (age - 100) * 0.4))

# --- 2. FEDERAL TAX PARAMETERS ---
# The figures live in data/federal.json (one block per tax year, with sources). The app's display
# tables read them through get_federal_params too, so a yearly update only touches that file.
def load_federal_params():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "federal.json")
    with open(path) as f:
        raw = json.load(f)
    years = {}
    for year, block in raw["years"].items():
        parsed = {
            status: {
                "brackets": [(float("inf") if limit is None else limit, pct / 100) for limit, pct in block[status]["brackets"]],
                "ltcg": tuple(block[status]["ltcg_limits"]),
                "std_deduction": block[status]["std_deduction"],
                "age65_deduction": block[status]["age65_deduction"],
                "irmaa": [tuple(tier) for tier in block[status]["irmaa_thresholds"]],
            }
            for status in ("MFJ", "Single", "MFS")
        }
        parsed["irmaa_monthly"] = [b + d for b, d in zip(block["irmaa_part_b_monthly"], block["irmaa_part_d_monthly"])]
        years[int(year)] = parsed
    return years, raw["niit_thresholds"]

FEDERAL_PARAMS, NIIT_THRESHOLDS = load_federal_params()

def get_federal_params(year, status, inflation_rate=0.0):
    """Federal parameters for one tax year and filing status. Published years are used as-is;
    later years are projected from the last published year; earlier years use the first."""
    first, last = min(FEDERAL_PARAMS), max(FEDERAL_PARAMS)
    base_year = int(min(max(year, first), last))
    f = (1 + inflation_rate) ** max(0, year - last)
    p = FEDERAL_PARAMS[base_year][status]
    return {
        "brackets": [(limit * f, rate) for limit, rate in p["brackets"]],
        "ltcg": tuple(limit * f for limit in p["ltcg"]),
        "std_deduction": p["std_deduction"] * f,
        "age65_deduction": p["age65_deduction"] * f,
        "irmaa": [(threshold * f, tier) for threshold, tier in p["irmaa"]],
        "irmaa_monthly": [amt * f for amt in FEDERAL_PARAMS[base_year]["irmaa_monthly"]],
        "niit_threshold": NIIT_THRESHOLDS[status],
    }

def get_standard_deduction(params, status, age_h, age_w):
    """Standard deduction plus the age-65 addition (both spouses count only on a joint return)."""
    num_65 = (1 if age_h >= 65 else 0) + (1 if status == "MFJ" and age_w >= 65 else 0)
    return params["std_deduction"] + num_65 * params["age65_deduction"]

def get_irmaa_surcharge(magi, params, num_on_medicare):
    """Returns (tier, annual Part B + Part D surcharge). Simplification: uses the current year's
    MAGI, whereas Medicare actually looks back two years."""
    tier = 0
    for threshold, t in params["irmaa"]:
        # The top tier starts AT its threshold; the others start above it.
        if magi > threshold or (t == 5 and magi >= threshold):
            tier = t
    if tier == 0:
        return 0, 0
    return tier, params["irmaa_monthly"][tier - 1] * 12 * num_on_medicare

# --- 3. CORE CALCULATORS ---
def calculate_comprehensive_tax(ordinary_taxable, qd_ltcg_total, agi, investment_income, params):
    """Ordinary + capital gains + NIIT. `agi` excludes muni interest. `investment_income` is
    dividends, taxable interest and gains only: IRA withdrawals, Roth conversions, salary and
    Social Security are not net investment income (IRC 1411)."""
    ord_tax = 0
    prev_limit = 0
    for limit, rate in params["brackets"]:
        taxable_in_bracket = min(ordinary_taxable, limit) - prev_limit
        if taxable_in_bracket <= 0:
            break
        ord_tax += taxable_in_bracket * rate
        prev_limit = limit

    zero_limit, fifteen_limit = params["ltcg"]
    ltcg_in_zero = max(0, min(qd_ltcg_total, zero_limit - ordinary_taxable))
    ltcg_in_fifteen = max(0, min(qd_ltcg_total - ltcg_in_zero, fifteen_limit - max(ordinary_taxable, zero_limit)))
    ltcg_in_twenty = max(0, qd_ltcg_total - ltcg_in_zero - ltcg_in_fifteen)
    ltcg_tax = (ltcg_in_fifteen * 0.15) + (ltcg_in_twenty * 0.20)

    tax_niit = max(0, min(investment_income, agi - params["niit_threshold"])) * 0.038

    return ord_tax + ltcg_tax + tax_niit

def calculate_taxable_ss(total_ss, other_income, status):
    """Taxable part of Social Security. `other_income` includes muni interest. The thresholds
    are statutory and never inflation-indexed."""
    base, upper, tier1_max = (32000, 44000, 6000) if status == "MFJ" else (25000, 34000, 4500)
    combined_income = other_income + 0.5 * total_ss
    if combined_income <= base:
        return 0
    if combined_income <= upper:
        return min(0.5 * total_ss, 0.5 * (combined_income - base))
    return min(0.85 * total_ss, min(tier1_max, 0.5 * total_ss) + 0.85 * (combined_income - upper))

@st.cache_data
def calculate_roadmap(
    ira_h_init, ira_w_init, roth_init, brokerage_init,
    retire_year, sim_years, h_age_at_retire, w_age_at_retire,
    tax_status, roth_conv, annual_ltcg, annual_expense, qd_perc,
    taxable_div_in, muni_int_in, last_salary,
    ss_h_monthly, ss_h_start, ss_w_monthly, ss_w_start,
    ira_growth, roth_growth, broker_growth, inflation_rate,
    lang, withdrawal_strategy="tax_efficient", taxable_bond_in=0,
    conv_override=None, ltcg_override=None, horizon_override=None,
    ss_start_h=None, ss_start_w=None, conv_stop_age_override=None,
    growth_sequence=None
    ):
    t_internal = LANG_MAP[lang]
    rows = []
    cur_ira_h, cur_ira_w = ira_h_init, ira_w_init
    cur_roth, cur_brokerage = roth_init, brokerage_init
    oom_triggered = False    
    conversion_already_stopped = False

    sim_roth_conv = conv_override if conv_override is not None else roth_conv
    sim_annual_ltcg = ltcg_override if ltcg_override is not None else annual_ltcg
    sim_horizon = horizon_override if horizon_override is not None else sim_years
    actual_ss_h_start = ss_start_h if ss_start_h is not None else ss_h_start
    actual_ss_w_start = ss_start_w if ss_start_w is not None else ss_w_start

    birth_year_h = retire_year - h_age_at_retire
    birth_year_w = retire_year - w_age_at_retire
    rmd_age_h = 75 if birth_year_h >= 1960 else 73
    rmd_age_w = 75 if birth_year_w >= 1960 else 73

    sim_conv_stop_age = conv_stop_age_override if conv_stop_age_override is not None else min(rmd_age_h, rmd_age_w)

    for i in range(int(sim_horizon)):
        year = retire_year + i
        age_h, age_w = h_age_at_retire + i, w_age_at_retire + i
        inf_factor = (1 + inflation_rate) ** i
        params = get_federal_params(year, tax_status, inflation_rate)
        ev = []
        
        # Survival Probabilities
        prob_h = get_survival_prob(age_h)
        prob_w = get_survival_prob(age_w)
        joint_survival = 1 - ((1 - prob_h) * (1 - prob_w))

        if year == retire_year: ev.append(t_internal["event_retire"])
        if age_h == 65: ev.append(t_internal["event_hmed"])
        if age_w == 65: ev.append(t_internal["event_wmed"])
        if age_h == rmd_age_h: ev.append(t_internal["event_hrmd"])
        if age_w == rmd_age_w: ev.append(t_internal["event_wrmd"])

        active_conversion = min(sim_roth_conv, cur_ira_h + cur_ira_w)
        stop_reason = ""
        
        if age_h >= sim_conv_stop_age or age_w >= sim_conv_stop_age:
            active_conversion = 0
            stop_reason = "Target Age Reached" if conv_stop_age_override else "RMD Start"
        elif (cur_ira_h + cur_ira_w) <= 1000 and sim_roth_conv > 0:
            active_conversion = 0
            stop_reason = "IRA Depleted"

        if active_conversion == 0 and not conversion_already_stopped and sim_roth_conv > 0:
            ev.append(f"{t_internal['event_roth_stop']} ({stop_reason})")
            conversion_already_stopped = True

        divisor_h = get_rmd_divisor(age_h, rmd_age_h)
        divisor_w = get_rmd_divisor(age_w, rmd_age_w)
        rmd_h = (cur_ira_h / divisor_h) if divisor_h > 0 else 0
        rmd_w = (cur_ira_w / divisor_w) if divisor_w > 0 else 0
        total_rmd = rmd_h + rmd_w
        salary = last_salary if year == retire_year else 0
        h_ss = (ss_h_monthly * 12 * inf_factor) if year >= actual_ss_h_start else 0
        w_ss = (ss_w_monthly * 12 * inf_factor) if year >= actual_ss_w_start else 0
        total_ss = h_ss + w_ss
        
        qual_div = taxable_div_in * qd_perc
        # Taxable bond interest is always ordinary income -- never eligible for qualified rates.
        ord_div = taxable_div_in * (1 - qd_perc) + taxable_bond_in

        qd_ltcg_total = qual_div + sim_annual_ltcg
        investment_income = qd_ltcg_total + ord_div
        # A Single/MFS return covers one person, matching the age-65 deduction.
        num_on_medicare = (1 if age_h >= 65 else 0) + (1 if tax_status == "MFJ" and age_w >= 65 else 0)
        num_seniors_over_65 = (1 if age_h >= 65 else 0) + (1 if age_w >= 65 else 0)
        std_deduct = get_standard_deduction(params, tax_status, age_h, age_w)

        def _tax_picture(extra_ira):
            """Full-year tax with `extra_ira` of spending withdrawals on top of RMDs and conversions.
            Everything income-dependent is recomputed: taxable SS, deductions, NIIT and IRMAA.
            Returns (magi, fed_tax, irmaa_tier, irmaa_surcharge, obbba_deduct)."""
            ira_ordinary = active_conversion + total_rmd + extra_ira
            taxable_ss = calculate_taxable_ss(
                total_ss, salary + ord_div + qd_ltcg_total + ira_ordinary + muni_int_in, tax_status)
            ordinary_gross = salary + ord_div + taxable_ss + ira_ordinary
            # AGI excludes muni interest; the MAGI used for IRMAA adds it back.
            agi = ordinary_gross + qd_ltcg_total
            magi = agi + muni_int_in
            obbba = calculate_obbba_senior_deduction(agi, tax_status, num_seniors_over_65, year)
            deductions = std_deduct + obbba
            # Deductions not used up by ordinary income reduce taxable capital gains.
            ord_taxable = max(0.0, ordinary_gross - deductions)
            gains_taxable = max(0.0, qd_ltcg_total - max(0.0, deductions - ordinary_gross))
            tax = calculate_comprehensive_tax(ord_taxable, gains_taxable, agi, investment_income, params)
            tier, surcharge = get_irmaa_surcharge(magi, params, num_on_medicare)
            return magi, tax, tier, surcharge, obbba

        magi, fed_tax, irmaa_tier, irmaa_surcharge, obbba_deduct = _tax_picture(0)

        target_expense = (annual_expense * inf_factor) + fed_tax + irmaa_surcharge       
        available_cash = total_ss + salary + taxable_div_in + taxable_bond_in + sim_annual_ltcg + muni_int_in + total_rmd
        shortfall = max(0, target_expense - available_cash)
        
        if shortfall > (cur_brokerage + (cur_ira_h + cur_ira_w) + cur_roth) and not oom_triggered:
            ev.append(t_internal["event_oom"])
            oom_triggered = True

        from_broker = 0
        ira_withdrawn = 0
        from_roth = 0

        def _withdraw_ira(need):
            """Withdraw enough from the IRA to cover `need` plus the tax and IRMAA it triggers."""
            nonlocal magi, fed_tax, irmaa_tier, irmaa_surcharge, obbba_deduct, target_expense
            # RMDs and conversions have already claimed part of this year's balance.
            ira_available = max(0, cur_ira_h + cur_ira_w - total_rmd - active_conversion)
            if need <= 0 or ira_available <= 0:
                return 0
            cost_before = fed_tax + irmaa_surcharge
            gross_needed = min(need, ira_available)
            for _ in range(50):
                _, test_tax, _, test_irmaa, _ = _tax_picture(gross_needed)
                updated = min(need + test_tax + test_irmaa - cost_before, ira_available)
                converged = abs(updated - gross_needed) < 0.01
                gross_needed = updated
                if converged:
                    break
            magi, fed_tax, irmaa_tier, irmaa_surcharge, obbba_deduct = _tax_picture(gross_needed)
            target_expense = (annual_expense * inf_factor) + fed_tax + irmaa_surcharge
            return gross_needed

        if withdrawal_strategy == "tax_efficient":
            from_broker = min(cur_brokerage, shortfall)
            cur_brokerage -= from_broker
            shortfall -= from_broker
            if shortfall > 0:
                ira_withdrawn = _withdraw_ira(shortfall)
                shortfall = max(0, target_expense - available_cash - from_broker - ira_withdrawn)
            from_roth = min(cur_roth, shortfall)
            cur_roth -= from_roth

        elif withdrawal_strategy == "ira_first":
            ira_withdrawn = _withdraw_ira(shortfall)
            shortfall = max(0, target_expense - available_cash - ira_withdrawn)
            from_broker = min(cur_brokerage, shortfall)
            cur_brokerage -= from_broker
            shortfall -= from_broker
            from_roth = min(cur_roth, shortfall)
            cur_roth -= from_roth

        elif withdrawal_strategy == "roth_first":
            from_roth = min(cur_roth, shortfall)
            cur_roth -= from_roth
            shortfall -= from_roth
            from_broker = min(cur_brokerage, shortfall)
            cur_brokerage -= from_broker
            shortfall -= from_broker
            if shortfall > 0:
                ira_withdrawn = _withdraw_ira(shortfall)

        elif withdrawal_strategy == "proportional":
            total_avail = cur_brokerage + (cur_ira_h + cur_ira_w) + cur_roth
            if total_avail > 0 and shortfall > 0:
                broker_frac = cur_brokerage / total_avail
                ira_frac = (cur_ira_h + cur_ira_w) / total_avail
                roth_frac = cur_roth / total_avail
                from_broker = min(cur_brokerage, shortfall * broker_frac)
                cur_brokerage -= from_broker
                from_roth = min(cur_roth, shortfall * roth_frac)
                cur_roth -= from_roth
                ira_need = shortfall * ira_frac
                if ira_need > 0:
                    ira_withdrawn = _withdraw_ira(ira_need)
                # Mop up any remaining shortfall from tax increase on IRA portion
                remaining = max(0, target_expense - available_cash - from_broker - ira_withdrawn - from_roth)
                if remaining > 0:
                    extra_b = min(cur_brokerage, remaining)
                    cur_brokerage -= extra_b
                    from_broker += extra_b
                    remaining -= extra_b
                    extra_r = min(cur_roth, remaining)
                    cur_roth -= extra_r
                    from_roth += extra_r

        # Realizing capital gains means selling brokerage assets; the sale proceeds
        # leave the account (any portion not spent is re-added below as surplus).
        cur_brokerage = max(0, cur_brokerage - sim_annual_ltcg)

        # Save surplus cash to the Brokerage account
        surplus = max(0, available_cash - target_expense)
        cur_brokerage += surplus

        # Deduct RMDs and other withdrawals from the Traditional IRA
        ira_total = cur_ira_h + cur_ira_w
        amt_to_deduct = total_rmd + ira_withdrawn + active_conversion
        if amt_to_deduct > ira_total:
            amt_to_deduct = ira_total
            
        if ira_total > 0:
            h_ratio = cur_ira_h / ira_total
            w_ratio = cur_ira_w / ira_total
            cur_ira_h -= h_ratio * amt_to_deduct
            cur_ira_w -= w_ratio * amt_to_deduct
        
        if growth_sequence is not None:
            yr_ira_g, yr_roth_g, yr_broker_g = growth_sequence[0][i], growth_sequence[1][i], growth_sequence[2][i]
        else:
            yr_ira_g, yr_roth_g, yr_broker_g = ira_growth, roth_growth, broker_growth
        cur_ira_h = max(0, cur_ira_h) * (1 + yr_ira_g)
        cur_ira_w = max(0, cur_ira_w) * (1 + yr_ira_g)
        yearly_roth_growth = cur_roth * yr_roth_g
        cur_roth = (cur_roth + active_conversion + yearly_roth_growth)
        cur_brokerage *= (1 + yr_broker_g)
        
        total_nw = cur_ira_h + cur_ira_w + cur_roth + cur_brokerage
        
        rows.append({
            "Year": year, "Ages": f"{age_h}/{age_w}", "INPUT: SS": total_ss, 
            "raw_div": taxable_div_in, "raw_bond": taxable_bond_in, "raw_muni": muni_int_in, "raw_cg": sim_annual_ltcg,
            "LEVER: Roth": active_conversion, "INPUT: RMDs": total_rmd, "OUT: MAGI": magi, "OUT: Fed Tax": fed_tax,
            "raw_outflow": target_expense, "Roth Bal": cur_roth, "IRA Bal": cur_ira_h + cur_ira_w, 
            "Brokerage": cur_brokerage, "Total Net Worth": total_nw,
            "Expected Net Worth": total_nw * joint_survival,
            "IRMAA": "✅ Safe" if irmaa_tier == 0 else f"🚩 Tier {irmaa_tier}",
            "irmaa_tier": irmaa_tier,
            "🚨 Important Events": ", ".join(ev), "raw_roth_yield": yearly_roth_growth, "raw_rmd": total_rmd,
            "Fed OBBBA": obbba_deduct,
            "raw_ira_income": total_rmd + ira_withdrawn + active_conversion,
        })
    return pd.DataFrame(rows)

def calculate_obbba_senior_deduction(agi, filing_status, num_seniors_over_65, year):
    """Calculates the phased-out OBBBA Senior Tax Deduction (temporary 2025-2028)."""
    if year > 2028:
        return 0.0  # Sunsets after 2028
    if num_seniors_over_65 == 0 or filing_status == "MFS":
        return 0.0
        
    if filing_status == "MFJ":
        threshold = 150000.0
    elif filing_status in ["Single", "HOH"]:
        threshold = 75000.0
        num_seniors_over_65 = min(num_seniors_over_65, 1)
    else:
        return 0.0

    excess_magi = max(0.0, agi - threshold)
    reduction_per_person = excess_magi * 0.06
    
    total_deduction = 0.0
    for _ in range(num_seniors_over_65):
        person_deduction = max(0.0, 6000.0 - reduction_per_person)
        total_deduction += person_deduction
        
    return round(total_deduction, 2)

