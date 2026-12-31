"""Federal checks. Expected amounts are those printed in the IRS and CMS documents cited in
data/federal.json, not values computed by this app."""
import itertools
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import engine

BASE = dict(
    ira_h_init=2000000, ira_w_init=0, roth_init=0, brokerage_init=0, retire_year=2026, sim_years=1,
    h_age_at_retire=64, w_age_at_retire=64, tax_status="MFJ", roth_conv=0, annual_ltcg=0,
    annual_expense=100000, qd_perc=0.8, taxable_div_in=0, taxable_bond_in=0, muni_int_in=0, last_salary=0,
    ss_h_monthly=0, ss_h_start=2026, ss_w_monthly=0, ss_w_start=2040,
    ira_growth=0, roth_growth=0, broker_growth=0, inflation_rate=0, lang="English",
)


def year_one(**overrides):
    return engine.calculate_roadmap(**{**BASE, **overrides}).iloc[0]


def tax(ordinary, year, status="MFJ", gains=0, agi=0, investment=0):
    return engine.calculate_comprehensive_tax(
        ordinary, gains, agi, investment, engine.get_federal_params(year, status))


class PublishedFigures(unittest.TestCase):
    def test_tax_at_bracket_tops_matches_rev_proc(self):
        cases = [
            (512450, 2026, "MFJ", 116896), (768700, 2026, "MFJ", 206583.50),
            (256225, 2026, "Single", 58448), (640600, 2026, "Single", 192979.25),
            (529100, 2027, "MFJ", 120698), (793650, 2027, "MFJ", 213290.50),
            (264550, 2027, "Single", 60349), (661375, 2027, "Single", 199237.75),
            (396825, 2027, "MFS", 106645.25),
        ]
        for income, year, status, expected in cases:
            with self.subTest(income=income, year=year, status=status):
                self.assertAlmostEqual(tax(income, year, status), expected, places=2)

    def test_irmaa_tiers(self):
        cases = [
            (218000, 2026, "MFJ", 0, 0), (218001, 2026, "MFJ", 1, 81.20 + 14.50),
            (749999, 2026, "MFJ", 4, 446.30 + 83.30), (750000, 2026, "MFJ", 5, 487.00 + 91.00),
            (150000, 2027, "Single", 2, 209.40 + 39.70), (112001, 2027, "MFS", 4, 460.60 + 88.30),
        ]
        for magi, year, status, tier, monthly in cases:
            with self.subTest(magi=magi, year=year, status=status):
                got_tier, annual = engine.get_irmaa_surcharge(magi, engine.get_federal_params(year, status), 1)
                self.assertEqual(got_tier, tier)
                self.assertAlmostEqual(annual, monthly * 12, places=2)

    def test_years_after_the_table_are_indexed_but_niit_is_not(self):
        last = max(engine.FEDERAL_PARAMS)
        now, later = (engine.get_federal_params(y, "MFJ", 0.03) for y in (last, last + 2))
        self.assertAlmostEqual(later["std_deduction"], now["std_deduction"] * 1.03 ** 2)
        self.assertEqual(later["niit_threshold"], 250000)


class TaxRules(unittest.TestCase):
    def test_niit_applies_to_investment_income_only(self):
        self.assertEqual(tax(400000, 2026, agi=400000, investment=0), tax(400000, 2026))
        expected = (300000 - 98900) * 0.15 + 50000 * 0.038
        self.assertAlmostEqual(tax(0, 2026, gains=300000, agi=300000, investment=300000), expected, places=2)

    def test_muni_interest_counts_for_irmaa_only(self):
        kwargs = dict(annual_expense=0, last_salary=210000, h_age_at_retire=66, w_age_at_retire=66)
        plain, muni = year_one(**kwargs), year_one(**kwargs, muni_int_in=20000)
        self.assertEqual((plain["irmaa_tier"], muni["irmaa_tier"]), (0, 1))
        self.assertEqual(plain["OUT: Fed Tax"], muni["OUT: Fed Tax"])
        self.assertEqual(plain["Fed OBBBA"], muni["Fed OBBBA"])

    def test_taxable_social_security(self):
        self.assertEqual(engine.calculate_taxable_ss(24000, 20000, "MFJ"), 0)
        self.assertEqual(engine.calculate_taxable_ss(24000, 28000, "MFJ"), 4000)
        self.assertEqual(engine.calculate_taxable_ss(24000, 200000, "MFJ"), 0.85 * 24000)

    def test_unused_deduction_offsets_gains(self):
        # 131,100 of gains less the 32,200 deduction is exactly the top of the 0% bracket.
        self.assertAlmostEqual(year_one(annual_expense=0, annual_ltcg=131100)["OUT: Fed Tax"], 0)

    def test_rmd_age_uses_birth_year(self):
        # Age 73 in 2032 means born 1959 (RMDs at 73); age 73 in 2033 means born 1960 (at 75).
        self.assertGreater(year_one(retire_year=2032, h_age_at_retire=73)["INPUT: RMDs"], 0)
        self.assertEqual(year_one(retire_year=2033, h_age_at_retire=73)["INPUT: RMDs"], 0)


class IraWithdrawals(unittest.TestCase):
    def test_withdrawal_taxed_like_equal_conversion_and_cash_balances(self):
        grid = itertools.product((60, 68, 78), (0, 3000), (0, 60000), (0, 20000), (60000, 250000), ("MFJ", "Single", "MFS"))
        checked = 0
        for age, ss, gains, muni, expense, status in grid:
            case = dict(h_age_at_retire=age, w_age_at_retire=age, ss_h_monthly=ss, annual_ltcg=gains,
                        brokerage_init=gains, muni_int_in=muni, annual_expense=expense, tax_status=status)
            spent = year_one(**case, withdrawal_strategy="ira_first")
            ira = spent["raw_ira_income"]
            if ira <= spent["raw_rmd"]:
                continue
            checked += 1
            with self.subTest(**case):
                self.assertAlmostEqual(ira + ss * 12 + gains + muni, spent["raw_outflow"], delta=0.05)
                if age < 73:
                    # The Roth pays the conversion's own tax, so no extra IRA money is withdrawn.
                    conv = year_one(**{**case, "annual_expense": 0, "roth_init": 1000000},
                                    conv_override=ira, withdrawal_strategy="roth_first")
                    self.assertAlmostEqual(spent["OUT: Fed Tax"], conv["OUT: Fed Tax"], delta=0.05)
                    self.assertEqual(spent["irmaa_tier"], conv["irmaa_tier"])
        self.assertGreater(checked, 50)

    def test_cannot_withdraw_more_than_the_ira_holds(self):
        row = year_one(ira_h_init=50000, h_age_at_retire=78, w_age_at_retire=78)
        self.assertAlmostEqual(row["raw_ira_income"], 50000, places=2)
        self.assertEqual(row["IRA Bal"], 0)


if __name__ == "__main__":
    unittest.main()
