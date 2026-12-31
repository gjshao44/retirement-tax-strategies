"""State checks for enacted law that depends on the tax year."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import state_tax

STATES = state_tax.load_all_states()


def income_tax(state, year, ira=0, gains=0, status="MFJ"):
    income = dict(ira_income=ira, capital_gains=gains, federal_agi=ira + gains)
    return state_tax.compute_state_tax(STATES[state], status, 66, 66, income, tax_year=year)["income_tax"]


class StateTax(unittest.TestCase):
    def test_all_states_load(self):
        self.assertEqual(set(STATES), set(state_tax.STATE_ORDER))

    def test_north_carolina_rate_drops_in_2027(self):
        # 125,500 less the 25,500 joint deduction = 100,000 taxable.
        self.assertAlmostEqual(income_tax("NC", 2026, ira=125500), 3990)
        self.assertAlmostEqual(income_tax("NC", 2027, ira=125500), 3490)

    def test_washington_high_income_tax_starts_2028(self):
        self.assertEqual(income_tax("WA", 2027, ira=1500000), 0)
        self.assertAlmostEqual(income_tax("WA", 2028, ira=1500000), 49500)
        self.assertEqual(income_tax("WA", 2028, ira=1000000), 0)

    def test_washington_credits_capital_gains_excise(self):
        self.assertAlmostEqual(income_tax("WA", 2028, gains=2000000), income_tax("WA", 2027, gains=2000000))

    def test_california_joint_thresholds_are_double_single(self):
        tax = STATES["CA"]["income_tax"]
        single, joint = tax["brackets_single"]["value"], tax["brackets_mfj"]["value"]
        self.assertEqual([[2 * limit, rate] for limit, rate in single], joint)


if __name__ == "__main__":
    unittest.main()
