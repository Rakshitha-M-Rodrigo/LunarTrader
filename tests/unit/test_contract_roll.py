"""Unit tests for bot.utils.contract_roll — MNG contract roll utility."""

import unittest
from datetime import date

from bot.utils.contract_roll import (
    expiry_date,
    days_to_expiry,
    should_roll,
    next_contract_month,
)


class TestExpiryDate(unittest.TestCase):
    """expiry_date() returns the 3rd business day before the first of the delivery month."""

    def test_expiry_july_2025(self):
        """July 2025 delivery: first of month is 2025-07-01.
        Counting back 3 business days:
          2025-06-30 (Mon) = 1st
          2025-06-27 (Fri) = 2nd
          2025-06-26 (Thu) = 3rd
        """
        exp = expiry_date("202507")
        self.assertEqual(exp, date(2025, 6, 26))

    def test_expiry_february_2025(self):
        """February 2025 delivery: first of month is 2025-02-01 (Saturday).
        Counting back 3 business days from 2025-02-01:
          Since 2025-02-01 is Saturday, we start from the day before: 2025-01-31
          2025-01-31 (Fri) = 1st
          2025-01-30 (Thu) = 2nd
          2025-01-29 (Wed) = 3rd
        """
        exp = expiry_date("202502")
        # Validate it's a valid business day
        self.assertLess(exp, date(2025, 2, 1))
        self.assertLessEqual(exp.weekday(), 4, "Expiry should not fall on a weekend")

    def test_expiry_january_2026(self):
        """January 2026 delivery: expiry should be in December 2025."""
        exp = expiry_date("202601")
        self.assertEqual(exp.year, 2025)
        self.assertEqual(exp.month, 12)

    def test_expiry_december_2025(self):
        """December 2025 delivery: expiry should be in November 2025."""
        exp = expiry_date("202512")
        self.assertEqual(exp.year, 2025)
        self.assertEqual(exp.month, 11)

    def test_invalid_contract_month_raises(self):
        """Invalid contract_month raises ValueError."""
        with self.assertRaises(ValueError):
            expiry_date("20257")   # only 5 chars
        with self.assertRaises(ValueError):
            expiry_date("YYYYMM")  # not digits


class TestDaysToExpiry(unittest.TestCase):
    """days_to_expiry() returns the correct calendar-day delta."""

    def test_days_remaining_when_10_days_out(self):
        """If reference_date is 10 days before expiry, should return 10."""
        exp = expiry_date("202507")   # 2025-06-26
        ref = date(2025, 6, 16)       # 10 days before
        days = days_to_expiry("202507", reference_date=ref)
        self.assertEqual(days, (exp - ref).days)

    def test_days_negative_after_expiry(self):
        """After the expiry date, days_to_expiry is negative."""
        days = days_to_expiry("202507", reference_date=date(2025, 7, 1))
        self.assertLess(days, 0)

    def test_days_zero_on_expiry_day(self):
        """On the expiry day itself, days_to_expiry is 0."""
        exp = expiry_date("202507")
        days = days_to_expiry("202507", reference_date=exp)
        self.assertEqual(days, 0)

    def test_uses_today_by_default(self):
        """Without reference_date, the function runs without error."""
        # Just verify it returns an integer without raising
        days = days_to_expiry("202512")
        self.assertIsInstance(days, int)


class TestShouldRoll(unittest.TestCase):
    """should_roll() returns True within the roll window, False outside."""

    def test_roll_when_3_days_left_threshold_5(self):
        """3 days remaining with threshold=5 → should roll."""
        exp = expiry_date("202507")
        ref = exp - __import__("datetime").timedelta(days=3)
        self.assertTrue(should_roll("202507", days_before_expiry=5, reference_date=ref))

    def test_no_roll_when_10_days_left_threshold_5(self):
        """10 days remaining with threshold=5 → do not roll."""
        exp = expiry_date("202507")
        ref = exp - __import__("datetime").timedelta(days=10)
        self.assertFalse(should_roll("202507", days_before_expiry=5, reference_date=ref))

    def test_roll_exactly_at_threshold(self):
        """Exactly at threshold → should roll (days <= threshold)."""
        exp = expiry_date("202507")
        ref = exp - __import__("datetime").timedelta(days=5)
        self.assertTrue(should_roll("202507", days_before_expiry=5, reference_date=ref))

    def test_roll_on_expiry_day(self):
        """On expiry day → should definitely roll."""
        exp = expiry_date("202507")
        self.assertTrue(should_roll("202507", days_before_expiry=5, reference_date=exp))

    def test_roll_after_expiry(self):
        """After expiry → should still roll (negative days)."""
        exp = expiry_date("202507")
        ref = exp + __import__("datetime").timedelta(days=2)
        self.assertTrue(should_roll("202507", days_before_expiry=5, reference_date=ref))

    def test_default_threshold_is_five(self):
        """Default days_before_expiry is 5."""
        exp = expiry_date("202507")
        ref = exp - __import__("datetime").timedelta(days=4)
        # 4 days left, default threshold 5 → should roll
        self.assertTrue(should_roll("202507", reference_date=ref))


class TestNextContractMonth(unittest.TestCase):
    """next_contract_month() advances to the next calendar month."""

    def test_july_to_august(self):
        self.assertEqual(next_contract_month("202507"), "202508")

    def test_november_to_december(self):
        self.assertEqual(next_contract_month("202511"), "202512")

    def test_december_rolls_to_january_next_year(self):
        self.assertEqual(next_contract_month("202512"), "202601")

    def test_january_to_february(self):
        self.assertEqual(next_contract_month("202601"), "202602")

    def test_preserves_zero_padding(self):
        """Months < 10 are zero-padded."""
        result = next_contract_month("202501")
        self.assertEqual(result, "202502")
        self.assertEqual(len(result), 6)


if __name__ == "__main__":
    unittest.main()
