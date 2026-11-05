import unittest
from datetime import date, datetime, timedelta, timezone
from examples.utils.datetime.from_date import handle as from_date
from examples.utils.datetime.now import handle as now


class TestFromDate(unittest.TestCase):

    def test_defaults_to_midnight_utc(self):
        result = from_date(date(2024, 1, 2))
        self.assertEqual(result, datetime(2024, 1, 2, tzinfo=timezone.utc))
        self.assertEqual(result.utcoffset(), timedelta(0))

    def test_accepts_the_date_the_worker_sends(self):
        # the worker decodes a date input as a datetime.date
        self.assertEqual(from_date(date(2024, 7, 1), "UTC").isoformat(), "2024-07-01T00:00:00+00:00")

    def test_other_time_zones(self):
        winter = from_date(date(2024, 1, 2), "America/New_York")
        summer = from_date(date(2024, 7, 2), "America/New_York")
        self.assertEqual(winter.isoformat(), "2024-01-02T00:00:00-05:00")
        self.assertEqual(summer.isoformat(), "2024-07-02T00:00:00-04:00")
        self.assertEqual(from_date(date(2024, 1, 2), "Asia/Tokyo").astimezone(timezone.utc),
                         datetime(2024, 1, 1, 15, tzinfo=timezone.utc))

    def test_unknown_time_zone(self):
        with self.assertRaisesRegex(ValueError, "unknown time zone"):
            from_date(date(2024, 1, 2), "Mars/Olympus_Mons")


class TestNow(unittest.TestCase):

    def test_defaults_to_utc(self):
        before = datetime.now(timezone.utc)
        result = now()
        after = datetime.now(timezone.utc)
        self.assertEqual(result.utcoffset(), timedelta(0))
        self.assertTrue(before <= result <= after)

    def test_other_time_zones(self):
        before = datetime.now(timezone.utc)
        result = now("Asia/Tokyo")
        after = datetime.now(timezone.utc)
        self.assertEqual(result.utcoffset(), timedelta(hours=9))
        self.assertTrue(before <= result <= after)

    def test_unknown_time_zone(self):
        with self.assertRaisesRegex(ValueError, "unknown time zone"):
            now("Nowhere/Special")


if __name__ == "__main__":
    unittest.main()
