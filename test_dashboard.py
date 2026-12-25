"""Verify the dashboard defaults and scores without launching a browser."""
from html.parser import HTMLParser
import unittest
import numpy as np
import dashboard


class Defaults(HTMLParser):
    def __init__(self):
        super().__init__()
        self.values = {}
        self.field = None

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        if tag == "input" and "name" in fields:
            self.values[fields["name"]] = fields.get("value", "")
        elif tag == "select":
            self.field = fields.get("name")
        elif tag == "option" and self.field:
            if self.field not in self.values or "selected" in fields:
                self.values[self.field] = fields["value"]


class DashboardTest(unittest.TestCase):
    def test_opening_run(self):
        form = Defaults()
        form.feed(dashboard.PAGE)
        params = form.values
        self.assertEqual(params["dataset"], "zkc")
        self.assertEqual(params["schedule"], "frozen")
        self.assertEqual(float(params["preference"]), 0.7)
        saved = dashboard.CACHE.copy()
        try:
            dashboard.CACHE.clear()
            fresh = dashboard.run(params)
            self.assertFalse(fresh["cache_hit"])
            self.assertEqual(len(fresh["exemplars"]), 2)
            self.assertEqual(len(fresh["labels"]), 34)
            expected = dashboard.metrics(np.array(fresh["truth"]), np.array(fresh["labels"]))
            for key, value in expected.items():
                self.assertAlmostEqual(fresh["metrics"][key], value)
            cached = dashboard.run(params)
            self.assertTrue(cached["cache_hit"])
            self.assertEqual(fresh["labels"], cached["labels"])
            self.assertFalse(dashboard.run(dict(params, k="3"))["cache_hit"])
        finally:
            dashboard.CACHE.clear()
            dashboard.CACHE.update(saved)


if __name__ == "__main__":
    unittest.main()
