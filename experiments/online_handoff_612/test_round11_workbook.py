import unittest

from openpyxl import Workbook

from round11_workbook import scalar, write_table


class ReportCells(unittest.TestCase):
    def test_missing_ids_and_native_status_remain_distinct(self):
        inputs = ["014", "1794317835319491000", "0", "False", "", "=native", "-33.268"]
        values = [scalar(item) for item in inputs]
        self.assertEqual(values, ["014", "1794317835319491000", 0, False, None, "=native", -33.268])
        sheet = write_table(Workbook(), "evidence", inputs, [values])
        self.assertEqual(sheet["F2"].data_type, "s")
        self.assertIsNone(sheet["E2"].value)
        self.assertEqual(sheet.freeze_panes, "B2")
