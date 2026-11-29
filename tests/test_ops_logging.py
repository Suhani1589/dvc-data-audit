
import json
import logging
import unittest

from src.mp207.ops_logging import JsonFormatter


class TestJsonFormatter(unittest.TestCase):

    def test_log_is_valid_json(self):
        record = logging.LogRecord(
            name="mp207",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="prediction_completed",
            args=(),
            exc_info=None
        )

        output = JsonFormatter().format(record)
        data = json.loads(output)

        self.assertEqual(data["level"], "INFO")
        self.assertEqual(data["event"], "prediction_completed")
        self.assertEqual(data["logger"], "mp207")
        self.assertIn("timestamp", data)


if __name__ == "__main__":
    unittest.main()
