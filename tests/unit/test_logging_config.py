"""Tests for structured logging."""

import json
import logging

from alfred_pro.core.logging_config import JSONFormatter


def test_json_log_format():
    formatter = JSONFormatter()

    record = logging.LogRecord(
        name="alfred_pro",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Evaluation started",
        args=(),
        exc_info=None,
    )

    output = json.loads(formatter.format(record))

    assert output["level"] == "INFO"
    assert output["logger"] == "alfred_pro"
    assert output["message"] == "Evaluation started"
    assert "timestamp" in output
