import logging

from src.utils.logger import setup_logger


def test_logger_creation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    logger = setup_logger("test_medical_app")

    assert isinstance(logger, logging.Logger)
    assert logger.name == "test_medical_app"
    assert logger.level == logging.INFO

    logger.info("Test log message")

    log_file = tmp_path / "logs" / "app.log"

    assert log_file.exists()

    for handler in logger.handlers:
        handler.flush()

    assert "Test log message" in log_file.read_text(encoding="utf-8")
