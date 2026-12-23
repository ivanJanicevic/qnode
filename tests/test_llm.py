import pytest
from google.genai import errors

from expense_pipeline import llm
from expense_pipeline.llm import ExtractionError, FatalApiError, GeminiExtractor, retry_after
from test_rules import claim, extraction, item

VALID = extraction([item(amount=25)]).model_dump_json()


def api_error(code: int, details: list | None = None) -> errors.APIError:
    return errors.APIError(code, {"error": {"code": code, "message": "error", "status": "X", "details": details or []}})


class FakeResponse:
    def __init__(self, text):
        self.text = text


class FakeModels:
    """Returns (or raises) the scripted outcomes in order and counts the calls."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def generate_content(self, **kwargs):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return FakeResponse(outcome)


@pytest.fixture
def sleeps(monkeypatch):
    waited: list[float] = []
    monkeypatch.setattr(llm.time, "sleep", waited.append)
    return waited


def extractor(outcomes, max_attempts=4) -> GeminiExtractor:
    gemini = GeminiExtractor("test-key", "model", "policy", rpm=6000, max_attempts=max_attempts, cache_dir=None)
    gemini.client = type("FakeClient", (), {"models": FakeModels(outcomes)})()
    return gemini


def test_retries_temporary_errors_then_succeeds(sleeps):
    gemini = extractor([api_error(503), api_error(429), "not json", VALID])
    assert gemini.extract(claim(25), b"%PDF").total_amount == 25
    assert gemini.client.models.calls == 4
    assert len([s for s in sleeps if s >= 1]) == 3  # one backoff wait per failed attempt


def test_uses_the_retry_delay_suggested_by_the_api(sleeps):
    hint = [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "17s"}]
    assert retry_after(api_error(429, hint)) == 18
    extractor([api_error(429, hint), VALID]).extract(claim(25), b"%PDF")
    assert 18 in sleeps


def test_gives_up_after_max_attempts(sleeps):
    with pytest.raises(ExtractionError, match="gave up after 3 attempts"):
        extractor([api_error(503)] * 3, max_attempts=3).extract(claim(25), b"%PDF")


def test_configuration_errors_stop_immediately(sleeps):
    gemini = extractor([api_error(403)])
    with pytest.raises(FatalApiError):
        gemini.extract(claim(25), b"%PDF")
    assert gemini.client.models.calls == 1


def test_daily_quota_stops_further_calls(sleeps):
    daily = [{"@type": "type.googleapis.com/google.rpc.QuotaFailure",
              "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}]
    gemini = extractor([api_error(429, daily), VALID])
    with pytest.raises(ExtractionError, match="daily request quota"):
        gemini.extract(claim(25), b"%PDF")
    with pytest.raises(ExtractionError, match="daily request quota"):
        gemini.extract(claim(25), b"%PDF other")
    assert gemini.client.models.calls == 1


def test_cached_answers_are_reused(tmp_path, sleeps):
    gemini = extractor([VALID])
    gemini.cache_dir = tmp_path
    first = gemini.extract(claim(25), b"%PDF")
    assert gemini.extract(claim(25), b"%PDF") == first
    assert gemini.client.models.calls == 1
