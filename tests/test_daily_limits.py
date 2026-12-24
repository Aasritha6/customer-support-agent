import fakeredis
import pytest
import redis

from guardrails.daily_limits import DailyLimits, visitor_id


def test_visitor_limit_gives_a_clear_message_and_leaves_others_alone():
    limits = DailyLimits("app", per_visitor=2, total=10)
    assert [limits.take("ann") for _ in range(2)] == ["", ""]
    assert "your limit of 2" in limits.take("ann")
    assert limits.take("bob") == ""


def test_total_limit_stops_new_visitors_too():
    limits = DailyLimits("app", per_visitor=5, total=2)
    limits.take("ann"), limits.take("bob")
    assert "shared limit" in limits.take("cara")


def test_limit_starts_again_the_next_day():
    limits = DailyLimits("app", per_visitor=1, total=1)
    assert limits.take("ann", day="2026-01-01") == ""
    assert limits.take("ann", day="2026-01-01")
    assert limits.take("ann", day="2026-01-02") == ""


def test_a_refused_big_request_does_not_use_up_the_rest():
    limits = DailyLimits("app", per_visitor=5, total=5)
    assert limits.take("ann", cost=6)
    assert limits.take("ann", cost=5) == ""


def test_count_survives_a_restart_when_redis_is_used():
    server = fakeredis.FakeServer()
    first = DailyLimits("app", 1, 9, store=fakeredis.FakeRedis(server=server))
    assert first.take("ann") == ""
    restarted = DailyLimits("app", 1, 9, store=fakeredis.FakeRedis(server=server))
    assert "your limit" in restarted.take("ann")


def test_limit_still_works_when_redis_is_down():
    class Down:
        def pipeline(self):
            raise redis.ConnectionError("down")

    limits = DailyLimits("app", per_visitor=1, total=9, store=Down())
    assert limits.take("ann") == ""
    assert "your limit" in limits.take("ann")


@pytest.mark.parametrize("headers", [{}, {"X-Forwarded-For": "203.0.113.7, 10.0.0.1"}])
def test_visitor_id_never_contains_the_address(headers):
    assert "203.0.113.7" not in visitor_id(headers)
    assert visitor_id(headers) == visitor_id(dict(headers))
