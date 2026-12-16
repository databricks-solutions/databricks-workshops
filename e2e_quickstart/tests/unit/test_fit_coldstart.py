"""Warehouse Fit: cold-start policy. Only a warehouse STOPPED at run start is measured; nothing running is stopped."""

from launchpad.fit.runner import cold_start_plan


def test_stopped_at_run_start_is_measured():
    measure, note = cold_start_plan("STOPPED")
    assert measure is True and note is None


def test_running_at_run_start_is_not_measured_and_noted():
    measure, note = cold_start_plan("RUNNING")
    assert measure is False
    assert "already running" in note and "cold start not measured" in note


def test_transitional_or_unknown_state_is_not_measured():
    for st in ("STARTING", "STOPPING", None):
        measure, note = cold_start_plan(st)
        assert measure is False and note


def test_runner_never_stops_running_warehouses_for_measurement():
    import inspect
    import launchpad.fit.runner as r

    src = inspect.getsource(r)
    assert "def _cold_start(" not in src  # the stop-then-start helper is gone
    # the only stop call is the end-of-run stop of warehouses the run started (before == STOPPED)
    stops = [line.strip() for line in src.splitlines() if "E.stop_warehouse(" in line]
    assert len(stops) == 1
