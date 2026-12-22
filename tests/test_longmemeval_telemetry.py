"""RSS / execution telemetry tests for the LongMemEval retrieval runner (#42).

No Windows hardware or benchmark dataset required: the Win32 boundary is
mocked, and the POSIX ``resource`` module is replaced with a stub so the
Darwin (bytes) vs Linux (KiB) ``ru_maxrss`` units are pinned on any host.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = REPO_ROOT / "benchmarks" / "longmemeval" / "run_retrieval.py"
MIB = 1024 * 1024


def load_runner():
    spec = importlib.util.spec_from_file_location("longmemeval_run_retrieval", RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = load_runner()


def fake_resource(ru_maxrss: int) -> SimpleNamespace:
    calls: list[int] = []

    def getrusage(who: int) -> SimpleNamespace:
        calls.append(who)
        return SimpleNamespace(ru_maxrss=ru_maxrss)

    return SimpleNamespace(RUSAGE_SELF=0, getrusage=getrusage, calls=calls)


def fake_win_dll(peak_bytes: int, *, success: bool = True, calls: list | None = None):
    """Return a ctypes.WinDLL stand-in for Kernel32.dll / Psapi.dll."""

    def get_current_process() -> int:
        return 4242

    def get_process_memory_info(handle, counters_ref, size) -> int:
        if calls is not None:
            calls.append((handle, size))
        counters_ref._obj.PeakWorkingSetSize = peak_bytes
        return 1 if success else 0

    dlls = {
        "Kernel32.dll": SimpleNamespace(GetCurrentProcess=get_current_process),
        "Psapi.dll": SimpleNamespace(GetProcessMemoryInfo=get_process_memory_info),
    }

    def win_dll(name: str, **_kwargs):
        return dlls[name]

    return win_dll


class TestPosixRssUnits:
    def test_should_treat_ru_maxrss_as_bytes_on_darwin(self) -> None:
        resource = fake_resource(512 * MIB)  # 512 MiB expressed in bytes

        assert runner._peak_rss_mb("darwin", resource_module=resource) == 512.0
        assert resource.calls == [resource.RUSAGE_SELF]

    def test_should_treat_ru_maxrss_as_kib_on_linux(self) -> None:
        resource = fake_resource(512 * 1024)  # 512 MiB expressed in KiB

        assert runner._peak_rss_mb("linux", resource_module=resource) == 512.0

    @pytest.mark.parametrize("platform", ["darwin", "linux"])
    @pytest.mark.parametrize("ru_maxrss", [0, -1])
    def test_should_raise_instead_of_reporting_invalid_rss(
        self, platform: str, ru_maxrss: int
    ) -> None:
        with pytest.raises(RuntimeError, match="invalid"):
            runner._peak_rss_mb(platform, resource_module=fake_resource(ru_maxrss))


class TestWindowsRss:
    def test_should_convert_peak_working_set_bytes_to_mib(self) -> None:
        calls: list = []

        result = runner._peak_rss_mb(
            "win32", win_dll=fake_win_dll(256 * MIB, calls=calls)
        )

        assert result == 256.0
        # Current-process handle is passed through, with a non-zero struct size.
        assert calls[0][0] == 4242
        assert calls[0][1] > 0

    def test_should_round_peak_working_set_to_two_decimals(self) -> None:
        peak = int(10.126 * MIB)

        assert runner._peak_rss_mb("win32", win_dll=fake_win_dll(peak)) == 10.13

    def test_should_raise_os_error_when_get_process_memory_info_fails(self) -> None:
        with pytest.raises(OSError, match="GetProcessMemoryInfo"):
            runner._peak_rss_mb(
                "win32", win_dll=fake_win_dll(256 * MIB, success=False)
            )

    def test_should_raise_instead_of_reporting_zero_peak_working_set(self) -> None:
        with pytest.raises(RuntimeError, match="invalid"):
            runner._peak_rss_mb("win32", win_dll=fake_win_dll(0))

    def test_should_not_import_resource_on_windows(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # ``resource`` does not exist on Windows; poisoning sys.modules makes
        # any import of it fail, so success proves the win32 path avoids it.
        monkeypatch.setitem(sys.modules, "resource", None)

        assert runner._peak_rss_mb("win32", win_dll=fake_win_dll(64 * MIB)) == 64.0


class TestExecutionTelemetry:
    def test_should_include_all_execution_fields(self) -> None:
        telemetry = runner._execution_telemetry(
            wall_seconds=12.345,
            cpu_user_seconds=10.0,
            cpu_system_seconds=1.5,
            peak_rss_mb=256.0,
            resumed_from_questions=0,
        )

        assert telemetry == {
            "run_wall_seconds": 12.35,
            "run_cpu_user_seconds": 10.0,
            "run_cpu_system_seconds": 1.5,
            "process_peak_rss_mb": 256.0,
            "resumed_from_questions": 0,
        }

    @pytest.mark.parametrize("peak_rss_mb", [0.0, -1.0, float("inf"), float("nan")])
    def test_should_reject_invalid_peak_rss(self, peak_rss_mb: float) -> None:
        with pytest.raises(RuntimeError, match="invalid"):
            runner._execution_telemetry(
                wall_seconds=1.0,
                cpu_user_seconds=1.0,
                cpu_system_seconds=0.0,
                peak_rss_mb=peak_rss_mb,
                resumed_from_questions=0,
            )
