import pytest

from fxsys.config import load_config
from fxsys.reports import wf_report


@pytest.fixture(scope="session")
def wf_result():
    """wf_report.build の結果。T7・T8のレポートのテストで1回だけ計算する。"""
    return wf_report.build(load_config())
