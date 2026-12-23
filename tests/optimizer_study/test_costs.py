"""Check device filtering and conservative reservation accounting."""
import pytest
from depthresearch.optimizer_study.reporting.costs import telemetry,ledger_totals


def test_only_reserved_devices_enter_telemetry(tmp_path):
    p=tmp_path/'telemetry.csv'
    p.write_text('timestamp, index, utilization.gpu [%], memory.used [MiB], power.draw [W]\n'
                 '2026/10/22 00:00:00.000, 0, 10 %, 100 MiB, 20 W\n'
                 '2026/10/22 00:00:00.000, 1, 100 %, 80000 MiB, 400 W\n'
                 '2026/10/22 00:00:10.000, 0, 30 %, 200 MiB, 40 W\n')
    result=telemetry(p,['0'])
    assert set(result)=={'0'}
    assert result['0']['time_weighted_utilization_percent']==20
    assert result['0']['sampled_energy_joules']==300
    assert result['0']['peak_sampled_memory_MiB']==200


def test_pending_and_failed_jobs_still_count():
    budget={'stage_limits':{'geometry':2},'historical_gpu_hours':1,'total_gpu_hours':3}
    records=[{'event':'start','name':'failed','stage':'geometry','reserved_gpu_hours':1},
             {'event':'end','name':'failed','stage':'geometry','gpu_hours':.5,'returncode':1},
             {'event':'start','name':'live','stage':'geometry','reserved_gpu_hours':1.6}]
    result=ledger_totals(records,budget)
    assert result['completed_new_gpu_hours']==.5
    assert not result['within_total_limit']
    assert not result['stages']['geometry']['within_limit']
    with pytest.raises(ValueError,match='Repeated'):
        ledger_totals(records+[records[0]],budget)
