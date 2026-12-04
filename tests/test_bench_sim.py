from scripts.bench_sim import bench


def test_bench_reports_positive_rate():
    assert bench(2, 0.3) > 0
