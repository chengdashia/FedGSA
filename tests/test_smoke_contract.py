import json
from pathlib import Path

from fedgsa_local.run_experiment import main


def test_smoke_run_writes_required_outputs(tmp_path):
    output_dir = tmp_path / "smoke"
    exit_code = main(
        [
            "--config",
            "configs/smoke_vgg5_cifar10.json",
            "--method",
            "classic_fl",
            "--seed",
            "0",
            "--output",
            str(output_dir),
        ]
    )

    assert exit_code == 0
    assert (output_dir / "metrics.csv").exists()
    summary_path = output_dir / "summary.json"
    assert summary_path.exists()
    assert (output_dir / "run.log").exists()

    summary = json.loads(summary_path.read_text())
    assert summary["method"] == "classic_fl"
    assert summary["rounds"] == 1
    assert "final_accuracy" in summary
    assert "max_effective_latency_seconds" in summary
    assert "total_communication_bytes" in summary
    assert summary["split_layers"]
