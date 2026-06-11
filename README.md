# fedgsa_local

Local reproducibility harness for FedAdapt/FedGSA experiments. It replaces the
old VM/manual-terminal workflow with one-command local deployment: one edge
server process and one process per client.

The original `FedAdapt-main/` tree is preserved as baseline provenance. This
package lives at the workspace root so the planned command works directly from
`/Users/dong/Documents/SCI`:

```bash
python3 -m FedGSA.run_experiment \
  --config configs/smoke_vgg5_cifar10.json \
  --method fedgsa_full \
  --seed 0 \
  --output results/smoke_fedgsa_full
```

The default runner uses `--deployment local_cluster`. It performs real PyTorch
training and split forward/backward execution for the executable VGG5 smoke path.
In split mode, client processes send activations to the server process and the
server sends activation gradients back. It records both raw wall-clock time and
an auditable effective latency computed from serialized payload size, configured
bandwidth, and RTT.

Train a local policy checkpoint first:

```bash
python3 -m FedGSA.train_agent \
  --config configs/smoke_vgg5_cifar10.json \
  --method fedgsa_full \
  --seed 0 \
  --episodes 20 \
  --timesteps 10 \
  --output results/agents/fedgsa_full_smoke.pt
```

Then freeze that checkpoint for FSL testing:

```bash
python3 -m FedGSA.run_experiment \
  --config configs/smoke_vgg5_cifar10.json \
  --method fedgsa_full \
  --seed 0 \
  --agent-checkpoint results/agents/fedgsa_full_smoke.pt \
  --output results/cluster_fedgsa_full_trained
```

Smoke runs are software-path validation only; they are not paper-level
performance claims.

Implemented methods:

- `classic_fl`
- `fedadapt`
- `fedadapt_td`
- `fedadapt_smoothing`
- `fedadapt_lstm`
- `fedadapt_full_attention`
- `fedgsa_fcdg`
- `fedgsa_lsas`
- `fedgsa_hard_fcdg`
- `fedgsa_soft_fcdg`
- `fedgsa_full`

Current limitation: v0.2 supports the executable VGG5/CIFAR smoke and quick
paths with a trainable local policy checkpoint. It is not yet a faithful
reimplementation of the original FedAdapt PPO trainer. MobileNetV3/VGG8, full
100-round multi-seed sweeps, and exact FedAdapt PPO parity remain future work.
