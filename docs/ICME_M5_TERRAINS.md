# Terrains Lagged25 replication

Run `scripts/icme_m5_terrains.sh` with Bash on the AutoDL instance that holds
the ICME 1218 command bundle, the verified Lagged25 source tree, frozen Terrains
inputs and the original M4 training and evaluation directories. Those assets are
external to Git. The script names them at the top. The script reads the pinned
session and removes only `--quiet` from the three Lagged25 commands in memory.
The original session, M4 controls and training implementation remain unchanged.
The normal update marker is printed on stdout, which the quiet launcher suppresses.

From a checkout with the required mounts, first run the CPU checks.

```bash
bash scripts/icme_m5_terrains.sh check
```

The check validates the 183 frozen files, source hashes, scanner, exporter,
three expanded commands and the three real M4 Fixed references. The reference
rows printed here represent the original controls. The GPU phase requires one
idle A800. Reserve about 5 GiB on the data volume and 8 GiB on the temporary
volume for all three seeds, with extra space if other jobs share the volumes.

```bash
bash scripts/icme_m5_terrains.sh run
```

Each seed trains for 30k steps, checks its receipt, activation marker, camera
split, schedule and final weights, then runs held-out RGB and the 42-camera
ETH3D scan protocol. A failed step stops the batch. Append a single seed
(`0`, `1` or `2`) to select it. The training logs are under
`/autodl-fs/data/icme_next_20261218/lagged25/isolated/terrains/receipts`.
Keep both saved PLY files, logs and the Lagged25 code. The previous-visit cache
is in memory. Start any interrupted training from scratch in a fresh run after
archiving and inspecting the partial outputs.

To score an existing completed model without starting training, use this example.

```bash
bash scripts/icme_m5_terrains.sh eval 0
```

Running the batch again rechecks accepted results and skips their training and
evaluation. Existing training receipts without accepted scores trigger evaluation
only. Partial evaluations remain in separate directories. Results go under
`/root/autodl-tmp/M5_eval_lagged25`. Inspect each `fixed_seedN.json`, the
per-view scores, six scan thresholds and surface files. The folder prefix
distinguishes these models from M4 Fixed, which has the same seed names.
Report paired Lagged25 minus Fixed at 2 cm with the three differences, mean and
sample SD. This is exploratory because the M4 scores were already known.
