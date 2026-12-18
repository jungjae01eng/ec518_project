# PPO camera designer

The camera designer builds a rig one action at a time. [space.py](space.py) defines the physical bounds, [policy_features.py](policy_features.py) encodes calibrated RGB observations, [rewards.py](rewards.py) combines task scores, and [ppo.py](ppo.py) coordinates the [vendored PPO implementation](../stablebaselines3/ppo/ppo.py) and paired checkpoints. Launch experiments through the [pipeline](../pipeline/README.md#mucar-v3-fresh-scene-protocol).

## Action and observation

MuCaR V3 uses the DISeR multi-camera action order `[gate, x, y, z, pitch, yaw, FoV]`. Each normalized component lies in `[-1, 1]` and maps linearly to its physical range. A positive gate adds a camera. A zero or negative gate leaves the rig unchanged. Six decisions allow zero to six cameras. Roll stays at zero.

| Parameter | MuCaR V3 bounds | Original single-camera control |
| --- | --- | --- |
| x, y (m) | ±2.090605, ±0.997059 | Fixed at 1.72200568478, −0.00475453292289 |
| z (m) | 1.385296 to 1.885296 | 0.99491291905 to 1.99491291905 |
| Pitch, yaw (degrees) | ±20, ±180 | ±20, fixed at 0 |
| Horizontal FoV (degrees) | 50 to 120 | 50 to 120 |

A recorded mount omits the gate and contains six values in ego coordinates. Check bounds from the repository root with the following example.

```python
from av_rig_design.camera_design.space import validate_rig

rig = validate_rig([[1.7, 0.0, 1.5, 0.0, 0.0, 85.0]])
```

The policy uses RGB, intrinsics, extrinsics and the number of real cameras. It groups minibatches by camera count so padding never enters the encoder. Empty rigs produce zero features. The policy and perception model (PM) own independent copies of the pretrained encoder and BatchNorm buffers. The `models` compatibility export preserves historical serialized class names.

## Reward and optimization

The vehicle objective uses pre-update vehicle IoU. The joint objective averages vehicle IoU and masked lane-marking IoU. Both use the current TRAIN capture at sigmoid threshold 0.4, no camera penalty and equal online PM loss coefficients. Empty rigs receive zero reward and skip PM adaptation. The [earlier three-task design](../../docs/architecture.mmd) also supports an eligible-signal accuracy term.

The final profiles use seed 2022, 18 decisions per rollout, minibatches of six, ten epochs, learning rate 0.0003, discount 0.99, GAE parameter 0.95 and clipping range 0.2. [Paired recovery](../pipeline/README.md#development-evaluation-and-recovery) is available after each complete rollout.
