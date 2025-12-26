# Embodiment & Domain Configuration Analysis

## Critical Question: Are We Using the Same Embodiment?

**Short Answer: Probably not configured correctly.**

---

## OpenVLA Configuration

### Dataset-Specific Denormalization
```python
# OpenVLA smoke_test.py line 107
action = model.predict_action(**inputs, unnorm_key="bridge_orig", do_sample=False)
```

**Key finding:**
- **`unnorm_key="bridge_orig"`** - Explicitly uses Bridge dataset normalization statistics
- This tells OpenVLA: "I'm working with the Bridge robot, use Bridge-specific action statistics"
- OpenVLA has pre-computed normalization stats for `"bridge_orig"` dataset

### What This Means
- OpenVLA knows it's working with Bridge data
- It uses Bridge-specific mean/std for denormalizing actions
- Actions are in the correct scale for Bridge robot embodiment

---

## X-VLA Configuration

### Domain ID System
```python
# X-VLA preprocessor (policy_preprocessor.json line 26-29)
{
    "registry_name": "xvla_add_domain_id",
    "config": {
        "domain_id": 0  // ← What embodiment is domain_id 0?
    }
}
```

**Current status:**
- **domain_id = 0** (hardcoded in default config)
- X-VLA supports **30 domains** total
- **No documentation** on which domain corresponds to Bridge dataset
- **No domain-specific normalization stats** found in model files

### The Problem

X-VLA uses a multi-domain approach:
- Trained on **30+ diverse robot datasets**
- Each dataset = different robot embodiment
- Different embodiments have different:
  - Action spaces (6-DOF vs 7-DOF, absolute vs relative)
  - Action magnitudes (mm vs cm vs m)
  - Normalization statistics (mean/std per dataset)

**We're using `domain_id=0` but we don't know:**
1. What robot/dataset domain_id=0 represents
2. If it's even related to Bridge dataset
3. What normalization stats are associated with it

---

## Likely Domain ID Mapping (Hypothesis)

Based on common robotics datasets and X-VLA training:

| Domain ID | Likely Dataset | Robot Type |
|-----------|---------------|------------|
| 0 | **Unknown** | ? |
| 1-5 | DROID, Aloha, Bridge? | Manipulation |
| 6-10 | Fractal, LIBERO | Sim/Real |
| ... | ... | ... |

**Without documentation, we can't confirm Bridge = domain_id 0!**

---

## Evidence of the Mismatch

### 1. Normalization Statistics Issue

**X-VLA Postprocessor:**
```json
// policy_postprocessor.json
"norm_map": {
    "ACTION": "IDENTITY"  // No denormalization!
}
```

This means:
- X-VLA outputs actions in **training normalization space**
- But training used 30 datasets with **different normalization per domain**
- Without domain-specific denormalization, we get generic normalized outputs

**Expected behavior:**
- X-VLA should denormalize based on `domain_id`
- But postprocessor uses `IDENTITY` (no denormalization)
- This suggests **normalization stats are missing or not loaded**

### 2. Action Magnitude Comparison

```python
# From our smoke test results:
X-VLA output range: -0.5 to +0.5  (normalized space)
Ground truth range: -0.05 to +0.05 (meters, Bridge raw actions)

# Difference: ~10x magnitude mismatch
```

This confirms actions are in different spaces!

---

## What We Need to Find

### Critical Information:

1. **Domain ID mapping for Bridge dataset:**
   ```python
   # Is it domain_id=0? Or something else?
   BRIDGE_DOMAIN_ID = ???
   ```

2. **Per-domain normalization statistics:**
   ```python
   # For Bridge dataset:
   bridge_action_mean = [?, ?, ?, ?, ?, ?, ?]  # shape: (7,)
   bridge_action_std = [?, ?, ?, ?, ?, ?, ?]   # shape: (7,)
   ```

3. **How X-VLA handles domain-specific denormalization:**
   - Does it use domain_id internally?
   - Are there hidden normalization stats in the model weights?
   - Or should we provide stats externally?

### Where to Look:

1. **X-VLA Paper** (arXiv:2510.10274)
   - Check Section on "Multi-Domain Training"
   - Look for dataset ordering or domain assignment

2. **LeRobot Documentation**
   - Check X-VLA usage examples
   - Look for domain_id configuration guide

3. **X-VLA Training Code**
   - GitHub: huggingface/lerobot
   - Search for dataset configuration or domain mapping

4. **Model Weights**
   - Check if normalization stats are embedded in model
   - Look for domain-specific layers or parameters

---

## How to Fix This

### Option 1: Find Correct Domain ID

```python
# If we find that Bridge = domain_id=5 (example):
preprocessor_config = {
    "domain_id": 5  # Bridge dataset
}
preprocess, postprocess = make_pre_post_processors(
    policy.config,
    "lerobot/xvla-base",
    preprocessor_overrides={"xvla_add_domain_id": {"domain_id": 5}}
)
```

### Option 2: Use LeRobot Dataset API

X-VLA might work better with LeRobot's official datasets:

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset

# Use LeRobot's Bridge dataset (if available)
dataset = LeRobotDataset("lerobot/bridge_dataset")

# This might automatically set correct domain_id
# and provide proper normalization stats
```

### Option 3: Compute Bridge Normalization Stats

If stats aren't available, compute them from Bridge training data:

```python
import numpy as np
import tensorflow as tf

# Load Bridge training data
all_actions = []
for tfrecord in bridge_training_files:
    dataset = tf.data.TFRecordDataset(tfrecord)
    for record in dataset:
        episode = parse_bridge_episode(record)
        all_actions.append(episode['actions'])

all_actions = np.concatenate(all_actions, axis=0)

# Compute statistics
bridge_action_mean = np.mean(all_actions, axis=0)  # shape: (7,)
bridge_action_std = np.std(all_actions, axis=0)    # shape: (7,)

# Apply manual denormalization
def denormalize_actions(normalized_actions):
    return normalized_actions * bridge_action_std + bridge_action_mean
```

### Option 4: Test Multiple Domain IDs

Brute-force approach to find which domain works best:

```python
for domain_id in range(30):
    # Run inference with this domain_id
    preprocess, postprocess = make_pre_post_processors(
        policy.config,
        "lerobot/xvla-base",
        preprocessor_overrides={"xvla_add_domain_id": {"domain_id": domain_id}}
    )

    # Run inference and measure error
    # The domain_id with lowest error = Bridge dataset!
```

---

## OpenVLA vs X-VLA: Embodiment Comparison

| Aspect | OpenVLA | X-VLA |
|--------|---------|-------|
| **Embodiment specificity** | Single (Bridge-focused) | Multi (30 domains) |
| **Denormalization** | `unnorm_key="bridge_orig"` | `domain_id=?` |
| **Normalization stats** | Explicit Bridge stats | Unknown/missing |
| **Configuration** | Simple, dataset name | Complex, domain ID |
| **Zero-shot transfer** | Not designed for it | Designed for it, but... |
| **Current status** | ✓ Correctly configured | ✗ Possibly wrong domain |

---

## Hypothesis: Why X-VLA Performance is Poor

### Possible Scenarios:

**Scenario A: Wrong Domain ID**
- We're using `domain_id=0` (WidowX? DROID? Unknown robot)
- Bridge dataset = `domain_id=15` (hypothetical)
- X-VLA is using normalization stats for the **wrong robot**!
- Actions are scaled for WidowX (larger workspace) not Bridge (smaller workspace)

**Scenario B: Missing Denormalization**
- Correct domain_id, but postprocessor not using it
- `IDENTITY` normalization means no denormalization happens
- Need to manually denormalize using domain-specific stats

**Scenario C: Action Space Mismatch**
- domain_id=0 corresponds to a different action parameterization
- Bridge uses [dx, dy, dz, droll, dpitch, dyaw, gripper]
- domain_id=0 uses [x, y, z, qw, qx, qy, qz] (absolute pose + quaternion)
- We're comparing incompatible action representations!

---

## Next Steps (Priority Order)

### 1. Find X-VLA Domain Mapping (CRITICAL)
- [ ] Read X-VLA paper Section on dataset training
- [ ] Check LeRobot documentation for domain_id guide
- [ ] Search GitHub issues for "xvla domain" or "xvla bridge"
- [ ] Contact X-VLA authors if documentation missing

### 2. Verify Current Configuration
```python
# Print what we're currently using
print(f"Current domain_id: {preprocess.steps[3].domain_id}")  # Should print 0
```

### 3. Test Domain ID Hypothesis
- Try domain_id values: 0, 1, 2, 3, 5, 10
- Measure error for each
- The lowest error likely = correct Bridge domain

### 4. Compare Action Outputs
```python
# Sanity check - compare action statistics
print("X-VLA output stats (normalized):")
print(f"  Mean: {pred_actions.mean(axis=0)}")  # Should be ~0 if normalized
print(f"  Std: {pred_actions.std(axis=0)}")    # Should be ~1 if normalized

print("\nGround truth stats (raw):")
print(f"  Mean: {gt_actions.mean(axis=0)}")    # Bridge dataset means
print(f"  Std: {gt_actions.std(axis=0)}")      # Bridge dataset stds
```

### 5. Manual Denormalization Test
```python
# If X-VLA outputs look normalized (mean≈0, std≈1):
# Try denormalizing with ground truth statistics:
gt_mean = gt_actions.mean(axis=0)
gt_std = gt_actions.std(axis=0)

denormalized_predictions = pred_actions[:, :7] * gt_std + gt_mean

# Compare errors before and after denormalization
error_before = np.linalg.norm(pred_actions[:, :7] - gt_actions, axis=1).mean()
error_after = np.linalg.norm(denormalized_predictions - gt_actions, axis=1).mean()

print(f"Error before denorm: {error_before:.4f}")
print(f"Error after denorm: {error_after:.4f}")

if error_after < error_before * 0.5:
    print("✓ Denormalization helped! This confirms normalization mismatch.")
```

---

## Conclusion

**We are likely NOT using the same embodiment correctly:**

1. **OpenVLA**: Explicitly configured for Bridge (`unnorm_key="bridge_orig"`)
2. **X-VLA**: Using `domain_id=0` (unknown robot, unknown if it's Bridge)

**This embodiment mismatch could account for:**
- 10-30x performance difference
- Action magnitude mismatches
- Seemingly random predictions

**Fixing the embodiment/domain configuration is the #1 priority** before comparing model performance fairly!
