# Deep Dive: X-VLA vs OpenVLA Performance Comparison

## Executive Summary

**Performance Gap:**
- **OpenVLA**: Mean Position Error: **0.0082**, Mean Total Error: **0.0468**
- **X-VLA**: Mean Position Error: **0.2647** (32x worse), Mean Total Error: **0.6444** (13.7x worse)

The massive performance difference is due to **5 critical architectural and implementation differences**.

---

## 1. Critical Issue: Normalization/Denormalization Mismatch

### The Core Problem

**X-VLA outputs are in NORMALIZED space, but we're comparing them to ground truth in RAW space!**

#### X-VLA Normalization Pipeline:

**Training (Preprocessor):**
```json
// policy_preprocessor.json line 93-96
"norm_map": {
    "ACTION": "MEAN_STD",  // Actions are normalized during training
}
```

**Inference (Postprocessor):**
```json
// policy_postprocessor.json line 17-19
"norm_map": {
    "ACTION": "IDENTITY",  // NO DENORMALIZATION!
}
```

**This means:**
- X-VLA was trained on normalized actions (z-score normalized: `(action - mean) / std`)
- X-VLA outputs normalized actions
- **We're comparing normalized outputs to raw ground truth!**

#### OpenVLA Normalization:

```python
# OpenVLA smoke_test.py line 107
action = model.predict_action(**inputs, unnorm_key="bridge_orig", do_sample=False)
```

**Key difference:**
- OpenVLA **explicitly denormalizes** using `unnorm_key="bridge_orig"`
- This uses Bridge dataset-specific statistics to convert normalized predictions back to raw action space

### Impact on Errors

If X-VLA actions are z-score normalized with std ≈ 0.05-0.1 (typical for robot actions):
- Raw action: 0.01 m
- Normalized: (0.01 - 0.0) / 0.05 = **0.2**
- Error when comparing normalized to raw: **0.19** (close to what we see!)

---

## 2. Action Space Dimensionality

### X-VLA
- **Output: 20 dimensions**
- Trained on 30+ diverse datasets with different action spaces
- Action mode: `ee6d` (6D end-effector control)
- Only first 7 dimensions are relevant for Bridge dataset
- Remaining 13 dimensions: padding for multi-dataset compatibility

### OpenVLA
- **Output: 7 dimensions**
- Trained specifically on Bridge-like datasets
- Direct 1:1 mapping to Bridge action space:
  - [0:3]: Position delta (x, y, z)
  - [3:6]: Rotation delta (roll, pitch, yaw)
  - [6]: Gripper command

### Bridge Dataset Ground Truth
- **7 dimensions**: `[dx, dy, dz, droll, dpitch, dyaw, gripper]`

**Our comparison:**
- We extract X-VLA[:, :7] and compare to ground truth 7D
- But dimensions may not align perfectly across different action conventions

---

## 3. Model Architecture & Capacity

### OpenVLA (7B parameters)
- Model: `openvla/openvla-7b`
- Architecture: Large vision-language-action transformer
- Training: Focused on manipulation tasks similar to Bridge
- Specialization: Optimized for delta end-effector control

### X-VLA (0.9B parameters)
- Model: `lerobot/xvla-base`
- Architecture: Florence2 vision encoder + soft-prompted transformer
- Training: 30+ diverse robot datasets (cross-embodiment)
- Generalization: Designed for zero-shot transfer across robots/tasks

**Trade-off:**
- OpenVLA: Higher capacity, specialized → better on Bridge
- X-VLA: Lower capacity, generalized → worse on any single dataset

---

## 4. Input Processing Differences

### OpenVLA Prompt Format
```python
prompt = f"In: What action should the robot take to {instruction.lower()}?\nOut:"
# Example: "In: What action should the robot take to put small spoon from basket to tray?\nOut:"
```
- **Explicit question-answering format**
- Trained with this specific prompt structure
- Language instruction is framed as a question

### X-VLA Task Format
```python
sample['task'] = [instruction]
# Direct task string, tokenized by BART tokenizer
```
- **Direct task embedding**
- No special prompt formatting
- Task is processed through soft prompts

**Impact:**
- OpenVLA's prompt format may provide better task grounding
- X-VLA relies more on learned soft prompts for task conditioning

---

## 5. Action Chunking Strategy

### X-VLA
- **Chunk size: 30 steps**
- Predicts 30 future actions at once
- Uses only the first action from chunk (typical in diffusion-based policies)

### OpenVLA
- **Single-step prediction**
- Predicts one action per observation
- No temporal chunking

**Implications:**
- X-VLA may have compounding errors in long-horizon tasks
- OpenVLA gets feedback at every step (autoregressive)

---

## 6. Episode Processing Differences

### OpenVLA Smoke Test
```python
# load_episode() - line 62-91
num_steps = min(max_steps, len(images_raw))  # max_steps=20 default
# Result: 15 steps for this episode
```

### X-VLA Smoke Test
```python
# BridgeTFRecordDataset - line 115-116
num_steps = len(episode_data['images'])
max_steps = self.max_steps if self.max_steps is not None else num_steps
# Result: 28 steps for same episode (full episode)
```

**Why the difference?**
- OpenVLA limits to first 20 steps by default
- X-VLA processes all available steps (28 in this episode)
- Could indicate OpenVLA performs better on early steps

---

## 7. Missing Components in X-VLA Implementation

### What OpenVLA Has That We're Missing:

1. **Dataset-specific denormalization:**
   ```python
   unnorm_key="bridge_orig"  # Uses Bridge dataset statistics
   ```

2. **Normalization statistics:**
   - OpenVLA has pre-computed mean/std for Bridge actions
   - These are critical for converting normalized outputs back to raw space

3. **Bridge-specific preprocessing:**
   - Image resizing/cropping specific to Bridge
   - Proprioception state formatting

4. **Domain-specific fine-tuning:**
   - OpenVLA may be fine-tuned on Bridge data
   - X-VLA is using zero-shot generalization

---

## Action Items to Fix X-VLA Performance

### Priority 1: Fix Normalization (CRITICAL)

1. **Find or compute Bridge dataset normalization statistics:**
   ```python
   # Need to compute from Bridge training data:
   action_mean = np.mean(all_bridge_actions, axis=0)  # shape: (7,)
   action_std = np.std(all_bridge_actions, axis=0)    # shape: (7,)
   ```

2. **Apply denormalization to X-VLA outputs:**
   ```python
   raw_action = normalized_action * action_std + action_mean
   ```

3. **Check if X-VLA has per-domain normalization stats:**
   - X-VLA was trained on 30 datasets
   - May have domain-specific normalization
   - Check for `domain_id=0` usage

### Priority 2: Align Action Dimensions

1. **Verify action dimension mapping:**
   - Check if X-VLA's first 7 dims match Bridge convention
   - May need to permute or transform action vector

2. **Handle action mode conversion:**
   - X-VLA action_mode: `ee6d`
   - Bridge may expect different parameterization

### Priority 3: Input Processing

1. **Try OpenVLA-style prompts:**
   ```python
   task = f"In: What action should the robot take to {instruction.lower()}?\nOut:"
   ```

2. **Check domain_id:**
   - X-VLA preprocessor adds `domain_id: 0`
   - This may affect which normalization stats are used

### Priority 4: Verification

1. **Sanity check on action magnitudes:**
   ```python
   print(f"X-VLA output range: {pred_actions.min():.3f} to {pred_actions.max():.3f}")
   print(f"Ground truth range: {gt_actions.min():.3f} to {gt_actions.max():.3f}")
   ```
   - If ranges differ by 10-100x, it's a normalization issue

2. **Test on single step:**
   - Compare first step only to isolate per-step vs. cumulative errors

---

## Key Findings Summary

| Aspect | OpenVLA | X-VLA | Impact |
|--------|---------|-------|--------|
| **Denormalization** | ✓ Bridge-specific | ✗ IDENTITY (none) | **CRITICAL** |
| **Action dim** | 7D (exact match) | 20D (first 7 used) | Moderate |
| **Model size** | 7B params | 0.9B params | Moderate |
| **Specialization** | Bridge-focused | Cross-embodiment | Moderate |
| **Prompting** | Q&A format | Direct task | Low |
| **Chunking** | Single-step | 30-step chunks | Low |
| **Steps processed** | 15 (limited) | 28 (full episode) | Evaluation only |

---

## Expected Performance After Fixes

If we fix normalization (Priority 1):
- **Expected improvement: 10-30x reduction in error**
- X-VLA might still underperform OpenVLA by 2-3x due to:
  - Smaller model size (0.9B vs 7B)
  - Cross-embodiment generalization vs. specialization
  - Different action parameterizations

Target after fixes:
- Mean Position Error: **0.01-0.03** (vs current 0.26)
- Mean Total Error: **0.05-0.15** (vs current 0.64)

This would bring X-VLA to competitive performance with OpenVLA!

---

## References

- OpenVLA smoke test: `/home/saivemu/code/openvla/smoke_test/smoke_test.py`
- X-VLA config: `~/.cache/huggingface/hub/models--lerobot--xvla-base/.../config.json`
- X-VLA postprocessor: `.../policy_postprocessor.json` (line 17-19: ACTION=IDENTITY!)
- Bridge dataset: https://rail.eecs.berkeley.edu/datasets/bridge.html
