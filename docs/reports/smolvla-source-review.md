# Can SmolVLA use the existing PickCube controls?

**Keep native adaptation deferred.** The published base predicts six values
per step. PickCube accepts four values with specific physical meanings.
Dropping two outputs would leave their meaning unresolved. The documented
CPU environment also falls outside the selected release's Torch range.

This January 1, 2027 [source review](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/1074)
follows the [simulation baselines](r6-integration-decisions.md#vision-language-action-policy).
We checked public text and file descriptions only. No package installation,
model or dataset download, simulator step, training or scoring took place.

## Which versions were compared?

[LeRobot v0.4.4](https://github.com/huggingface/lerobot/releases/tag/v0.4.4)
and [PyPI provenance](https://pypi.org/project/lerobot/0.4.4/#provenance)
point to `8fff0fde7c79f23a93d845d1a50e985de01f8b8a`.
The [base card](https://huggingface.co/lerobot/smolvla_base/blob/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6/README.md) and [Hub metadata](https://huggingface.co/api/models/lerobot/smolvla_base)
identify `5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6`.
This is a fine-tuning candidate. Compatibility with that release and
prior PickCube skill remain untested.

The [configuration](https://huggingface.co/lerobot/smolvla_base/blob/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6/config.json) has an earlier [conversion history](https://huggingface.co/lerobot/smolvla_base/commit/4d2f2b37fa245361ef1efe6d91ce96b8bd4af511).
The revision viewer was intermittently unavailable. We also checked
[main](https://huggingface.co/lerobot/smolvla_base/blob/main/config.json)
for agreement on dimensions. The [weight listing](https://huggingface.co/lerobot/smolvla_base/blob/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6/model.safetensors)
displays 907 MB and SHA-256
`7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb`.
The [normalizer](https://huggingface.co/lerobot/smolvla_base/blob/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6/policy_preprocessor_step_5_normalizer_processor.safetensors)
and [inverse](https://huggingface.co/lerobot/smolvla_base/blob/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6/policy_postprocessor_step_0_unnormalizer_processor.safetensors)
each list 640 bytes and
`490ab239d96e263687c0b2e386a0afbc235a2eceb9857c36ed32f2f162a3e7c8`.
These are publisher declarations. No local hash or tensor check was made.

The [backbone loader](https://github.com/huggingface/lerobot/blob/8fff0fde7c79f23a93d845d1a50e985de01f8b8a/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L71-L82)
and [tokenizer](https://github.com/huggingface/lerobot/blob/8fff0fde7c79f23a93d845d1a50e985de01f8b8a/src/lerobot/processor/tokenizer_processor.py#L68-L99) need a separate
revision for [SmolVLM2-500M-Video-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct).
Verify code, weights, [demonstrations and annotations](https://arxiv.org/html/2506.01844v1#S3.SS2),
camera data, task text and [simulation assets](../../THIRD_PARTY_NOTICES.md)
separately. The card's Apache-2.0 label cannot establish all these permissions.

The [release requirements](https://github.com/huggingface/lerobot/blob/8fff0fde7c79f23a93d845d1a50e985de01f8b8a/pyproject.toml#L55-L146) specify Torch >=2.2.1 and <2.11,
torchvision >=0.21 and <0.26, plus the SmolVLA extra including Transformers
>=4.57.1 and <5. The [CPU profile](../native-memory-setup.md)
uses Torch 2.14.0+cpu. Keep that profile intact.

## From observation to command

The [saved preprocessor](https://huggingface.co/lerobot/smolvla_base/blob/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6/policy_preprocessor.json) uses a task string,
newline handling, truncation and right padding to 48 tokens. Its rename
map is empty. The normalizer's older image names cannot alias the policy's
three configured camera keys. Check each view's identity and order.
[Image preparation](https://github.com/huggingface/lerobot/blob/8fff0fde7c79f23a93d845d1a50e985de01f8b8a/src/lerobot/policies/smolvla/modeling_smolvla.py#L365-L402) can accept a subset of present views.
It needs at least one match. The saved inputs are three 3×256×256 images
and six state values at one observation. Supply channel-first floats in
[0, 1] before resizing with padding to 512×512 and rescaling. State and
action use mean and standard deviation. Verify actual statistics and the
[postprocessor](https://huggingface.co/lerobot/smolvla_base/blob/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6/policy_postprocessor.json) before mapping any axes.

The [evaluation loop](https://github.com/huggingface/lerobot/blob/8fff0fde7c79f23a93d845d1a50e985de01f8b8a/src/lerobot/scripts/lerobot_eval.py#L128-L167) passes the processed
batch to the policy. The card example creates a processed batch but passes
the frame to selection. Follow the source path when checking model inputs.
The [local RGB path](../pick-cube-rgb-features.md) supplies one 128×128 view.
Its 789-scalar feature row cannot substitute for aligned cameras, task
tokens and the trained state mapping. The [Panda controller](../maniskill-continuous.md)
uses normalized root-frame position increments and an absolute gripper
target. Establish units, bounds, time base, gripper convention and
the exact float32 command sent. The base shape alone supplies none of these.

## What a native comparison must preserve

[Training](https://github.com/huggingface/lerobot/blob/8fff0fde7c79f23a93d845d1a50e985de01f8b8a/src/lerobot/policies/smolvla/modeling_smolvla.py#L692-L725) interpolates a padded action with noise
and predicts the velocity from action to noise. The [loss](https://github.com/huggingface/lerobot/blob/8fff0fde7c79f23a93d845d1a50e985de01f8b8a/src/lerobot/policies/smolvla/modeling_smolvla.py#L324-L364)
averages squared errors across the sequence and internal width of 32,
including padded coordinates. A six-axis reduction or the local
[single-step loss](../../src/core/continuous_bc.py) would change the objective.

**Check the episode boundary before fitting.** The [dataset](https://github.com/huggingface/lerobot/blob/8fff0fde7c79f23a93d845d1a50e985de01f8b8a/src/lerobot/datasets/lerobot_dataset.py#L905-L918)
clamps out-of-range indices and emits `action_is_pad` for the action key.
This release's policy looks for `actions_id_pad`. The two spellings do
not match. Trace the exact batch keys through the selected processor.
Even when the latter mask is supplied, zeroed losses remain in the mean's
denominator. Record any proposed correction as a distinct comparison.

The [freeze logic](https://github.com/huggingface/lerobot/blob/8fff0fde7c79f23a93d845d1a50e985de01f8b8a/src/lerobot/policies/smolvla/smolvlm_with_expert.py#L117-L167)
holds the vision-language model fixed under the saved flags. The expert,
state, action and time projections can still change. [Optimizer membership](https://github.com/huggingface/lerobot/blob/8fff0fde7c79f23a93d845d1a50e985de01f8b8a/src/lerobot/policies/smolvla/modeling_smolvla.py#L246-L247)
alone cannot prove an update. The [optional LoRA targets](https://github.com/huggingface/lerobot/blob/8fff0fde7c79f23a93d845d1a50e985de01f8b8a/src/lerobot/policies/smolvla/modeling_smolvla.py#L437-L456)
include expert query and value layers plus projections. Verify exactly
which tensors receive gradients and change, including after reload.
A head change alone cannot support a whole-model learning claim.

## Count predictions separately from physical steps

[Sampling](https://github.com/huggingface/lerobot/blob/8fff0fde7c79f23a93d845d1a50e985de01f8b8a/src/lerobot/policies/smolvla/modeling_smolvla.py#L726-L820) uses ten Euler steps with the saved configuration.
The [single-command interface](https://github.com/huggingface/lerobot/blob/8fff0fde7c79f23a93d845d1a50e985de01f8b8a/src/lerobot/policies/smolvla/modeling_smolvla.py#L225-L322) fills an empty queue with
50 actions and pops one. A new observation on a queue hit does not
trigger a fresh plan. Direct chunk prediction leaves that queue intact.
Record policy version, noise, resets, pending actions and discarded tails.
For example, after seven pops from one full queue there are 43 entries
left. Those seven pops alone cannot prove seven successful simulator steps.

The [synthetic checker](../../src/core/synthetic_action_chunks.py) accepts
up to 16 requests per trace and 16 commands per request. Splitting one
prediction into four requests changes the call count. The simulator's
50-step limit covers the entire episode. A future trace must distinguish
generated, queued, issued, refused and actually executed commands, failed
step attempts, termination and truncation. Keep the [earlier synthetic
failure](r6-integration-decisions.md#vision-language-action-policy) separate.

## Evidence still needed

Require the applicable runtime and integration gates, verified assets and
a separately bounded simulation protocol. Establish prior skill first.
Match observations, resets, instructions and action semantics across the
frozen owner, ordinary native adapter and proposed update. Measure new
task success and [prior retention](../adr/ADR-0344-measure-retention-from-an-acquired-training-task.md)
before any old-task retraining. Report recovery separately. Keep returns,
violations, failures, storage, peak memory, time, model calls, updates and
simulator costs alongside task results. No transfer or lack of benefit
can be inferred yet. R6.5 and G6 remain open.
