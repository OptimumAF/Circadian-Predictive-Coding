# Equal-exposure private Push17 continuation

R2.1-PUSH.CONT implements an opt-in TRAIN readout in scripts/push_cube_training_readouts.py. It forks the same BP source twice, runs one unweighted SGD update of seven rows per fork, and reports the same fixed TRAIN scores without exporting a child. Readout rows are excluded by episode and step from both new updates. The source saw these rows in its original fit. They measure stored command agreement after a private update. [Owning issue #443](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/443)

The focused arm uses Push17 steps 2, 3, 5, 6, 7, 8 and 9. The ordinary control uses step 1 from each of the seven complete B22 groups. Each receives the same original policy, optimizer and row exposure. The ordinary control covers all seven groups with equal row weights. The fixed score panels are ten Push rows and three rows each from A, B, Train20 and B22. No role is relabeled. Both paid updates returned, but the ordinary score was blocked by the case's selected snapshot cap.

| Fixed y readout | Before | After Push-window update |
| --- | ---: | ---: |
| Push row 4 predicted command, teacher −0.0046058800 | +0.0028664325 | +0.0024380339 |
| Push row 4 absolute error | 0.0074723125 | 0.0070439139 |
| Push panel y mean absolute error | 0.0100578099 | 0.0099676886 |
| Push panel y direction mismatches | 6 / 10 | 6 / 10 |
| A y mean absolute error | 0.0066748603 | 0.0066789105 |
| B y mean absolute error | 0.0168787017 | 0.0168417462 |
| Train20 y mean absolute error | 0.0198929235 | 0.0198106219 |
| B22 y mean absolute error | 0.0202315394 | 0.0202853475 |

The Push update moved row 4 closer to the teacher while retaining the wrong sign. Other stored axis errors moved in both directions. The actual receipt contains all completed per-axis panels. The ordinary arm has no score, so the case supplies no two-arm comparison, closed-loop recovery, generalization, or circadian-benefit conclusion.

## Checks and exact execution

Checkout D:/Dev/Repositories/Circadian at 6b0c3a085cfdb5491c46f37275211000667a7ec1. Existing dirty changes, #441 and the accepted repeated-update, isolated probe and four-family replay evidence are preserved. The downloaded legacy prompt was absent at its referenced location. Current AGENTS.md and AGENT_PROMPT.md supplied the repository workflow.

Process-local TEMP, TMP and TMPDIR were D:/Dev/_Temp. The fixture process disabled automatic pytest plugin loading and bytecode and used one numerical thread and a 20 s host wait. The original-data process ran once after checking the independently reviewed hashes for the readout, test, runner, protocol and launcher. The same hashes held after exit.

~~~powershell
$stage = 'artifacts/runs/push17-private-continuation-20261109'
$paths = @('scripts/push_cube_training_readouts.py','tests/test_push17_private_continuation.py',"$stage/study.py")
& .venv/Scripts/ruff.exe format --check @paths
& .venv/Scripts/ruff.exe check --no-cache @paths
& .venv/Scripts/python.exe -B -m mypy --follow-imports=silent --cache-dir D:/Dev/_Temp/circadian-443-mypy-win @paths
& .venv/Scripts/python.exe -B -m mypy --platform linux --follow-imports=silent --cache-dir D:/Dev/_Temp/circadian-443-mypy-linux @paths
$tokens = $null
$errors = $null
$null = [System.Management.Automation.Language.Parser]::ParseFile((Resolve-Path "$stage/run-case.ps1").Path,[ref]$tokens,[ref]$errors)
git diff --check
& .venv/Scripts/python.exe -B -m pytest -o addopts= -q -p no:cacheprovider tests/test_push17_private_continuation.py tests/test_complete_b22_feature_support.py
& "./$stage/run-case.ps1"
~~~

Ruff, both mypy targets, PowerShell parser and whitespace passed. An initial mypy run flagged missing annotations for the two fixture spies, corrected before fixtures. The bounded fixture process passed 19 tests in 1.20 s (1.638 s host). Eight new cases exercised exact row selection and matching, refusal of non-TRAIN roles, shared storage, source replacement, and preservation of a completed arm and paid failure. Literal work included three seven-row SGD returns and seven scoring forwards. Eleven reused feature-support cases ran without model work. Independent PRE accepted the five exact paths and source/role/schedule boundaries.

The original-data comparison **failed and is spent**, exit 1. WSL Python 3.12.3 and NumPy 1.26.4 used 3.734 s host, 1.067 s body and 1.16 s GNU wall. Kernel peak was 47,556 KiB, with no recorded sampled peak after the early terminal exception. Stage size before the host receipt was 31,972 B and case logs were empty. The two bound reads requested 417,705 B and returned 417,703 B. Both children forked, both gradients and updates returned and 14 update rows were paid. Four forwards completed in order 22/7/22/7, 44 score rows returned, and the final 22-row prediction stopped before forwarding. Native32 conversions totaled 356. The original checkpoint, owner, legacy RNG and 14 reused pins held. Protocol, runner, spent markers and partial receipts remain at artifacts/runs/push17-private-continuation-20261109/.

The guard refused the fifteenth selected snapshot after 14 returns and 244,608 B copied. A source-only AST check via .venv/Scripts/python.exe -B - confirmed one checkpoint restoration snapshot, two source witness/scoring snapshots and six per complete arm. Each arm's SGD uses three snapshots, including the detached copy inside _require_head_source. The fixed full path would require 15 snapshots and 262,080 B. The unexecuted last copy would have been for the ordinary prediction. The original limit was enforced and is unchanged.

Independent partial POST read 18,541 B once and accepted the terminal failure, accounting and source attribution. Its result selector missed the nested comparison object, so the reviewer checked the score arithmetic from the lead's projection without another receipt read. The numerical values above were directly extracted by the lead. Independent full comparative acceptance is open.

Reviewed and rechecked SHA-256 values, in readout, fixture, runner, protocol and launcher order:

~~~text
da904603e7a954a29679605c7ace04cc1179b492ca698f71bc65d59538587104
b95a9fd96d1a5f32a8ed604c64c49c570131f4803a1b650c5812a65ca527e5e1
f5248913d5d0ef3abd10b2d9de94b076bc58f0fdba70d3d3f023498567066db7
c89f351cff2f474018f4f6259932199fddb5d89e4c7c0a327247e594abc8b592
7155b09c288185130a21fb8903a90606c47f92d8b8f7a0aa456bcbc4672465ad
~~~

## Handoff

The software and focused checks are complete for the scoped increment. #443 remains open on the incomplete comparison. No extra original-data read, model update, native physics, held-out evaluation, full suite, clean clone, CI or release check ran. The broader acquisition, retention, context-return, comparative science and release requirements remain open.

Next extract the existing one-arm execution into a shared private helper and literal-test an ordinary-only readout that reuses the exact fixed rows and BP policy. Before original data or further training, independently review a separate completion protocol with an explicitly justified allowance for recomputing the missing ordinary endpoint. The first ordinary update stays paid. If the completion case is justified, reuse the retained exact baseline and Push-window scores, with no repeat of either completed readout or the Push update.
