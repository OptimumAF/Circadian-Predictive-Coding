# Trace a cost cell to its shared evidence

Use the [arm and seed index](cost-index.md) to find a row of `costs.csv`.
Match its **context_index, family and seed** to one row of the index below.
The same three keys identify the record in `contexts.csv`. This connects
**560 arm cells to 60 shared contexts** without publishing proof contents.

For example, replay seed 101 uses context 10. Cells 30–37 cover its eight
arms, including `backprop_off` and `backprop_on`. Gating seed 101 uses context
0 and cells 0–2. Joining by seed alone would mix two distinct groups. For
a paired comparison, resolve each arm through its own cell index first.
Keep the stored order even if you sort the display.

## Read the byte ranges

Each `json_pointer` has the form
`/cost_references/projection/seed_contexts/i`. The last component is the
zero-based context index. The pointer identifies the same value in both
complete files. Byte offsets start at zero in either complete file. The
compact input supplies the links. Its bytes have a different layout.

For each prefix in this field key, `contexts.csv` gives `_offset`, `_length`
and `_sha256`. The index shows **first through last, inclusive**.
In a half-open byte view the stop position is one past the last byte.

```text
first = offset
last = offset + length - 1
CSV line in original order = context_index + 2
```

| CSV prefix | Value addressed inside the inspection |
| --- | --- |
| `context` | Whole seed object, including family, seed and all three fields below |
| `legacy_train_context` | Original group training facts after separating the arm records |
| `supplemental_guards` | Supplementary guard records, including preserved proof states where recorded |
| `training_roles` | Stored references to the original training roles |

The hash covers exactly the indicated bytes, including interior indentation
and line breaks. Exclude the leading field label, trailing comma and following
LF. The three child values sit inside their parent. Adding all four lengths
would count the children twice. Even an empty collection occupies bytes.
Only the CSV carries slice hashes. Both tables omit proof contents and role
identifiers. Keep the inspections private. Leave role references unresolved.

## Why the identities differ

The [original join](p611-confirmation-cost-join.md) preserved large guard
states and opportunity histories. The early size estimate missed these
shared proofs. The [confirmation report](p611-confirmation-report.md) copied
arm costs and referenced each group by pointer. The [compact reader](../src/app/historical_cost_input.py)
checks those declarations, checkpoint sizes and recorded work. This index
also checks the original bytes behind the links.

The enclosing projection contains cells, work and interpretation as well
as the contexts. Its independent identity uses sorted, two-space ASCII JSON.
Remove four columns of enclosing indentation from continuation lines of
the projection value and append one LF. The result must match **103,705,403
bytes**, SHA-256 `42bbe9049ddd863cf8daa7cca0dc4d62bd26ba9f1be5f7ae05be300107e27868`.
This normalization applies only to that whole projection. Keep original
indentation for every table address and digest. Reformatting the source,
changing line endings or substituting character offsets breaks the lookup.

## Keep the units separate

The [resource accounting](resources-reading.md) counts shared supply once
per family and seed. Historical retained array storage before copies totals
46,080 bytes, including 7,680 shared bytes and 38,400 model-owned bytes.
Serialized proof length measures file space. It cannot measure model
capacity, worker RSS or guard effort. Keep rejected replay executions in
the recorded optimizer work. Whole-process timing and peak samples give
no per-arm breakdown. The repeat publication adds no independent seed.

The [original publication and readback](p611-confirmation-cost-join.md)
checked the upstream bundles, sources and audit. This address check uses
three saved files. It leaves prior failures, study budgets, original
score access restrictions and all scientific decisions in place.

## Check a local export

For an authorized export use physical absolute paths on D: on Windows.
Set `$runs` to the directory directly containing these three private files.
Both inspections must match each other byte for byte.

| Name under the runs directory | Bytes | SHA-256 |
| --- | ---: | --- |
| `p611-confirmation-costs.json` | 112,635,395 | `214ce7ad00f61ca1aac8f85ad1381f50e9fc4235baeec59d7daf6043cc7d81dd` |
| `p611-confirmation-costs-repeat.json` | 112,635,395 | `214ce7ad00f61ca1aac8f85ad1381f50e9fc4235baeec59d7daf6043cc7d81dd` |
| `p611-confirmation-report-cost-input.json` | 1,608,771 | `865112555b1323aeb873521053e51cc163b142ca82a6aa4a4d72aa08b01a3383` |

Choose a new leaf `$new` under an existing parent outside the runs tree.
Keep both trees disjoint and stable. Avoid `..`, links and junctions.
Use the physical checkout root and the project’s resource admission procedure.

```powershell
python -B -m scripts.export_context_addresses --runs-dir "$runs" --output-dir "$new"
```

Each of two passes checks 226,879,561 input bytes in blocks up to 64 KiB.
The first retains one full inspection plus the compact input. The second
checks all three identities again after the two UTF-8 LF tables close.
Require exit zero and a final `manifest.json` with schema
`p611-context-addresses-v1`. Check `python` for the interpreter version.
Match all three `inputs` and both `outputs` by filename, `bytes` and `sha256`.
Before sharing a table, check all 60 entries and 240 spans against the two
pinned identities through the approved independent review. Keep source values
and private paths out of the published records.

Allow at most 64 KiB for `contexts.csv`, 32 KiB for `index.md` and 16 KiB for
the manifest. Ordinary refusals exit 2. Preserve partial files and errors.
Treat an incomplete set as unpublished. Each attempt needs a fresh leaf.

## Verified export

On January 1, 2027 the exporter at `ce5a82b8` checked the three inputs
twice. A separate readback of the first inspection, the compact file and
the export matched all 560 cells, the work records, the standalone
projection and all 240 spans. Both tables use the same addresses.
The readback monitor saw the launcher only, so the readback worker's peak
memory is unknown. No training, fresh evaluation or release took place.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `contexts.csv` | 22,934 | `eff8375b462f160159eaec63d3d5f2e87f06d02d160c33f74f285a3c218166f8` |
| `index.md` | 7,300 | `f39305e9b7bade028e64236c91c6cfbdec8b86b0cf7fcfe9085ab83cf2354793` |
| `manifest.json` | 688 | `eda68e97befa0725a6cf8dab1e4be70eb435ad4e452b887cfc83ac01d4d7d58b` |

## Verified context index

### Context byte ranges

Match `context_index`, family and seed in `costs.csv` and `contexts.csv`.
A family shares one context across its arms for that seed. Gating and
replay reuse seed labels. Keep their contexts separate.

Both identical inspections use these zero-based, inclusive byte ranges.
For each value, start at its absolute offset and take exactly its length
in bytes. Check the saved SHA-256 against those bytes. Keep the original
indentation and internal line breaks. Stop before any following comma or LF.

A short span can hold an empty collection. Its size measures serialized
text. Rollback work still counts. Per-arm time and peak RSS remain unknown.

| Context | Family | Seed | Context bytes | Legacy training bytes | Supplemental guard bytes | Training role bytes |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | gating | 101 | 1728208–1744396 | 1728274–1729206 | 1729265–1729266 | 1729297–1744386 |
| 1 | gating | 103 | 1744407–1760600 | 1744473–1745405 | 1745464–1745465 | 1745496–1760590 |
| 2 | gating | 107 | 1760611–1776802 | 1760677–1761609 | 1761668–1761669 | 1761700–1776792 |
| 3 | gating | 109 | 1776813–1792999 | 1776879–1777811 | 1777870–1777871 | 1777902–1792989 |
| 4 | gating | 113 | 1793010–1809201 | 1793076–1794008 | 1794067–1794068 | 1794099–1809191 |
| 5 | gating | 127 | 1809212–1825406 | 1809278–1810210 | 1810269–1810270 | 1810301–1825396 |
| 6 | gating | 131 | 1825417–1841606 | 1825483–1826415 | 1826474–1826475 | 1826506–1841596 |
| 7 | gating | 137 | 1841617–1857806 | 1841683–1842615 | 1842674–1842675 | 1842706–1857796 |
| 8 | gating | 139 | 1857817–1874011 | 1857883–1858815 | 1858874–1858875 | 1858906–1874001 |
| 9 | gating | 149 | 1874022–1890211 | 1874088–1875020 | 1875079–1875080 | 1875111–1890201 |
| 10 | replay | 101 | 1890222–1918952 | 1890288–1903762 | 1903821–1903822 | 1903853–1918942 |
| 11 | replay | 103 | 1918963–1947698 | 1919029–1932503 | 1932562–1932563 | 1932594–1947688 |
| 12 | replay | 107 | 1947709–1976442 | 1947775–1961249 | 1961308–1961309 | 1961340–1976432 |
| 13 | replay | 109 | 1976453–2005181 | 1976519–1989993 | 1990052–1990053 | 1990084–2005171 |
| 14 | replay | 113 | 2005192–2033925 | 2005258–2018732 | 2018791–2018792 | 2018823–2033915 |
| 15 | replay | 127 | 2033936–2062672 | 2034002–2047476 | 2047535–2047536 | 2047567–2062662 |
| 16 | replay | 131 | 2062683–2091414 | 2062749–2076223 | 2076282–2076283 | 2076314–2091404 |
| 17 | replay | 137 | 2091425–2120156 | 2091491–2104965 | 2105024–2105025 | 2105056–2120146 |
| 18 | replay | 139 | 2120167–2148903 | 2120233–2133707 | 2133766–2133767 | 2133798–2148893 |
| 19 | replay | 149 | 2148914–2177645 | 2148980–2162454 | 2162513–2162514 | 2162545–2177635 |
| 20 | sleep | 151 | 2177656–2428758 | 2177721–2178676 | 2178735–2413626 | 2413657–2428748 |
| 21 | sleep | 157 | 2428769–2679814 | 2428834–2429789 | 2429848–2664684 | 2664715–2679804 |
| 22 | sleep | 163 | 2679825–2930956 | 2679890–2680845 | 2680904–2915827 | 2915858–2930946 |
| 23 | sleep | 167 | 2930967–3182060 | 2931032–2931987 | 2932046–3166929 | 3166960–3182050 |
| 24 | sleep | 173 | 3182071–3433131 | 3182136–3183091 | 3183150–3418000 | 3418031–3433121 |
| 25 | sleep | 179 | 3433142–3684219 | 3433207–3434162 | 3434221–3669085 | 3669116–3684209 |
| 26 | sleep | 181 | 3684230–3935298 | 3684295–3685250 | 3685309–3920168 | 3920199–3935288 |
| 27 | sleep | 191 | 3935309–4186386 | 3935374–3936329 | 3936388–4171256 | 4171287–4186376 |
| 28 | sleep | 193 | 4186397–4437523 | 4186462–4187417 | 4187476–4422393 | 4422424–4437513 |
| 29 | sleep | 197 | 4437534–4688581 | 4437599–4438554 | 4438613–4673447 | 4673478–4688571 |
| 30 | schedule | 199 | 4688592–12532449 | 4688660–4840202 | 4840261–12517321 | 12517352–12532439 |
| 31 | schedule | 211 | 12532460–20379057 | 12532528–12684822 | 12684881–20363923 | 20363954–20379047 |
| 32 | schedule | 223 | 20379068–28225626 | 20379136–20531339 | 20531398–28210494 | 28210525–28225616 |
| 33 | schedule | 227 | 28225637–36071162 | 28225705–28377868 | 28377927–36056031 | 36056062–36071152 |
| 34 | schedule | 229 | 36071173–43916731 | 36071241–36223358 | 36223417–43901599 | 43901630–43916721 |
| 35 | schedule | 233 | 43916742–51759813 | 43916810–44068295 | 44068354–51744680 | 51744711–51759803 |
| 36 | schedule | 239 | 51759824–59605216 | 51759892–51911924 | 51911983–59590085 | 59590116–59605206 |
| 37 | schedule | 241 | 59605227–67450618 | 59605295–59756906 | 59756965–67435484 | 67435515–67450608 |
| 38 | schedule | 251 | 67450629–75296776 | 67450697–67602863 | 67602922–75281642 | 75281673–75296766 |
| 39 | schedule | 257 | 75296787–83143337 | 75296855–75449156 | 75449215–83128203 | 83128234–83143327 |
| 40 | combined | 277 | 83143348–84908156 | 83143416–84892956 | 84893015–84893016 | 84893047–84908146 |
| 41 | combined | 281 | 84908167–86667097 | 84908235–86651902 | 86651961–86651962 | 86651993–86667087 |
| 42 | combined | 283 | 86667108–88429932 | 86667176–88414733 | 88414792–88414793 | 88414824–88429922 |
| 43 | combined | 293 | 88429943–90189084 | 88430011–90173891 | 90173950–90173951 | 90173982–90189074 |
| 44 | combined | 307 | 90189095–91947035 | 90189163–91931837 | 91931896–91931897 | 91931928–91947025 |
| 45 | combined | 311 | 91947046–93705065 | 91947114–93689877 | 93689936–93689937 | 93689968–93705055 |
| 46 | combined | 313 | 93705076–95467972 | 93705144–95452777 | 95452836–95452837 | 95452868–95467962 |
| 47 | combined | 317 | 95467983–97228896 | 95468051–97213705 | 97213764–97213765 | 97213796–97228886 |
| 48 | combined | 331 | 97228907–98988742 | 97228975–98973551 | 98973610–98973611 | 98973642–98988732 |
| 49 | combined | 337 | 98988753–100749041 | 98988821–100733850 | 100733909–100733910 | 100733941–100749031 |
| 50 | parent | 359 | 100749052–101925716 | 100749118–101910521 | 101910580–101910581 | 101910612–101925706 |
| 51 | parent | 367 | 101925727–103102664 | 101925793–103087474 | 103087533–103087534 | 103087565–103102654 |
| 52 | parent | 373 | 103102675–104279112 | 103102741–104263917 | 104263976–104263977 | 104264008–104279102 |
| 53 | parent | 379 | 104279123–105455449 | 104279189–105440257 | 105440316–105440317 | 105440348–105455439 |
| 54 | parent | 383 | 105455460–106631203 | 105455526–106616009 | 106616068–106616069 | 106616100–106631193 |
| 55 | parent | 389 | 106631214–107807397 | 106631280–107792209 | 107792268–107792269 | 107792300–107807387 |
| 56 | parent | 397 | 107807408–108984129 | 107807474–108968938 | 108968997–108968998 | 108969029–108984119 |
| 57 | parent | 401 | 108984140–110160285 | 108984206–110145097 | 110145156–110145157 | 110145188–110160275 |
| 58 | parent | 409 | 110160296–111336707 | 110160362–111321515 | 111321574–111321575 | 111321606–111336697 |
| 59 | parent | 419 | 111336718–112512574 | 111336784–112497383 | 112497442–112497443 | 112497474–112512564 |
