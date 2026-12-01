# The volume number, and how Silhouette can use it

Silhouette's `Garment.volume` is **garment width / body width** at the garment's zone, read from a worn photo
(`src/silhouette/vision/volume.py`): the median (tops) or p90 (bottoms, hip to hem, against hip width) over the
zone's rows. That needs a person in the photo.

From a 3D garment we have no body, so `mg/shape_profile.py` measures the garment against its own reference width:

| kind | reference width | `volume` | extra |
|---|---|---|---|
| bottom | the waistband (top 8% of its length) | p90 width from 15% down to the hem / reference | `hem_over_ref` |
| top, outer | the narrowest torso width between 25% and 60% of its length, sleeves cut away | p90 torso width over 10–100% / reference | |
| dress, jumpsuit | the same narrowest torso width | upper zone (5–35%) | `volume_lower` (45–100%) |

All are ratios, so they don't depend on scale. Every garment also gets `length_over_ref`, `max_width_over_ref`,
`depth_over_width` and a 20-point `width_curve` (width at 20 heights / reference).

**How close is it to Silhouette's number?** For bottoms, the waistband sits on the body, so width / waistband is
close to width / hip-or-waist width. For tops the narrowest torso width includes ease, so the 3D volume reads
lower than the worn one by roughly the garment's ease. That's a constant-ish offset per fit, which one calibration
can absorb: for the garments that have both a hand-judged Silhouette volume and a photo, run
`python -m mg.infer --image ... --kind ...` and fit volume_silhouette ≈ a·volume_3d + b per kind. Do that on the
Mac with your own photos; they never need to leave it.

**Using it:** `infer.py --image photo.png --kind bottom` writes `<photo>_measures.json` with `volume` (and
`volume_lower` for dresses), the same field names as Silhouette's garment model, so the value can go straight into
a wardrobe entry once calibrated. The test-set evaluation reports how far the 3D volume from one photo is from the
ground-truth mesh's (`measure/volume_abs_err`), which is the honest error bar to quote.
