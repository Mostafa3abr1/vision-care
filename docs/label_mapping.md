# ODIR-5K Label Mapping & Data Quality Notes

## 1. Multi-Label Target Definition
Each eye is mapped to two binary targets: **`[dr, glaucoma]`** (`0` or `1`), trained with `sigmoid` + `BCEWithLogitsLoss`.
- **Normal** = `[0, 0]` (`dr=0, glaucoma=0`)
- **Diabetic Retinopathy (DR)** = `[1, 0]`
- **Glaucoma (suspected)** = `[0, 1]`
- **Co-occurring DR + Glaucoma** = `[1, 1]`

## 2. Keyword Mapping Rules
Keywords are parsed directly from `Left-Diagnostic Keywords` (for `*_left.jpg`) and `Right-Diagnostic Keywords` (for `*_right.jpg`) in `archive/full_df.csv`, splitting on both ASCII `,` and full-width Chinese `，`.

- **DR (`dr = 1`)** if any of the following lowercase keywords appear:
  - `diabetic retinopathy`
  - `mild nonproliferative retinopathy`
  - `moderate non proliferative retinopathy`
  - `severe nonproliferative retinopathy`
  - `proliferative diabetic retinopathy`
  - `severe proliferative diabetic retinopathy`
  - `suspicious diabetic retinopathy`
  - `suspected diabetic retinopathy`
  - `suspected moderate non proliferative retinopathy`
- **Glaucoma (`glaucoma = 1`)** if any of the following lowercase keywords appear:
  - `glaucoma`
  - `suspected glaucoma`
- **Normal (`dr = 0, glaucoma = 0`)**:
  - Kept only if `"normal fundus"` is present and all other keywords (if any) are benign modifiers (`"lens dust"` or duplicate `"normal fundus"`).
- **Excluded**:
  - Eyes where `dr == 0` and `glaucoma == 0` and `"normal fundus"` is not the sole finding (e.g., sole findings of cataract, AMD, hypertensive retinopathy, pathological myopia, drusen, epiretinal membrane, etc.).
  - Eyes with `dr == 1` or `glaucoma == 1` that also carry secondary tags (e.g., `cataract`, `laser spot`, `lens dust`) are **kept**.

## 3. Data Quality Findings
1. **`full_df.csv` `labels` column is truncated to single-label:** Every row in `full_df.csv` has `len(labels) == 1`, which silently drops co-occurring diseases (e.g., 33 eyes have both DR and Glaucoma in their diagnostic keywords, yet `labels` only kept one of them). Parsing the eye-specific diagnostic keywords directly fixes this.
2. **Mixed comma delimiters:** Diagnostic keywords use both ASCII commas (`,`) and full-width Chinese commas (`，`).
3. **Training Images vs. `full_df.csv` count:** `ODIR-5K/Training Images` has 7,000 files, while `full_df.csv` and `preprocessed_images` contain 6,392 eye rows (3,358 unique patient IDs).
4. **Normal + benign modifiers:** 55 normal eyes include `lens dust`, 2 have duplicate `normal fundus，normal fundus`, and 1 has `epiretinal membrane，normal fundus，lens dust` (excluded because of epiretinal membrane).
5. **Preprocessed vs. Raw resolution:** `archive/ODIR-5K/ODIR-5K/Training Images` have varying native resolutions (e.g., `2048x1536`, `3456x2304`, `2976x2976`), whereas `archive/preprocessed_images` are all `512x512`.
