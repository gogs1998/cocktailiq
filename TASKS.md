# ✅ CocktailIQ — Followable Task List

## Track A — Research Accuracy (do first)
1. **Assemble Gold dataset (1–2k classics)**  
   - Normalize to ml; tag techniques (shake/stir/blend/build)  
   - Map ingredient aliases → canonical names  
   - Join chemistry (FlavorDB/FooDB); record `chem_confidence`

2. **Ingredient Encoder (GAT + multi‑task heads)**  
   - Train baseline node2vec → replace with GAT encoder  
   - Add sensory heads (sweet/sour/bitter/salty/umami/astringent/heat/aroma)  
   - Calibrate (isotonic/temperature); evaluate cluster purity & MRR

3. **Technique Transforms (non‑linear MLPs)**  
   - Build `T_shake`, `T_stir`, `T_build`, `T_blend` with physics clamps  
   - Validate ABV/dilution MAE on tagged subsets

4. **Balance & Harmony**  
   - Fit GMM centroids (Sour/Spirit‑forward/Spritz/…); compute scores  
   - Tune α,β,γ in Compat via Bayesian optimization

5. **Evaluation Harness**  
   - Create `/eval/benchmarks/*.json` fixtures  
   - Implement similarity/substitution/technique/balance tests  
   - Run ablations: −chemistry prior / −technique MLPs / −heads

6. **Human‑in‑the‑Loop**  
   - Set up expert comparisons (10–20/week)  
   - Active‑learning sampler for uncertain pairs

## Track B — Product (after A has baselines)
7. **Recommender APIs**  
   - `/similar`, `/substitute`, `/balance` on validated models

8. **Inventory & Generator**  
   - Target‑profile optimizer + basic GA; enforce constraints  
   - UI readouts: Balance Meter, Harmony bar, Similar grid

9. **Demo UI**  
   - Streamlit prototype → React later

## Always‑On
- Version datasets (DVC), pin seeds, write model cards, track metrics in `/reports/`.

