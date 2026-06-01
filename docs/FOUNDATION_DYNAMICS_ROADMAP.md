# Foundation Model + Dynamics Roadmap

## Design Goal

Your original idea is now formalized as a QuantLab research path:

```text
pretrained time-series foundation models
+ A-share multifactor dataset
+ DDE / delay-feedback dynamics features
+ dormant awakening strategy rules
+ walk-forward quality gate
→ latest_scores.csv
→ inference bundle (pkl / pt / yaml / manifest)
→ Hugging Face Space front end
```

The important boundary is: foundation models are candidates, not automatic truth. They must beat or complement the tabular baseline before being allowed into the production inference bundle.

## Research Findings

| Candidate | Hub / Repo | License | Best QuantLab Role | Decision |
| --- | --- | --- | --- | --- |
| TimesFM 2.5 | `google/timesfm-2.5-200m-transformers` | Apache-2.0 | zero-shot forecast, later PEFT/LoRA fine-tune | first production-adjacent candidate |
| Chronos-2 | `amazon/chronos-2` | Apache-2.0 | zero-shot probabilistic benchmark | first benchmark candidate |
| MOMENT | `AutonLab/MOMENT-1-small` | MIT | embeddings, anomaly/imputation/classification research | research candidate |
| Moirai 2.0 | `Salesforce/moirai-2.0-R-small` | CC-BY-NC-4.0 | research-only forecast benchmark | do not use for production scoring unless license is resolved |
| Qlib | `microsoft/qlib` | MIT | quant research workflow reference: Alpha158/Alpha360, LightGBM, rolling workflow | architectural reference |

## Why Not Directly Replace QuantLab with a Foundation Model?

Financial selection is a cross-sectional ranking problem with regime shifts, transaction costs, liquidity constraints, and delayed reactions. A pretrained forecaster can provide a useful signal, but it should be tested against:

- Alpha158/HistGB baseline
- QuantLab tabular models
- dormant awakening rule score
- DDE/dynamics feature-augmented models
- walk-forward top-k portfolio results

## DDE / Dynamics Layer

The two attached strategy notes are translated into these QuantLab concepts:

| Concept | QuantLab Implementation |
| --- | --- |
| `x(t+1)=F[x(t),x(t-tau),u(t)]` | `quantlab/dynamics_features.py` |
| delay feedback | `dde_delay_corr_5`, `dde_delay_corr_10`, `dde_max_lag_corr_20` |
| volatility clustering | `dde_vol_clustering_20` |
| market/sector synchronization | `corr_market_20`, `beta_market_60`, `lead_lag_market_20` |
| Dormant → Waking → Active | `dyn_dormant_score`, `dyn_waking_score`, `dyn_active_score` |
| overheat/reversal | `dyn_overheated_score`, `dyn_reversal_score` |
| personal dormant-awakening strategy | `quantlab/dormant_awakening_features.py` and `experiments/mom_dormant_awakening.yaml` |

This is deliberately feature-first. Full Neural DDE / Neural CDE models should be a later research branch after the feature layer shows value in walk-forward tests.

## Promotion Rule

Only export a model to Space when all are true:

```text
1. no future leakage
2. valid/test or walk-forward RankIC is stable
3. top-k spread is positive after costs
4. model source is written to latest_scores.csv
5. notebook result is reviewed by you
6. inference bundle passes `scripts/check_space_bundle.py --remote`
```

## Implementation Phases

### Phase 1: Now

- Use `notebooks/01_quantlab_research_cockpit.ipynb` as the research UI.
- Use tabular QuantLab baseline as production-safe score.
- Include DDE/dynamics features by default.
- Keep PatchTST weight conservative unless it improves RankIC / top-bottom spread.
- Keep foundation models in benchmark mode until they beat or complement the QuantLab baseline.

### Phase 2: Foundation Benchmarks

- Add zero-shot `TimesFM` and `Chronos-2` benchmark cells.
- Convert their forecasts into cross-sectional ranks.
- Compare against Alpha158/HistGB and QuantLab tabular models.

### Phase 3: Fine-tuning

- Fine-tune TimesFM or MOMENT adapters only if zero-shot has useful signal.
- Promote adapters or neural weights to Space only after the same bundle checks as PatchTST: manifest, feature contract, rollback path, and remote validation.

### Phase 4: Advanced Dynamics

- Add regime simulator / stress test.
- Add Neural CDE or reservoir model only after dynamics features improve the tabular baseline.

## Key Sources

- TimesFM on Hugging Face: https://huggingface.co/google/timesfm-2.5-200m-transformers
- TimesFM GitHub: https://github.com/google-research/timesfm
- Chronos-2 on Hugging Face: https://huggingface.co/amazon/chronos-2
- Chronos GitHub: https://github.com/amazon-science/chronos-forecasting
- MOMENT GitHub: https://github.com/moment-timeseries-foundation-model/moment
- Moirai / Uni2TS GitHub: https://github.com/SalesforceAIResearch/uni2ts
- Qlib GitHub: https://github.com/microsoft/qlib
- torchdde: https://pypi.org/project/torchdde/
- torchcde: https://github.com/patrick-kidger/torchcde
