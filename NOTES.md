# NOTES

Quick points & observations from experiments

---

## Threshold Tuning
- Tried thresholds: 0.4, 0.5, 0.6, 0.7  
- Lower thresholds (0.4, 0.5) gave better recall but sometimes pulled noisy docs.  
- Higher thresholds (0.6, 0.7) → precision went up but recall dropped.  
- Balance point looked best around **0.5**.

---

## Calibration Curves
- Both Local and Azure curves show slightly over-confident predictions (cluster near 0.6–0.7).  
- Still mostly well-aligned → model confidence ≈ actual accuracy.  
- Azure & Local behave quite similar.

---

## Confidence Histograms
- Most correct answers are in the **0.6–0.7 range**.  
- Incorrect ones cluster low, but a few slipped into mid-scores.  
- Suggests thresholding is effective.

---

## Recall / MRR / nDCG Plots
- **Recall** falls as threshold increases → stricter filtering hurts coverage.  
- **MRR** and **nDCG** track similarly: strong at 0.4–0.5, weaker later.  
- Indicates the system finds the right doc early (high ranking quality at lower thresholds).

---

## Stress Test
- Added typos (`hospiatl`, `TATf`) and mixed queries (English + Hindi).  
- System handled simple variations (“room kiraya limit” worked).  
- Some adversarial cases still fail (fraud detection queries didn’t trigger).  
- Future improvement: expand synonyms + typo tolerance.

---

## Local vs Azure
- Azure mode generally gives **slightly higher precision**.  
- Local + reranker performs solid too, cheaper if cloud not required.  
- Grounding scores consistent across both.

---

## Next Steps
- Add typo correction / synonym expansion.  
- More diverse synthetic test cases.  
- Tune reranker threshold separately from retriever.
