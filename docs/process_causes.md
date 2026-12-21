# WM-811K pattern classes and plausible front-end process causes

A wafer-map pattern says *where* dies failed, not *why*. The table lists causes that public sources
associate with each spatial signature. They are hypotheses to check against tool history, lot genealogy and
in-line metrology; the WM-811K dataset itself has no process records, so none of them can be confirmed here.
The process-area column is this project's reading of the cited cause.

| Pattern | Spatial signature | Cause reported in public sources | Process area (interpretation) |
|---|---|---|---|
| Center | failing dies concentrated around the wafer centre | irregular RF operation or unusual liquid flow [S1]; chemical stains or mechanical equipment faults [S2] | deposition / etch chamber centre effects; spin-coat or clean dispense (litho track, wet clean) |
| Donut | ring of fails with a passing centre | residue resistant to removal during photoresist cleaning [S1]; tooling problems [S2], with a published failure-analysis case [S5] | litho (resist strip / clean); deposition or etch tooling |
| Edge-Loc | cluster on a local arc of the edge | irregular temperature annealing or load-lock valve impurities [S1, citing S3]; uneven polishing or edge-die effects for edge zones [S2, citing S4] | thermal processing, load-lock handling, CMP edge profile |
| Edge-Ring | fails all the way round the periphery | anomalous temperature regulation during RTP or a cold process [S1] | thermal processing (RTP); etch / deposition edge uniformity |
| Loc | compact cluster in the interior | vacuum-pressure differences from slit-valve leaks, poor pump operation or vibration [S1] | equipment vacuum hardware, handling |
| Near-full | almost every die fails | photoresist rupture from electron overcharge in plasma ion implant [S1] | implant; also gross mis-processing of a whole wafer |
| Random | fails scattered without structure | abnormal vacuum, gas or fluid eruption [S1] | particles / contamination from deposition, etch or clean |
| Scratch | thin connected line of fails | mechanical damage by transfer robots, handling or CMP [S1] | wafer handling; CMP |

## Sources

<!-- numbers:off -->
* [S1] J. S. Shin, M. J. Kim, D. H. Lee, "A framework for detecting unknown defect patterns on wafer bin
  maps using active learning," *Expert Systems with Applications*, vol. 255, 125378, 2024,
  doi: 10.1016/j.eswa.2024.125378. The class-to-cause table is reproduced in Table 1 of Y. Kim, J. Im,
  M. N. Baitha, K. Kim, "Bridging Quantum Computing Paradigms toward Semiconductor Yield: A Controlled
  CV-versus-DV Comparison on Wafer-Map Defect Classification," arXiv:2607.00961 (open access), which is
  where the wording above was read.
* [S2] A. A. Ezzat, S. Liu, D. Hochbaum, Y. Ding, "A Graph-Theoretic Approach for Spatial Filtering and Its
  Impact on Mixed-type Spatial Pattern Recognition in Wafer Bin Maps," arXiv:2006.13824 (open access).
* [S3] C. K. Hansen, V. N. Nair, D. J. Friedman, "Monitoring wafer map data from integrated circuit
  fabrication processes for spatially clustered defects," *Technometrics*, vol. 39, no. 3, pp. 241-253, 1997.
* [S4] S. P. Cunningham, S. MacKinnon, "Statistical methods for visual defect metrology," *IEEE Trans.
  Semiconductor Manufacturing*, vol. 11, no. 1, pp. 48-53, 1998.
* [S5] S. Neo et al., "Failure analysis methodology on donut pattern failure due to photovoltaic
  electrochemical effect," *Microelectronics Reliability*, vol. 76, pp. 255-260, 2017.
* Pattern definitions: M.-J. Wu, J.-S. R. Jang, J.-L. Chen, "Wafer Map Failure Pattern Recognition and
  Similarity Ranking for Large-Scale Data Sets," *IEEE Trans. Semiconductor Manufacturing*, vol. 28, no. 1,
  pp. 1-12, 2015, doi: 10.1109/TSM.2014.2364237.
<!-- numbers:on -->

Sources differ: [S1] ties Edge-Ring to thermal processing, while other papers link edge signatures to
etch or polishing. That disagreement is the reason the Analyze phase treats every mapping as a hypothesis.
