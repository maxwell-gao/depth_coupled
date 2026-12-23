# Theory Notes

## Output error law

For an equal-weight average of L estimates with errors e_l, the mean square error is

R_L = C_L + (A_L-C_L)/L,

where A_L is the mean diagonal error product and C_L is the mean off-diagonal product. This identity applies to the stated average estimator. It does not prove that a serial Transformer is such an estimator. It is not a formula for the learning rate at layer l.

## Layer update geometry

The final logits change by sum_l J_l d_l at first order. A local CE quadratic has a layer-group Gram G_ij = (J_i d_i)^T H_CE (J_j d_j), averaged across a batch. This matrix describes the chosen directions d_i. It is not the full Jacobian Gram or the true Hessian. Each change in d_i changes G.

## Main bridge

H1 proposes that readout error geometry is a useful predictor of function-update geometry. This is not implied by the error law. Measure this bridge before an optimizer is proposed as a consequence of inverse-depth scaling.

## Scope of novelty

Layerwise LR, trust-region steps, and quadratic allocation are established ideas. New evidence would require a predictive depth model and an end-to-end cost advantage against strong baselines. Report prior work and negative results.

## Selected reading

- Inverse Depth Scaling From Most Layers Being Similar: https://arxiv.org/abs/2602.05970
- Emergent Inverse-Depth Scaling From Nonlinearity In Attention: https://arxiv.org/abs/2610.11063
- One LR Doesn't Fit All: https://arxiv.org/abs/2605.22297
- Sharpness Disparity Principle: https://proceedings.mlr.press/v267/wang25dl.html
- SOAP: https://arxiv.org/abs/2409.11321

## Reference checks before the natural-text pilot

SOURCE: [Inverse Depth Scaling From Most Layers Being Similar](https://arxiv.org/html/2602.05970v2). The main analysis distinguishes training error from discretization error. Its ensemble account uses a quadratic loss expansion near an optimum and weakly related layer errors. Early training can also give inverse-depth scaling in a model with smooth dynamics. Thus an observed exponent near one does not identify the mechanism. The LLM fit separates width, depth, and data terms and neglects higher-order interactions. Our small depth study cannot establish that decomposition by itself.

SOURCE: [Emergent Inverse-Depth Scaling From Nonlinearity In Attention](https://arxiv.org/html/2610.11063v1). The exact ensemble identity uses a simplified ICL model with separate input and label streams, fixed context states, and a linear readout. The final prediction is an average of layer predictions. Shared error gives a plateau. Differences between layer errors give the reducible term. The paper does not prove the same identity for natural-text cross-entropy or serial logit-lens readouts.

INFERRED: Neither result gives an equality between readout covariance and parameter-update geometry. We must test that relation. Failure of our readout proxy is a limited result. It cannot reject every ensemble explanation of depth scaling.

## A sufficient bridge condition to test

INFERRED: Let each layer error be a vector e_l in a common output space. Let its function update be u_l. If u_l = a Q e_l for all layers, with a common scale a and a map Q that preserves the selected error metric under the CE Fisher metric, then the two Gram matrices are proportional. This requires the same examples, the same centering convention, and the same metric. Layer-specific scales instead give a diagonal congruence and need not preserve eigenvectors.

INFERRED: More generally, u_l = a Q e_l + r_l adds error-update and residual Gram terms. A useful spectral prediction requires those terms to be small in operator norm relative to the relevant eigengap. The observed scalar true-token NLL covariance discards output directions. It cannot alone establish the sufficient bridge condition. Held-out prediction can support a statistical relation, but cannot prove the stated mechanism.

SPECULATIVE: Shared readout errors may add information beyond layer position and update norms. The frozen H1 comparison must test that added information. We will not infer a useful optimizer from covariance similarity alone.

## Optimization controls

SOURCE: [One LR Does Not Fit All](https://arxiv.org/html/2605.22297v3) uses a Hill estimate from the upper half of weight-correlation eigenvalues. Its learning-rate map assigns larger rates to larger estimated exponents. The method treats embeddings separately, smooths rate changes, and restricts spectrum updates to an early training phase. Our H1 control records the Hill estimate and other weight statistics. This diagnostic alone is not an implementation of that optimizer.

SOURCE: [The Sharpness Disparity Principle](https://proceedings.mlr.press/v267/wang25dl.html) compares parameter block types. It estimates mean Fisher diagonal entries from gradients with labels sampled from the model distribution. The token count times the squared mean gradient gives an unbiased trace estimate under independent sampled labels. Our diagnostic averages by parameter count within each Transformer layer group. This differs from the paper's grouping by block type. We retain four draws to expose sampling variation. It is a Fisher trace proxy, not the largest Hessian eigenvalue.

SOURCE: [SOAP](https://arxiv.org/html/2409.11321v2) applies Adam in a basis defined by matrix-gradient second moments. It updates those moments and refreshes the basis less often. Basis rotation and factor storage add costs. The idealized relation with Adafactor uses assumptions that differ from running averages in practical training. SOAP is a reference for an optional H2 baseline. It does not establish a relation with inverse-depth errors.

SOURCE: [Bottom-up Policy Optimization](https://arxiv.org/html/2512.19673v3) reads internal layer and module states through an output matrix and studies their entropy during reinforcement learning. Those distributions motivate a diagnostic, not independent ensemble members. This project keeps the next-token objective and does not add internal-policy supervision.

## Numerical amendment before test measurements

MEASURED: The original primary probe queue stopped on calibration job `h1_probe_fit_d8_s33_k4096_r991`. Eight earlier jobs passed. No primary test job had run and no H1 prediction score had been computed. The largest scale disagreement was about 46 percent. All nine original probe jobs and their costs are retained. The original frozen sources are in `results/protocol_v1/frozen_source.zip`.

MEASURED: `numerical_diagnosis_01` compared the worst saved calibration document with an independent fp64 forward-mode JVP. The original scales gave the same errors in fp32 and fp64. The midpoint Gram differed from the JVP Gram by about 109 percent. At fixed scales 0.001, 0.002, and 0.004 in fp64, the largest relative difference from the JVP was 0.00002712. This supports finite-step nonlinearity as the cause. A full sixteen-document calibration validation then passed with maximum scale disagreement 0.00002034.

The amendment in `configs/h1_numerics_v2.json` changes only measurement precision and finite-difference scales. The actual AdamW candidate and independent controls still use fp32. Readouts and finite differences use fp64. The 5 percent numerical threshold, data windows, update batches, predictors, statistical metrics, bootstrap, and H1 gate are unchanged. All sixty probes must be measured again with `_n2` names. The original numerical failure is not evidence against H1. No H2 claim can follow until the amended H1 measurements and predictive gate pass.
