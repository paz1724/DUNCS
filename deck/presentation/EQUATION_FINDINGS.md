<!-- The equation editor agent's list, 2026-12-31 (brief: EQUATION_BRIEF.md). Slide numbers: the 217-slide deck of 2026-12-31 01:11. Checked by check_equations.py. -->
# Equation review of DOA_AI_Presentation (110 slides, all read)

Count: CLEAR 78, UNCLEAR 27, WRONG 5. Test scripts: `mf_test.py`, `reach.py` in this folder.
In replacement steps: **Title** | `LaTeX` | sentence. "keep" = step stays as it is.

## 0. How slides 11, 12, 13, 25 and A0.4-A0.8 fit the new slide 26

The new chain on slide 26 (M = 1, noise power eta held fixed) needs no derivation of its own for these:
- Gaussian density and product: slide 12, button A0.6. Do not re-derive.
- Best alpha: A0.4 (slides 180, 181). Its step 7 already gives ||x||^2 - |a^H x|^2 / ||a||^2.
- So slide 26 needs **no A0.5 button**. A0.5 stays linked from slide 11.
- Eta: it scales the sum, so it cannot move the argmax. One sentence, button A0.8.
- alpha is unknown, so write P(theta, alpha_t | X) with flat priors on both. Use the same names on slide 12.
- Slide 25: stays free of likelihood talk. No change.
- Slide 11: only make step 2 say argmin (below).
- A0.7, A1.2.2 and A1.3.2 use the same two moves (trace, average). Keep them; slide 26 links none of the three.

## 1. Main slides, in order

| Slide | Grade | Note |
|---|---|---|
| 5, 6, 7, 8, 10 | CLEAR | |
| 11 Least squares | CLEAR | optional: step 2 begins `\hat\alpha_t:=\arg\min_{\alpha_t}J_t\ \Rightarrow\ \mathbf a(\theta)^H\mathbf r_t=0` |
| 12 From noise to likelihood | UNCLEAR | Pr(X\|theta) hides alpha and eta |
| 13 Leftover power decides | UNCLEAR | does not say where alpha and eta go |
| 14 Lowest possible error | **WRONG** | units of B_min; J has no origin |
| 15, 16, 17, 25 | CLEAR | |
| 26 Strongest beam | UNCLEAR | replaced by main session |
| 27, 28, 34, 35, 36, 42, 43, 44, 50 | CLEAR | |
| 51 Sources at right angles to noise | UNCLEAR | a^H E_n = 0 needs E_s spanning A, not shown |
| 52 Echoes hide a direction | UNCLEAR | eigenvalues of R_alpha read as data powers |
| 53, 59 | CLEAR | |
| 60 A fit with a price | **WRONG** | the code does not run B = Gamma A^H M^-1 X |
| 61 Reweighting | UNCLEAR | weight rule from value matching, not from the slope |
| 62 | CLEAR | |
| 68 IAA fit | UNCLEAR | J_g undefined, no reason for R^-1 |
| 69, 70, 76, 77, 78, 84 | CLEAR | |
| 85 Repaired covariance | UNCLEAR | C is divided by its largest singular value in code |
| 86, 87, 93, 94, 95 | CLEAR | |
| 96 Decoder | **WRONG** | h = q + c is not what two decoder layers give |
| 97, 98, 104, 105, 111, 112, 113, 114 | CLEAR | |
| 115 Shifted windows | **WRONG** | sentence of step 5 |
| 116-121, 125, 133, 134, 135, 139 | CLEAR | |
| 140 Training without slopes | UNCLEAR | the update of theta is not shown |
| 148, 149, 156 | CLEAR | 148: optional second button A1.4.2 (why climbing f_m raises the fit) |
| 155 MAP fit, two prices | UNCLEAR | no argmax at start; alpha, eta hidden |
| 157 DU cost | UNCLEAR | where the cost comes from is not shown |
| 158 MAP recipe | **WRONG** | minimum pair gap is 0.3 deg, not 3 deg |

### Slide 12 (UNCLEAR)
1. keep.
2. **All noise values together: multiply** | `\displaystyle\Pr(\mathbf X\mid\boldsymbol\theta,\boldsymbol\alpha)=\prod_{n,t}\Pr(\varepsilon_{n,t}),\qquad\boldsymbol\varepsilon_t=\mathbf x_t-\mathbf A(\boldsymbol\theta)\,\boldsymbol\alpha_t` | For given angles and signals, what is left over must be noise.
3. **Minus the logarithm: a sum** (A0.6) | `\displaystyle\mathcal U(\boldsymbol\theta,\boldsymbol\alpha,\eta):=-\ln\Pr(\mathbf X\mid\boldsymbol\theta,\boldsymbol\alpha)=NT\ln(\pi\eta)+\frac1\eta\sum_t\lVert\mathbf x_t-\mathbf A\boldsymbol\alpha_t\rVert^2` | Signals and noise power are unknown too; the next slide finds them.
Legend: rename Pr(X|theta) to Pr(X|theta, alpha) here and on slide 183.

### Slide 13 (UNCLEAR)
1. **Which angles are most probable?** | `\displaystyle\arg\max\Pr(\boldsymbol\theta,\boldsymbol\alpha\mid\mathbf X)=\arg\max\Pr(\mathbf X\mid\boldsymbol\theta,\boldsymbol\alpha)=\arg\min\ \mathcal U` | Bayes with a flat prior; the minus sign turns max into min.
2. **Put in the best signals** (A0.7) | `\displaystyle\min_{\boldsymbol\alpha}\mathcal U=NT\ln(\pi\eta)+\frac{T\,Q(\boldsymbol\theta)}{\eta},\qquad Q(\boldsymbol\theta):=\frac1T\sum_tJ^{\min}_t=\operatorname{tr}[\mathbf P_A^\perp\hat{\mathbf R}]` | Each snapshot takes its least-squares signal; the average gives the covariance.
3. **Put in the best noise power** (A0.8) | `\hat\eta=Q(\boldsymbol\theta)/N\ \Rightarrow\ \mathcal U_{\min}(\boldsymbol\theta)=NT\ln Q(\boldsymbol\theta)+\text{const}` | Set the slope in eta to zero, then put eta back.
4. **The logarithm grows with Q** | `\hat{\boldsymbol\theta}:=\arg\min_{\boldsymbol\theta}\mathcal U_{\min}(\boldsymbol\theta)=\arg\min_{\boldsymbol\theta}Q(\boldsymbol\theta)` | Maximum likelihood (ML): take the angles that leave the least power.

### Slide 14 (WRONG)
Proof: the legend gives CRB in rad^2 and B_min in deg. sqrt(rad^2) is rad, so step 5 is off by 180/pi = 57.3. The code applies `rad2deg` (`eval_150.crb_scene`). Also "Collect it over all snapshots" does not say what J is.
Steps 1-2 keep. Then:
3. **How much do the data tell?** | `\displaystyle\mathbf J_{mm'}:=\mathbb E\Big[\frac{\partial^2\min_{\boldsymbol\alpha}\mathcal U}{\partial\theta_m\,\partial\theta_{m'}}\Big],\qquad\mathbf J=\frac{2T}{\eta}\operatorname{Re}\big[(\dot{\mathbf A}_\perp^H\dot{\mathbf A}_\perp)\odot\mathbf P^T\big]` | J is the curvature of the surprise, best signals put in.
4. **A sharp valley allows a small error** | `\mathbb E\big[(\hat\theta_m-\theta_m)^2\big]\ \ge\ \operatorname{CRB}(\theta_m):=\big[\mathbf J^{-1}\big]_{mm}` | The Cramér-Rao bound holds for every method without a bias.
5. **All sources together, in degrees** | `B_{\min}:=\frac{180^\circ}{\pi}\sqrt{\operatorname{CRB}(\theta_1)+\operatorname{CRB}(\theta_2)}` | Our score adds the squared errors, so we compare with this sum.

New derivation slide "Where J comes from" (button on step 3):
1. **The noise-free snapshot** | `\mathbf x^0_t:=\mathbf A\boldsymbol\alpha_t,\qquad\mathbb E\,\mathcal U\ \text{grows by}\ \tfrac1\eta\sum_t\lVert\delta\mathbf x^0_t\rVert^2` | A wrong guess costs the squared change of the noise-free data.
2. **Move one angle a little** | `\delta\mathbf x^0_t=\sum_m\dot{\mathbf a}_m\,\alpha_{m,t}\,\delta\theta_m+\mathbf A\,\delta\boldsymbol\alpha_t` | Both the angles and the unknown signals may change.
3. **The signals hide what they can** | `\min_{\delta\boldsymbol\alpha_t}\lVert\delta\mathbf x^0_t\rVert^2=\lVert\textstyle\sum_m\mathbf P_A^\perp\dot{\mathbf a}_m\,\alpha_{m,t}\,\delta\theta_m\rVert^2` | Least squares again: only the part across the fingerprints stays.
4. **Read off the curvature** | `\displaystyle\mathbf J_{mm'}=\frac2\eta\operatorname{Re}\sum_t\overline{\alpha_{m,t}}\,\dot{\mathbf a}_m^H\mathbf P_A^\perp\dot{\mathbf a}_{m'}\,\alpha_{m',t}` | With P_{m'm} the average of alpha_{m',t} times conj alpha_{m,t}, this is step 3.
Define `\dot{\mathbf a}_m` = column m of A-dot; `\delta` = a small change.

### Slide 51 (UNCLEAR)
The deck shows: orthogonal to the sources implies eigenvalue eta. MUSIC needs the reverse. Replacement (one derivation button: A1.5.2):
1. keep (ideal covariance).
2. **The source part fills only M directions** | `\mathbf A\mathbf R_\alpha\mathbf A^H\,\mathbf e_i=\nu^{\mathrm s}_i\,\mathbf e_i,\qquad\nu^{\mathrm s}_1,\dots,\nu^{\mathrm s}_M>0,\quad\nu^{\mathrm s}_{M+1},\dots,\nu^{\mathrm s}_N=0` | True when the signals are not perfect copies of each other.
3. **Noise lifts every eigenvalue equally** | `\mathbf R\,\mathbf e_i=(\nu^{\mathrm s}_i+\eta)\,\mathbf e_i\ \Rightarrow\ \nu_{M+1}=\dots=\nu_N=\eta` | Same eigenvectors; the N - M weakest hold noise only.
4. **So a weakest eigenvector misses every source** (A1.5.2) | `\mathbf e_i^H\mathbf A\mathbf R_\alpha\mathbf A^H\mathbf e_i=0\ \Rightarrow\ \mathbf A^H\mathbf e_i=\mathbf 0\ \Rightarrow\ \mathbf a(\theta_m)^H\mathbf E_n=\mathbf 0` | R_alpha gives every non-zero vector a positive power.
5. **Score each angle; turn dips into peaks** | `q_{\mathrm n}(\theta):=\lVert\mathbf E_n^H\tilde{\mathbf a}(\theta)\rVert^2,\qquad S_{\mathrm{MU}}(\theta):=1/q_{\mathrm n}(\theta)` | Measured data give small dips instead of exact zeros.
New legend entry: nu^s_i, eigenvalue of the source part, power.

### Slide 52 (UNCLEAR)
3. title **How strong is each source direction?**, sentence: These are powers inside R_alpha, before the fingerprints mix them.
4. sentence: Measured on 300 recordings of the full covariance; the weak one nears the noise.

### Slide 60 (WRONG)
Proof: `hof_doa.mfocuss_core` computes `U S Vh = svd(A*sqrt(gamma))` and applies `sqrt(S)/(S + sqrt(lam))`. The textbook solve applies `S/(S^2 + lam)`. `mf_test.py`: after the rescale the two answers differ by 9.8 % (random 5x40 test). The code equals ridge on `U S^0.5 Vh` with price `sqrt(lam)` (difference 1e-15).
Steps 1, 2 keep. Then:
3. **Solve: set the slope to zero** (A1.6.2, A1.6.3) | `\mathbf B=\boldsymbol\Gamma\tilde{\mathbf A}^H\big(\tilde{\mathbf A}\boldsymbol\Gamma\tilde{\mathbf A}^H+\lambda_k\mathbf I\big)^{-1}\mathbf X` | The textbook answer: only a 5 by 5 matrix is inverted.
4. **The same answer, direction by direction** | `\tilde{\mathbf A}\boldsymbol\Gamma^{1/2}=\mathbf U_\gamma\operatorname{diag}(\varsigma_i)\mathbf V_\gamma^H\ \Rightarrow\ \mathbf B=\boldsymbol\Gamma^{1/2}\mathbf V_\gamma\operatorname{diag}\Big(\tfrac{\varsigma_i}{\varsigma_i^2+\lambda_k}\Big)\mathbf U_\gamma^H\mathbf X` | The singular value decomposition splits the solve into five scalar factors.
5. **Our code takes roots, then rescales** | `\mathbf B\leftarrow c_{\mathrm{fit}}\,\boldsymbol\Gamma^{1/2}\mathbf V_\gamma\operatorname{diag}\Big(\tfrac{\sqrt{\varsigma_i}}{\varsigma_i+\sqrt{\lambda_k}}\Big)\mathbf U_\gamma^H\mathbf X,\quad c_{\mathrm{fit}}=\tfrac{\lVert\mathbf X\rVert_F}{\lVert\tilde{\mathbf A}\mathbf B\rVert_F}` | A variant of the reference code: each factor uses roots of value and price.
(In the c_fit fraction, B is the value before rescaling.) New legend: U_gamma, V_gamma, varsigma_i (singular values). M_gamma leaves this slide, stays on A1.6.3. Split into two slides if too full (after step 3).

### Slide 61 (UNCLEAR)
1. keep (J_p).
2. **The cost with this count, slope zero** (A1.6.4) | `-\tilde{\mathbf A}^H(\mathbf X-\tilde{\mathbf A}\mathbf B)+\lambda_k\boldsymbol\Gamma^{-1}\mathbf B=\mathbf 0,\qquad\gamma_g\propto\lVert\mathbf B_{g,:}\rVert^{\,2-p_k}` | Same equation as the weighted fit; the weights depend on B itself.
3. **So take B from the last layer** | `\gamma_g\ \leftarrow\ E_g^{\,1-p_k/2}` | Constant factors only rescale the price, so they are left to lambda.
4-5: keep "Weak rows die out", "Stop when nothing changes"; move "How many rows are left" into its sentence.

### Slide 68 (UNCLEAR)
1-2 keep. Then:
3. **Which signal is most probable?** (A1.7.1) | `\hat\alpha_{g,t}:=\arg\max\Pr(\mathbf x_t\mid\alpha_{g,t})=\arg\min J_g,\quad J_g:=\mathbf r_{g,t}^H\mathbf R_{P,\bar g}^{-1}\mathbf r_{g,t}` | The others act as Gaussian noise; minus the logarithm gives J.
4. **Set the slope to zero** | `\displaystyle\hat\alpha_{g,t}=\frac{\tilde{\mathbf a}_g^H\mathbf R_{P,\bar g}^{-1}\mathbf x_t}{\tilde{\mathbf a}_g^H\mathbf R_{P,\bar g}^{-1}\tilde{\mathbf a}_g}=\frac{\tilde{\mathbf a}_g^H\mathbf R_P^{-1}\mathbf x_t}{\tilde{\mathbf a}_g^H\mathbf R_P^{-1}\tilde{\mathbf a}_g}` | A1.7.2 shows that the full covariance gives the same ratio.
5. **The signal's power is the new power** | `{P_g}\ \leftarrow\ \sum_t|\hat\alpha_{g,t}|^2` | One common factor on all powers moves no peak.
`\mathbf r_{g,t}:=\mathbf x_t-\tilde{\mathbf a}_g\alpha_{g,t}` must be in the legend.

### Slide 85 (UNCLEAR; code differs)
`SubspaceNet.get_learned_covariance` divides the CNN matrix by its largest singular value before C^H C.
1. **The network's raw output, scaled** | `\mathbf C:=\operatorname{CNN}(\mathbf T_{\mathrm{in}})\,/\,\text{its largest singular value},\quad N\times N` | Nothing forces the result to be a covariance; the scaling bounds it.
Same on slide 87 step 2.

### Slide 96 (WRONG)
Proof: `doa_former.py` uses `nn.TransformerDecoderLayer` (post-norm). Each layer is h <- LN(h + self-attention), h <- LN(h + cross-attention), h <- LN(h + FFN). After two layers h is not q + c, and the cross-attention question is h, not q.
1. **One learned question per source** | `\mathbf h^{\mathrm q}_m\leftarrow\mathbf q_m\quad` (a trained vector) | It asks: where is my source? Same for every scene.
2. **The questions first see each other** | `\mathbf h^{\mathrm q}_m\leftarrow\operatorname{LN}\big(\mathbf h^{\mathrm q}_m+\operatorname{MHA}(\text{all questions})_m\big)` | So two of them need not pick the same source.
3. **Then each collects evidence from the tokens** | `\mathbf c^{\mathrm q}_m:=\sum_n\mathcal A_{mn}\mathbf v_n,\quad\mathcal A_{mn}:=\operatorname{softmax}_n\big((\mathbf W_Q^T\mathbf h^{\mathrm q}_m)^T\mathbf k_n/\sqrt{d_h}\big)` | Attention again, with labels and contents from the encoder.
4. **Add it, refine, and repeat once** | `\mathbf h^{\mathrm q}_m\leftarrow\operatorname{LN}(\mathbf h^{\mathrm q}_m+\mathbf c^{\mathrm q}_m),\quad\mathbf h^{\mathrm q}_m\leftarrow\operatorname{LN}\big(\mathbf h^{\mathrm q}_m+\operatorname{FFN}(\mathbf h^{\mathrm q}_m)\big)` | Steps 2 to 4 are one decoder layer; there are two.
5. **Two outputs: angle and doubt** | keep the formula | keep. (Code heads also have an offset; `\operatorname{lin}(\cdot)` would be exact.)

### Slide 115 (WRONG, one sentence)
Proof: `reach.py` with the code's mask: a token of half-degree stage 1 sees tokens from -4.5 to +3.5 deg around itself: its own window and ONE neighbour window.
5. equation keep, sentence: Its own window and one neighbouring window: sixteen tokens of half a degree.

### Slide 140 (UNCLEAR)
4. **Search without slopes: an evolution strategy** | `\boldsymbol\vartheta_{\mathrm{try}}:=\boldsymbol\vartheta+\text{random change},\qquad\boldsymbol\vartheta\leftarrow\text{weighted mean of the best half}` | The score moves in jumps, so there is no slope to follow.
(Code: CMA-ES in `deck/train_du_hof.py`; it also adapts the size and shape of the random change.)

### Slide 155 (UNCLEAR)
1. **The most probable angles, by Bayes** (A3.3.1) | `\hat{\boldsymbol\theta}:=\arg\max\Pr(\boldsymbol\theta\mid\mathbf X)=\arg\max\Pr(\mathbf X\mid\boldsymbol\theta)\,\Pr(\boldsymbol\theta)` | Fit to the data, times the belief before the data.
2. **The data's part as a price** | `C_{\mathrm{data}}(\boldsymbol\theta):=-\ln\max_{\boldsymbol\alpha,\eta}\Pr(\mathbf X\mid\boldsymbol\theta,\boldsymbol\alpha)+\text{const}=NT\ln\operatorname{tr}[\mathbf P_A^\perp\hat{\mathbf R}]` | Best signals and noise power put in, as on slide 0.9.
3. keep (C_net).
4. **Minus the logarithm: add the prices** | `\hat{\boldsymbol\theta}=\arg\min C(\boldsymbol\theta),\qquad C:=\beta\,C_{\mathrm{data}}+C_{\mathrm{net}}` | The minus turns max into min; Bayes alone gives beta = 1.

### Slide 157 (UNCLEAR)
Step 1 keep. Insert, then keep old 2-4 (5 steps):
2. **The MAP price with one width** | `2\sigma^2\Big[\beta\,C_{\mathrm{data}}+\sum_m\tfrac{(\theta_m-\hat\theta^{\mathrm{raw}}_m)^2}{2\sigma^2}\Big]=w\,C_{\mathrm{data}}+\lVert\boldsymbol\theta-\hat{\boldsymbol\theta}^{\mathrm{raw}}\rVert^2,\ \ w:=2\sigma^2\beta` | A positive factor moves no minimum; w is in deg squared.
(sigma here is the one constant width.)

### Slide 158 (WRONG)
Proof: the MAP search of DoAFormer and Lite uses `map_min_gap_deg=0.3` (`doa_former_lite.py`; `eval_150.DFMAP` and Lite do not override it). delta_min = 3 deg holds only for the DU search (`apart()`).
5. **Never put both sources on one angle** | `\text{leave out pairs with }\theta_2-\theta_1<0.3^\circ\ \ (\text{DU-MFOCUSS: }\le\delta_{\min})`

## 2. Derivations, in order

| Slide | Deriv. | Grade | Note |
|---|---|---|---|
| 177 | A0.1 | CLEAR | |
| 178 | A0.2 | UNCLEAR | a_n conj a_n' = e^{j omega} holds for the ideal line only |
| 179 | A0.3 | CLEAR | |
| 180, 181 | A0.4 | CLEAR | |
| 182 | A0.5 | CLEAR | |
| 183 | A0.6 | CLEAR | optional last line: `-\ln\Pr=NT\ln(\pi\eta)+\frac1\eta\sum_t\lVert\mathbf x_t-\mathbf A\boldsymbol\alpha_t\rVert^2` |
| 184 | A0.7 | UNCLEAR | steps 1 and 3 repeat; the trace step is missing |
| 185 | A0.8 | UNCLEAR | step 1 unexplained; answer before the slope |
| 186-188 | A0.9, A1.2.1, A1.2.2 | CLEAR | |
| 189-192 | A1.2.3, A1.3.1, A1.3.2, A1.4.1 | CLEAR | |
| 193 | A1.4.2 | UNCLEAR | step 5 defines what it should prove |
| 194, 195 | A1.4.3, A1.5.1 | CLEAR | |
| 196 | A1.5.2 | UNCLEAR | runs the wrong direction |
| 197 | A1.5.3 | UNCLEAR | step 1 calls the unknown nu_+ |
| 198 | A1.6.1 | UNCLEAR | step 3 jumps from a G x G system to an N x N one |
| 199 | A1.6.2 | CLEAR | |
| 200 | A1.6.3 | UNCLEAR | checks a guess instead of deriving |
| 201 | A1.6.4 | UNCLEAR | weight from value matching, not the slope |
| 202 | A1.7.1 | UNCLEAR | "fair ruler" has no reason |
| 203 | A1.7.2 | UNCLEAR | cites a rule although step 2 proves it |
| 204 | A1.8.1 | UNCLEAR | the per-entry cost appears from nowhere |
| 205 | A1.9.1 | CLEAR | |
| 206 | A1.9.2 | UNCLEAR | step 3 needs the other weights' slopes |
| 207-209 | A1.10.1, A1.10.2, A1.12.1 | CLEAR | |
| 210 | A1.12.2 | UNCLEAR | verifies instead of deriving (Lagrange) |
| 211 | A1.12.3 | UNCLEAR | "=>" is no implication; values are maxima |
| 212-214 | A1.12.4, A2.4.1, A2.5.1 | CLEAR | 214 step 4: add "while lambda_k stays small" (table layer 50 breaks it) |
| 215 | A3.3.1 | UNCLEAR | alpha, eta hidden; no argmax |

### 178
3. **For an ideal line, only phases stay** | `\omega_{nn'}:=(n-n')\,\phi(\theta),\quad a_n\overline{a_{n'}}=e^{j\omega_{nn'}},\quad x_{n,t}\overline{x_{n',t}}=|\alpha_t|^2e^{j\omega_{nn'}}+\text{noise terms}` | The signal's own phase cancels; real antennas differ slightly.

### 184
1. **Projecting twice changes nothing more** | keep.
2. keep (double sum).
3. **Name the snapshot's small matrix** | `\mathbf S_t:=\mathbf x_t\mathbf x_t^H,\qquad(\mathbf S_t)_{n'n}=x_{n',t}\,\overline{x_{n,t}}` | These are the last two factors of the sum.
4. **The double sum is a trace** | `J^{\min}_t=\sum_n\sum_{n'}P^\perp_{nn'}(\mathbf S_t)_{n'n}=\sum_n(\mathbf P_A^\perp\mathbf S_t)_{nn}=\operatorname{tr}[\mathbf P_A^\perp\mathbf S_t]` | Inner sum: matrix product. Outer sum: the diagonal.
5. keep (average).

### 185
1. **Put the best signals in** | `\displaystyle\mathcal U=NT\ln(\pi\eta)+\frac1\eta\sum_tJ^{\min}_t=NT\ln(\pi\eta)+\frac{T\,Q(\boldsymbol\theta)}{\eta}` | From slide 0.8; Q is the average leftover of A0.7.
2. **Set the slope in eta to zero** | `\displaystyle\frac{\partial\mathcal U}{\partial\eta}=\frac{NT}{\eta}-\frac{T\,Q}{\eta^2}=0` | A small eta costs in one part, a large one in the other.
3. **Solve for the noise power** | `\hat\eta=Q(\boldsymbol\theta)/N` | The best noise power is the leftover per antenna.
4. **Put it back** | keep.

### 193
Steps 1-3 keep. 4 keep.
5. **The explained power splits into two** | `F_{\mathrm{new}}(\theta)=\operatorname{tr}[\mathbf P_{\mathrm{new}}\hat{\mathbf R}]=\operatorname{tr}[\mathbf P_{A_{\bar m}}\hat{\mathbf R}]+f_m(\theta)` | Put step 3 in; the first part does not depend on theta.

### 196
1. **Sources and noise in the ideal covariance** | `\mathbf R=\mathbf A\mathbf R_\alpha\mathbf A^H+\eta\mathbf I,\qquad\mathbf R_\alpha:=\mathbb E[\boldsymbol\alpha_t\boldsymbol\alpha_t^H]` | Signal times noise averages to zero.
2. **Count the directions** | `\operatorname{rank}(\mathbf A\mathbf R_\alpha\mathbf A^H)=M\ \Rightarrow\ N-M\ \text{eigenvalues of}\ \mathbf R\ \text{equal}\ \eta` | Different angles, signals not perfect copies: the source part has rank M.
3. **Take one of these eigenvectors** | `\mathbf R\,\mathbf e_i=\eta\,\mathbf e_i\ \Rightarrow\ \mathbf A\mathbf R_\alpha\mathbf A^H\mathbf e_i=\mathbf 0` | The noise term cancels on both sides.
4. **Multiply from the left** | `(\mathbf A^H\mathbf e_i)^H\,\mathbf R_\alpha\,(\mathbf A^H\mathbf e_i)=0\ \Rightarrow\ \mathbf A^H\mathbf e_i=\mathbf 0` | R_alpha gives every non-zero vector a positive power.
5. **So noise directions miss every fingerprint** | `\mathbf a(\theta_m)^H\mathbf E_n=\mathbf 0,\qquad\mathbf E_n:=[\mathbf e_{M+1}\cdots\mathbf e_N]` | With real data this is only nearly zero.
Check table: keep.

### 197
1. **An eigenvalue makes the determinant zero** | `\det(\mathbf R_\alpha-\nu\mathbf I)=(\mathcal E_1-\nu)^2-|c_{12}|^2=0` | Two equally strong paths.
2. **Take the root: two answers** | `\nu_{+}=\mathcal E_1+|c_{12}|,\qquad\nu_{-}=\mathcal E_1-|c_{12}|` | The root may be positive or negative.

### 198
1-2 keep. Insert:
3. **Name the scaled leftover** | `\boldsymbol\Xi:=(\mathbf X-\tilde{\mathbf A}\mathbf B_{\mathrm r})/\lambda_k\ \Rightarrow\ \mathbf B_{\mathrm r}=\tilde{\mathbf A}^H\boldsymbol\Xi` | Read directly from step 2.
4. **Put B back into the leftover** | `\lambda_k\boldsymbol\Xi=\mathbf X-\tilde{\mathbf A}\tilde{\mathbf A}^H\boldsymbol\Xi\ \Rightarrow\ \mathbf B_{\mathrm r}=\tilde{\mathbf A}^H(\tilde{\mathbf A}\tilde{\mathbf A}^H+\lambda_k\mathbf I)^{-1}\mathbf X` | Now only an N by N matrix is inverted.
5. **Why it smears** | keep old step 4.

### 200
1. **The big system from before** | `\tilde{\mathbf A}^H(\mathbf X-\tilde{\mathbf A}\mathbf B)=\lambda_k\boldsymbol\Gamma^{-1}\mathbf B` | 1,701 unknowns per snapshot.
2. **Name the scaled leftover** | `\boldsymbol\Xi:=(\mathbf X-\tilde{\mathbf A}\mathbf B)/\lambda_k\ \Rightarrow\ \mathbf B=\boldsymbol\Gamma\tilde{\mathbf A}^H\boldsymbol\Xi` | B is built from just N numbers per snapshot.
3. **Put B back into the leftover** | `\lambda_k\boldsymbol\Xi=\mathbf X-\tilde{\mathbf A}\boldsymbol\Gamma\tilde{\mathbf A}^H\boldsymbol\Xi\ \Rightarrow\ \mathbf M_\gamma\boldsymbol\Xi=\mathbf X` | A small system, N by N.
4. **The answer** | `\mathbf B=\boldsymbol\Gamma\tilde{\mathbf A}^H\mathbf M_\gamma^{-1}\mathbf X,\qquad\mathbf M_\gamma:=\tilde{\mathbf A}\boldsymbol\Gamma\tilde{\mathbf A}^H+\lambda_k\mathbf I` | This is the formula of slide 1.6.4.
New legend: Xi, scaled leftover, N x T.

### 201
1. **Ask for good fit and few rows** | `J_{\mathrm{few}}(\mathbf B):=\lVert\mathbf X-\tilde{\mathbf A}\mathbf B\rVert_F^2+\lambda_{\mathrm f}\sum_g\lVert\mathbf B_{g,:}\rVert^{\,p_k}` | A tiny exponent makes each active row cost about one.
2. **The slope of one row's price** | `\text{slope of }\lambda_{\mathrm f}\lVert\mathbf B_{g,:}\rVert^{\,p_k}\ =\ \lambda_{\mathrm f}\,p_k\,\lVert\mathbf B_{g,:}\rVert^{\,p_k-2}\,\mathbf B_{g,:}` | The chain rule.
3. **Set the slope of the cost to zero** | `\tilde{\mathbf A}^H(\mathbf X-\tilde{\mathbf A}\mathbf B)=\tfrac{p_k}{2}\lambda_{\mathrm f}\,\operatorname{diag}\big(\lVert\mathbf B_{g,:}\rVert^{\,p_k-2}\big)\mathbf B` | The misfit's slope carries a factor 2.
4. **Compare with the weighted fit** | `\lambda_k/\gamma_g=\tfrac{p_k}{2}\lambda_{\mathrm f}\lVert\mathbf B_{g,:}\rVert^{\,p_k-2}\ \Rightarrow\ \gamma_g\propto\lVert\mathbf B_{g,:}\rVert^{\,2-p_k}` | So it is the same system, with weights that depend on B.
5. **Use the last layer's rows** | `\gamma_g:=E_g^{\,1-p_k/2},\qquad E_g=\lVert\mathbf B_{g,:}\rVert^2/T` | Constant factors only rescale the price lambda.
New legend: J_few, fit plus price per counted row; lambda_f, price per counted row. Table stays.

### 202
1. keep.
2. **Treat all other angles as noise** | `\Pr(\mathbf x_t\mid\alpha_{g,t})\ \propto\ \exp\big(-\mathbf r_{g,t}^H\mathbf R_{P,\bar g}^{-1}\mathbf r_{g,t}\big)` | Complex Gaussian noise with the others' covariance.
3. **Most probable means least J** | `\arg\max\Pr(\mathbf x_t\mid\alpha_{g,t})=\arg\min J_g,\qquad J_g:=\mathbf r_{g,t}^H\mathbf R_{P,\bar g}^{-1}\mathbf r_{g,t}` | The minus turns max into min; strong directions count less.
4-5. keep (slope, solve).

### 203
1-2 keep. Then:
3. **Collect the number** | `\tilde{\mathbf a}_g^H\mathbf R_{P,\bar g}^{-1}\mathbf R_P=\big(1+{P_g}\,\tilde{\mathbf a}_g^H\mathbf R_{P,\bar g}^{-1}\tilde{\mathbf a}_g\big)\,\tilde{\mathbf a}_g^H` | The right side of step 2 is a number times the fingerprint.
4. **Multiply by the full inverse** | `\tilde{\mathbf a}_g^H\mathbf R_P^{-1}=q_g\,\tilde{\mathbf a}_g^H\mathbf R_{P,\bar g}^{-1},\qquad q_g:=1/\big(1+{P_g}\,\tilde{\mathbf a}_g^H\mathbf R_{P,\bar g}^{-1}\tilde{\mathbf a}_g\big)` | Multiply from the right by the inverse, then divide.
5. keep (factor cancels).

### 204
1. **Replace the misfit by a simple bowl** | `\tfrac12\lVert\mathbf x_t-\tilde{\mathbf A}\mathbf b\rVert^2\ \le\ \tfrac{1}{2\epsilon_{\mathrm s}}\lVert\mathbf b-\hat{\mathbf b}^{(k)}\rVert^2+\text{const}` | Equal slope at the last answer; holds for a small step size.
2. **Add the price; the entries separate** | `q_b(b_g):=\tfrac12|b_g-\hat b_g|^2+\epsilon_{\mathrm s}\lambda_{\mathrm s}|b_g|` | Times the step size, each entry has its own cost.
3. **A non-zero entry: slope zero** | `b_g-\hat b_g+\epsilon_{\mathrm s}\lambda_{\mathrm s}\,b_g/|b_g|=0\ \Rightarrow\ |b_g|=|\hat b_g|-\epsilon_{\mathrm s}\lambda_{\mathrm s}` | Same direction as before, shorter by a fixed amount.
4. keep (zero case).
(Here b-hat = b^(k) + eps A^H r, as on the slide.)

### 206
2. **How each weight reacts** | `\displaystyle\frac{\partial\varpi_{g'}}{\partial S_{\mathrm{MU}}(\theta_g)}=\frac{\varpi_{g'}\big([g'{=}g]-\varpi_g\big)}{s_{\mathrm{soft}}}` | [g'=g] is one for the same angle, else zero.
3. **Sum over all weights** | `\displaystyle\frac{\partial\tilde\theta_m}{\partial S_{\mathrm{MU}}(\theta_g)}=\sum_{g'}\theta_{g'}\frac{\partial\varpi_{g'}}{\partial S_{\mathrm{MU}}(\theta_g)}=\frac{\varpi_g(\theta_g-\tilde\theta_m)}{s_{\mathrm{soft}}}` | More power right of the soft peak pulls it right.
Code note: in `music.__maskpeak_1d` the maximum inside s_soft is not detached, so training does differentiate the softness. Change the figure text "treat the softness as fixed" to "These formulas treat the softness as fixed."

### 210 (textbook Lagrange)
1. **Least power, wanted angle kept** | `\min_{\mathbf w}\ \mathbf w^H\hat{\mathbf R}\mathbf w\quad\text{subject to}\quad\tilde{\mathbf a}(\theta)^H\mathbf w=1` |
2. **Add the condition with a multiplier** | `J_{\mathrm L}(\mathbf w):=\mathbf w^H\hat{\mathbf R}\mathbf w-2\operatorname{Re}\big[\overline{\lambda_{\mathrm L}}\,(\tilde{\mathbf a}^H\mathbf w-1)\big]` | Lagrange's method turns a condition into one more term.
3. **Set the slope to zero** | `\hat{\mathbf R}\mathbf w=\lambda_{\mathrm L}\tilde{\mathbf a}\ \Rightarrow\ \mathbf w=\lambda_{\mathrm L}\hat{\mathbf R}^{-1}\tilde{\mathbf a}` |
4. **The condition fixes the multiplier** | `\tilde{\mathbf a}^H\mathbf w=1\ \Rightarrow\ \lambda_{\mathrm L}=\frac{1}{\tilde{\mathbf a}^H\hat{\mathbf R}^{-1}\tilde{\mathbf a}}` |
5. **Put it in: beam and power** | `\mathbf w_{\mathrm{MV}}=\lambda_{\mathrm L}\hat{\mathbf R}^{-1}\tilde{\mathbf a},\qquad P(\mathbf w_{\mathrm{MV}})=\lambda_{\mathrm L}` |
New legend: lambda_L, Lagrange multiplier, power; J_L, power with the condition added. The old "any other beam is louder" slide can follow as the check that this is a minimum.

### 211
3. **After a merge, tokens are twice as wide** | `w_{\mathrm{tok}}\leftarrow2\,w_{\mathrm{tok}},\quad\text{then}\quad R_{\mathrm{see}}\leftarrow R_{\mathrm{see}}+2L_w\,w_{\mathrm{tok}}` | The next stage's two windows cover twice the angle.
4. sentence: These are the widest views; some tokens see less. (`reach.py`: maxima 8, 24, 56 deg confirmed.)

### 215
1. **The most probable angles, by Bayes** | `\hat{\boldsymbol\theta}=\arg\max\Pr(\boldsymbol\theta\mid\mathbf X)=\arg\max\Pr(\mathbf X\mid\boldsymbol\theta)\,\Pr(\boldsymbol\theta)` |
2. keep (minus logarithm; add "max becomes min").
3. **The data's part** | `-\ln\max_{\boldsymbol\alpha,\eta}\Pr(\mathbf X\mid\boldsymbol\theta,\boldsymbol\alpha)=NT\ln\operatorname{tr}[\mathbf P_A^\perp\hat{\mathbf R}]+\text{const}` | Best signals and noise power put in, as on slide 0.9.
4-5. keep.

## 3. Where the code differs from an equation
1. Slides 60, 62: MFOCUSS solve uses sqrt(singular value)/(value + sqrt(lambda)). Replacement above.
2. Slide 158: MAP gap 0.3 deg, not 3 deg (DoAFormer, Lite).
3. Slides 85, 87: CNN matrix is divided by its largest singular value.
4. Slide 96: decoder layers are three residual updates.
5. Slide 206: softness (5 % of max) is differentiated in training.
6. Minor: slide 97 NLL uses the unfolded miss and squared-error pairing (code), not fold(). Output heads have offsets (slides 96, 104). Slide 114 bias is per signed distance. No change needed.
