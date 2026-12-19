# Table rows changed since the original submission

These lines differ from the original submission but cannot be marked in
the highlighted PDF, because wrapping a tabular row in `\rev{}` produces a
misplaced alignment tab. They are listed here so every change is disclosed.

- `\textbf{Experiment} & \textbf{Groups} & $\bm{\eta}$ & \textbf{Training budget} & \textbf{Minority pool} & \textbf{Test set} & \textbf{Purpose} \\`
- `Primary matrix, logistic-regression arms & none (LR), sample weights (DAGC) & --- & scikit-learn LR, $C = 1$ & 200 rows, class-stratified (162/19/19) & 1,968 (184 benign) & Intervention matrix as released \\`
- `Primary matrix, NumPy arms & tone (DAGC), none (ERM, SMOTE) & --- & Full batch, lr $10^{-2}$, 100 ep. & Same pool; SMOTE within cell uses the 19 benign & 1,968 (184 benign) & Matched ERM for DAGC and SMOTE \\`
- `Released-budget torch & tone (2) for DRO; none for ERM & 0.01 & Released budget & Same 200-row pool & 1,968 (184 benign) & Reproduce the released Group DRO result; matched ERM \\`
- `Converged torch & tone (2), tone $\times$ class (6), none (ERM) & 0.01 & Converged budget & Same 200-row pool & 1,968 (184 benign) & Isolate the group definition \\`
- `Held-out pool (Supp.\ S8) & tone $\times$ class, 4 populated groups & 0.01, 0.1 & Full batch, lr $10^{-2}$, 100 ep. & 40 benign images resampled to 200 rows & 2,128 (163 benign) & All-benign pool configuration \\`
- `Annotation agreement & --- & --- & --- & 203 annotator-dark benign images & 15,230 rated by both & Reliability of the cell \\`
- `Exploratory screen (Supp.\ S5--S12) & 9 (3 tone strata $\times$ 3 classes) & 0.1 & Lr $10^{-4}$, 5 epochs & Variable ($n = 26$ to 153 benign) & Varies & Exploratory only \\`
- `\textbf{Architecture} & \textbf{Random AUC} & \textbf{Demo AUC} & \textbf{SGG} & \textbf{Benign recall} \\`
- `\textbf{Arm} & \textbf{Non-neo.\ recall} & \textbf{Benign recall} & \textbf{Malig.\ recall} & \textbf{AUC} & \textbf{Overall acc.} & \multicolumn{2}{c}{\textbf{Sens.@FPR20}} \\`
- `& & & & & & Benign & Malig. \\`
- `LR baseline, light only & 0.984 [0.977, 0.989] & 0.077 [0.042, 0.114] & 0.267 [0.208, 0.326] & 0.746 & 0.830 & 0.384 [0.317, 0.446] & 0.669 \\`
- `LR + real oversample & 0.988 [0.983, 0.993] & 0.059 [0.029, 0.092] & 0.265 [0.207, 0.318] & 0.756 & 0.832 & 0.400 [0.332, 0.465] & 0.673 \\`
- `DAGC, sample-weighted & 0.992 [0.987, 0.996] & 0.020 [0.005, 0.041] & 0.224 [0.167, 0.285] & 0.753 & 0.827 & 0.428 [0.361, 0.496] & 0.657 \\`
- `SMOTE as released & 0.726 [0.698, 0.756] & 0.353 [0.283, 0.418] & 0.504 [0.436, 0.568] & 0.748 & 0.670 & 0.374 [0.303, 0.443] & 0.678 \\`
- `SMOTE within cell (LR engine) & 0.770 [0.724, 0.804] & 0.364 [0.303, 0.428] & 0.225 [0.171, 0.279] & 0.715 & 0.680 & 0.339 [0.271, 0.399] & 0.690 \\`
- `ERM, NumPy, light + pool & 0.993 [0.989, 0.996] & 0.041 [0.017, 0.068] & 0.201 [0.141, 0.255] & 0.735 & 0.828 & 0.382 [0.311, 0.441] & 0.628 \\`
- `DAGC, gradient clipping & 0.997 [0.992, 1.000] & 0.011 [0.000, 0.029] & 0.141 [0.085, 0.202] & 0.730 & 0.822 & 0.407 [0.348, 0.465] & 0.599 \\`
- `SMOTE within cell (NumPy) & 0.747 [0.706, 0.783] & 0.374 [0.314, 0.430] & 0.172 [0.123, 0.225] & 0.686 & 0.657 & 0.313 [0.251, 0.373] & 0.626 \\`
- `ERM, released budget & 1.000 [1.000, 1.000] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0.000] & 0.702 & 0.810 & 0.359 [0.289, 0.429] & 0.547 \\`
- `Group DRO tone, released budget & 1.000 [1.000, 1.000] & 0.000 [0.000, 0.000] & 0.000 [0.000, 0.000] & 0.695 & 0.810 & 0.340 [0.270, 0.415] & 0.530 \\`
- `ERM, converged & 0.980 [0.973, 0.986] & 0.088 [0.053, 0.129] & 0.298 [0.236, 0.358] & 0.756 & 0.831 & 0.426 [0.350, 0.489] & 0.677 \\`
- `Class-weighted ERM, converged & 0.602 [0.572, 0.634] & 0.462 [0.390, 0.528] & 0.551 [0.485, 0.622] & 0.743 & 0.584 & 0.371 [0.302, 0.432] & 0.677 \\`
- `Group DRO tone, converged & 0.976 [0.969, 0.984] & 0.104 [0.063, 0.146] & 0.316 [0.253, 0.381] & 0.748 & 0.831 & 0.400 [0.331, 0.459] & 0.676 \\`
- `Group DRO tone $\times$ class, converged & 0.546 [0.518, 0.572] & 0.525 [0.455, 0.593] & 0.505 [0.434, 0.573] & 0.738 & 0.540 & 0.370 [0.300, 0.433] & 0.678 \\`
- `\textbf{Class} & $n$ & \textbf{Dark by either} & \textbf{By both} & \textbf{Disputed (\%)} & \textbf{Binary $\kappa$} \\`
- `All classes & 15,230 & 2,540 & 1,387 & 45.4 [43.4, 47.4] & 0.663 [0.644, 0.681] \\`
- `Non-neoplastic & 11,203 & 2,072 & 1,186 & 42.8 [40.6, 45.1] & 0.682 [0.662, 0.702] \\`
- `Benign & 1,979 & 246 & 103 & 58.1 [52.3, 64.3] & 0.551 [0.483, 0.615] \\`
- `Malignant & 2,048 & 222 & 98 & 55.9 [49.8, 62.4] & 0.582 [0.513, 0.647] \\`
