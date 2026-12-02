function hof_ref_run(inFile, outFile)
%% Run Hof's own cArray DOA code on scenes exported by deck/hof_parity.py.
%  Production defaults (cArray.Define_default_excel_params_HH_DOA). Only the bench protocol is
%  imposed: numPeaks = the true source count, peak cone discardDfFOV = coneDeg. The steering matrix
%  is the exact recorded manifold the Python ports use (Phasor on Azimuth_All).
%  Every DF goes through Determine_skip_DOA and Filter_non_valid_DFs, as Calc_DOA_Core runs them (skip: R.skip). MFOCUSS runs twice: at
%  sMF.lambdaInit (mf_*, the untrained DU-MFOCUSS reference) and with Calc_DOA_Core's Lambda stage
%  (mfp_*): the deployed 'lambda_threshold' rule on Calc_MDL_AIC's eigEntropy. If the input carries pairLambda,
%  a third run is the bench's MFOCUSS (mfb_*): the stage's lambda on one source, pairLambda on a pair -- the
%  MFOCUSS row, and so untrained DU-MFOCUSS.
%  Run:  matlab -batch "cd('C:\GitHub\DUNCS\deck'); hof_ref_run('in.mat','out.mat')"
LAMBDA_SUMMARY  = ['C:\GitHub\Hof\Auxiliary\Data\Classifiers\LambdaRegressor\Performance\' ...
                   'nSamples_2400\FRB\Standalone\Regressor\lambda_threshold_summary.json'];
EIG_ENTROPY_IDX = 3;                   % cLambdaRegressor.Get_feature_names: eigEntropy
addpath(genpath('C:\GitHub\Hof\DOA1\Code'));
S = load(inFile);
sParams = cArray.Define_default_excel_params_HH_DOA(struct());
sAlg = sParams.sAlg;
sAlg.bPlotDOA = false;
sAlg.discardDfFOV = S.coneDeg;
sSim = struct('Azimuth_All', S.az, 'SNR_dB', 30, 'numAnts', size(S.X, 1));   % SNR_dB only feeds an unused QF
focus0 = find(S.az >= -sAlg.focusAzBound & S.az <= sAlg.focusAzBound);
sAlgo.Phasor = S.Phasor;
K = size(S.X, 3);
G = numel(focus0);
N = size(S.X, 1);
R = struct('ml_X', nan(G, K), 'ml_DOA', nan(N, K), 'mf_X', nan(G, K), 'mf_DOA', nan(N, K), ...
           'mf_count', nan(1, K), 'mfp_X', nan(G, K), 'mfp_DOA', nan(N, K), 'mfp_count', nan(1, K), ...
           'mfp_lambda', nan(1, K), 'mfb_X', nan(G, K), 'mfb_DOA', nan(N, K), 'mfb_count', nan(1, K), ...
           'mfb_lambda', nan(1, K), 'iaa_X', nan(G, K), 'iaa_DOA', nan(N, K), ...
           'mu_X', nan(G, K), 'mu_DOA', nan(N, K), 'mu_numPaths', nan(1, K), 'skip', nan(1, K));
R.focusAz = S.az(focus0);
for k = 1:K
    x = S.X(:, :, k);
    sAlg.sMF.numPeaks = S.M(k);
    sAlg.focusInds = focus0;
    obj = cArray(struct('sSim', sSim, 'sAlg', sAlg));
    sML = obj.Calc_DOA_ML(x, sAlgo);
    R.ml_X(:, k) = sML.X;
    %% Determine_skip_DOA, as Calc_DOA_Core runs it (bSkipifEdgeML: the beamscan maximum on the dictionary's
    %  first or last atom -> Calc_DF returns no DOA, for every algDOA, ML included)
    skipDOA = obj.Determine_skip_DOA(sML, x);
    R.skip(k) = skipDOA;
    if ~skipDOA
        d = sML.DOA(:); R.ml_DOA(1:numel(d), k) = d;
    end
    %% The Lambda stage (cArray.Classify_Lambda with the deployed model)
    sEig = cHofEstimator.Calc_MDL_AIC(x);
    featVec = nan(1, EIG_ENTROPY_IDX); featVec(EIG_ENTROPY_IDX) = sEig.eigEntropy;
    R.mfp_lambda(k) = cLambdaRegressor.Predict_lambda_threshold_rule(featVec, LAMBDA_SUMMARY);
    algs = ["MFOCUSS", "MFOCUSS-prod", "IAA", "MUSIC"];
    if isfield(S, 'pairLambda')
        algs(end + 1) = "MFOCUSS-bench";
        R.mfb_lambda(k) = R.mfp_lambda(k);
        if S.M(k) >= 2
            R.mfb_lambda(k) = S.pairLambda;
        end
    end
    for a = algs
        obj = cArray(struct('sSim', sSim, 'sAlg', sAlg));
        obj.sAlg.algDOA = extractBefore(a + "-", "-");
        if a == "MFOCUSS-prod"
            obj.sAlg.sMF.lambdaInit = R.mfp_lambda(k);
        elseif a == "MFOCUSS-bench"
            obj.sAlg.sMF.lambdaInit = R.mfb_lambda(k);
        end
        if skipDOA
            continue                       % Calc_DF(..., skipDOA) returns DOA = NaN: the NaN columns stay
        end
        sDF = obj.Filter_non_valid_DFs(obj.Calc_DF(x, sML, sAlgo, [], skipDOA));
        d = sDF.DOA(:);
        switch a
            case "MFOCUSS"
                R.mf_X(sDF.focusInds, k) = sDF.X; R.mf_DOA(1:numel(d), k) = d;
                R.mf_count(k) = sDF.sParams.count;
            case "MFOCUSS-prod"
                R.mfp_X(sDF.focusInds, k) = sDF.X; R.mfp_DOA(1:numel(d), k) = d;
                R.mfp_count(k) = sDF.sParams.count;
            case "MFOCUSS-bench"
                R.mfb_X(sDF.focusInds, k) = sDF.X; R.mfb_DOA(1:numel(d), k) = d;
                R.mfb_count(k) = sDF.sParams.count;
            case "IAA"
                R.iaa_X(:, k) = sDF.X; R.iaa_DOA(1:numel(d), k) = d;
            case "MUSIC"
                R.mu_X(:, k) = sDF.X; R.mu_DOA(1:numel(d), k) = d; R.mu_numPaths(k) = obj.sAlg.numPaths;
        end
    end
end
save(outFile, '-struct', 'R');
fprintf('hof_ref_run: %d scenes -> %s\n', K, outFile);
end
