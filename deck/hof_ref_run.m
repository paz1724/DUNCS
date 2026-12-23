function hof_ref_run(inFile, outFile)
%% Run Hof's own cArray DOA code on scenes exported by deck/hof_parity.py.
%  Production defaults (cArray.Define_default_excel_params_HH_DOA). Only the bench protocol is
%  imposed: numPeaks = the true source count, peak cone discardDfFOV = coneDeg. The steering matrix
%  is the exact recorded manifold the Python ports use (Phasor on Azimuth_All).
%  Every DF goes through Determine_skip_DOA and Filter_non_valid_DFs, as Calc_DOA_Core runs them (skip: R.skip). MFOCUSS runs twice: at
%  sMF.lambdaInit (mf_*) and with Calc_DOA_Core's Lambda stage (mfp_*): Hof's deployed lambda_rule
%  (cLambdaRegressor.Predict_lambda_rule on Calc_MDL_AIC's noiseFloorCV and topEigDominance, since 2026-12-22;
%  the retired 'lambda_threshold' table before), which sets lambdaInit AND lambdaMaxTh as Classify_Lambda does.
%  If the input carries pairLambda, a third run is the bench's Hof MFOCUSS row (mfb_*): the stage's lambda on one
%  source, pairLambda on a pair. If it carries tunedLam / tunedP (one per scene), a fourth run is the bench's
%  MFOCUSS tuned (mft_*): MFOCUSS at that constant lambda and p -- and so untrained DU-MFOCUSS.
%  Run:  matlab -batch "cd('C:\GitHub\DUNCS\deck'); hof_ref_run('in.mat','out.mat')"
LAMBDA_RULE_FILE = ['C:\GitHub\Hof\Auxiliary\Data\Classifiers\CImplementationSpec\' ...
                    'models_export\lambda_rule.json'];   % Hof's deployed rule (the chain's default ruleFile)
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
           'mfb_lambda', nan(1, K), 'mft_X', nan(G, K), 'mft_DOA', nan(N, K), 'mft_count', nan(1, K), ...
           'iaa_X', nan(G, K), 'iaa_DOA', nan(N, K), ...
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
    %% The Lambda stage (cArray.Classify_Lambda with Hof's deployed lambda_rule)
    sEig = cHofEstimator.Calc_MDL_AIC(x);
    sRule = cLambdaRegressor.Load_lambda_rule(LAMBDA_RULE_FILE);
    xr = arrayfun(@(f) double(sEig.(char(f))), sRule.features);
    R.mfp_lambda(k) = cLambdaRegressor.Predict_lambda_rule(sRule.tree, xr, sRule.defaultLambda);
    algs = ["MFOCUSS", "MFOCUSS-prod", "IAA", "MUSIC"];
    if isfield(S, 'tunedLam')
        algs(end + 1) = "MFOCUSS-tuned";
    end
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
            obj.sAlg.sMF.lambdaMaxTh = R.mfp_lambda(k);       % as Classify_Lambda sets it
        elseif a == "MFOCUSS-bench"
            obj.sAlg.sMF.lambdaInit = R.mfb_lambda(k);
            if S.M(k) == 1
                obj.sAlg.sMF.lambdaMaxTh = R.mfb_lambda(k);   % the stage's lambda; a pair's pairLambda sets lambdaInit only
            end
        elseif a == "MFOCUSS-tuned"                           % constant lambda and p over the iterations
            obj.sAlg.sMF.lambdaInit = S.tunedLam(k); obj.sAlg.sMF.lambdaMaxTh = S.tunedLam(k);
            obj.sAlg.sMF.pInit = S.tunedP(k); obj.sAlg.sMF.pMinTh = S.tunedP(k);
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
            case "MFOCUSS-tuned"
                R.mft_X(sDF.focusInds, k) = sDF.X; R.mft_DOA(1:numel(d), k) = d;
                R.mft_count(k) = sDF.sParams.count;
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
