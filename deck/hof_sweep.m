function hof_sweep(outFile, nExp)
%% Hof's OWN simulation of one source on an azimuth x SNR grid: the reference the bench's scene
%  generator and classical ports are checked against (deck/ref_check.py reads the output).
%  Excel_core_wrapper("DOA") semantics: the user's control-Excel row + Define_default_excel_params_DOA,
%  overridden only through sGuiParams (cStruct.Update_default_params_to_struct), then exactly what
%  cArray.DOA_serial runs per trial: Calc_DOA_SA (Generate_standalone_signal + Calc_DOA_Core).
%  Bench protocol overrides: numPeaks = 1 (the true count) and discardDfFOV = the bench cone. The
%  classifier chain stays as deployed, so MFOCUSS takes its lambda from the Lambda stage (the
%  'lambda_threshold' rule reads only eigEntropy, no SNR). Phase noise stays at Hof's default
%  (1 deg at 150 MHz). Figures off, serial.
%  Run:  matlab -batch "cd('C:\GitHub\Hof\DOA1'); addpath('C:\GitHub\DUNCS\deck'); hof_sweep('<out.mat>', 200)"
AZ_DEG   = [-60 -40 -20 0 20 40 60];
SNR_DB   = [6 10 15 20 30];
ALGS     = ["ML", "MFOCUSS"];
CONE_DEG = 70;                         % eval_150.FRONT
T_SNAP   = 8;                          % eval_150.T
FREQ_MHZ = 150;
addpath(genpath('C:\GitHub\Hof\DOA1\Code'));
sPT = cHHTest.Get_test_parameters_from_excel_and_defaults("DOA", "");
tn = fieldnames(sPT); sBase = sPT.(tn{1});
R = struct('alg', strings(0, 1), 'az', [], 'snr', [], 'DOA', zeros(0, 2));
t0 = tic;
for alg = ALGS
    for az = AZ_DEG
        for snr = SNR_DB
            sGui = struct('plotEnable', false);
            sGui.sAlg.bPlotDOA = false; sGui.sAlg.sMF.bDebugCS = false;
            sGui.sAlg.algDOA = alg;
            sGui.sAlg.sMF.numPeaks = 1; sGui.sAlg.discardDfFOV = CONE_DEG;
            % Sigma and Quality Factor only annotate the DOAs (neither writes sDF.DOA): off for speed
            sGui.sAlg.sClassifier.sSigmaRegressor.bEnabled = false;
            sGui.sAlg.sClassifier.sQualityFactor.bEnabled = false;
            sGui.sSim.bParallel = false; sGui.sSim.bDisplay = false;
            sGui.sSim.relAzimuth_deg = az; sGui.sSim.SNR_dB = snr; sGui.sSim.Freq = FREQ_MHZ;
            sGui.sSim.numberOfSamples = T_SNAP; sGui.sSim.nAddTargets = 0;
            sGui.sSim.NExperiments = nExp; sGui.sSim.nBatches = 1;   % nBatches > 1 repeats seeds (Generate_noise)
            sP = cStruct.Update_default_params_to_struct(sGui, sBase);
            sOutPP = cArray.DOA_Core_Pre_Process(sP);
            sPP = sOutPP.sParams; sPP.sCoocon = []; sPP.sim = [];
            obj = cArray(sPP);
            for ie = obj.sSim.nExpVec
                DOA = obj.Calc_DOA_SA(obj, sOutPP.sExtractedAntPattern, sOutPP.sAlgoAntPattern, sOutPP.sAntPattern, ie, 1);
                row = nan(1, 2); d = DOA(:).'; row(1:min(2, numel(d))) = d(1:min(2, numel(d)));
                R.alg(end+1, 1) = alg; R.az(end+1, 1) = az; R.snr(end+1, 1) = snr; R.DOA(end+1, :) = row;
            end
        end
        fprintf('hof_sweep %s az=%g done (%.0f s)\n', alg, az, toc(t0));
    end
end
R.phaseNoise_deg = obj.sSim.phaseNoise_deg; R.nExp = nExp; R.cone = CONE_DEG;
R.alg = cellstr(R.alg);                 % a string array is saved as an object scipy cannot read
save(outFile, '-struct', 'R', '-v7');
fprintf('hof_sweep: %d trials -> %s\n', numel(R.az), outFile);
end
