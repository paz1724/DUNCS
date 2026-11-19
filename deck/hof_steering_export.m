function hof_steering_export(outFile, checkFile)
%% Export the steering Hof's DOA pipeline uses, in the sSteering format SystemModel loads.
%  Built exactly as Excel_core_wrapper("DOA") -> DOACore builds it (DOA_Core_Pre_Process).
%  Its generator steering (cArray.Extract_antenna_pattern, a spline of the processed pattern at the
%  exact azimuth) is sampled every FINE_STEP_DEG inside +/-FINE_SPAN_DEG, so the bench's linear
%  interpolation between samples reproduces the spline; outside that span the samples are the
%  algorithm grid (sAlgoAntPattern on sSim.Azimuth_All), which equals the generator on its own nodes.
%  checkFile gets Hof's steering at random azimuths, to test the Python side against.
%  Run:  matlab -batch "cd('C:\GitHub\Hof\DOA1'); addpath('C:\GitHub\DUNCS\deck'); hof_steering_export('C:\GitHub\DUNCS\data\simulations\steering\ULA3_Mid_hof.mat','<check.mat>')"
%  (src/config/subspaceNet.yaml antenna_pattern_file points at that output.)
FINE_STEP_DEG = 0.001;
FINE_SPAN_DEG = 90;
N_CHECK = 2000;
CHECK_SEED = 7;
addpath(genpath('C:\GitHub\Hof\DOA1\Code'));
sPT = cHHTest.Get_test_parameters_from_excel_and_defaults("DOA", "");
tn = fieldnames(sPT); sParams = sPT.(tn{1});
sGui = struct('plotEnable', false); sGui.sSim.bDisplay = false; sGui.sAlg.bPlotDOA = false;
sParams = cStruct.Update_default_params_to_struct(sGui, sParams);
sOutPP = cArray.DOA_Core_Pre_Process(sParams);
sP = sOutPP.sParams; sAntPattern = sOutPP.sAntPattern;
extract = @(az) cArray.Extract_antenna_pattern(sP.sSim, sAntPattern, sP.sSim.Freq, struct('Az', az, 'El', 90 * ones(size(az))));

fineAz = -FINE_SPAN_DEG:FINE_STEP_DEG:FINE_SPAN_DEG;
sFine = extract(fineAz);
algoAz = sP.sSim.Azimuth_All;
algoPh = sOutPP.sAlgoAntPattern.Phasor;
out = abs(algoAz) > FINE_SPAN_DEG;
[phi, order] = sort([fineAz, algoAz(out)]);
A = [sFine.Phasor, algoPh(:, out)];
sSteering.freq = sP.sSim.Freq;
sSteering.phi = phi(:);
sSteering.A = reshape(A(:, order), size(A, 1), [], 1);
sSteering.source = "Hof DOACore: cArray.Extract_antenna_pattern, " + string(sP.sSim.antennaPatternType);
sSteering.refElementInd = sP.sSim.refElementInd;
sSteering.phaseNoise_deg = sP.sSim.phaseNoise_deg;
save(outFile, 'sSteering', '-v7');

rng(CHECK_SEED);
checkAz = -FINE_SPAN_DEG + 2 * FINE_SPAN_DEG * rand(1, N_CHECK);
sChk = extract(checkAz);
C.az = checkAz; C.phasor = sChk.Phasor;
C.algoAz = algoAz; C.algoPhasor = algoPh;
save(checkFile, '-struct', 'C', '-v7');
fprintf('hof_steering_export: %d azimuths (%s), ref element %d, phase noise %g deg -> %s\n', numel(phi), ...
    sSteering.source, sSteering.refElementInd, sSteering.phaseNoise_deg, outFile);
end
