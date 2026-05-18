%% Complete_Pipeline_Testing.m
% Full P300 RC pipeline (multi-session training + test, plus LOSO)
% - Robust EDF loading using edfinfo for Fs
% - Robust marker extraction (StimulusBegin/Type/Code/CurrentTarget)
% - Epoching, artefact rejection
% - 16 features (4 channels x 4 time-windows)
% - LDA scoring, selection-level decoding, spelled text
%
% Paste this entire file as: Complete_Pipeline_Testing.m
% Then run: Complete_Pipeline_Testing

clear; clc; close all;                                              % Reset workspace, console, figures

%% ========================= USER CONFIG =========================
baseDir = "/Users/omertariksuliman/Library/CloudStorage/OneDrive-CityStGeorge's,UniversityofLondon/BCI_Data/bigP3BCI/StudyA_A01_SE001_RC_Train"; % Folder with EDFs

trainFiles = [ ...
    "A_01_SE001_RC_Train01.edf" ...
    "A_01_SE001_RC_Train02.edf" ...
    "A_01_SE001_RC_Train03.edf" ...
    "A_01_SE001_RC_Train04.edf" ...
];                                                                  % Training sessions (pooled)

testFile  = "A_01_SE001_RC_Train05.edf";                             % Test session for Option 1

useEEGChannels = ["EEG_Pz","EEG_Cz","EEG_POz","EEG_Oz"];             % Channels to use

% Epoching parameters
tPre  = 0.0;                                                         % Seconds before stimulus onset (baseline not required here)
tPost = 0.8;                                                         % Seconds after stimulus onset

% Feature windows in seconds (typical P300-ish windows; tune later)
featWins = [ ...
    0.10 0.20
    0.20 0.35
    0.35 0.50
    0.50 0.70
];                                                                   % 4 windows => 4 features per channel

% Artefact rejection thresholds (tune these later)
doArtefactReject = true;                                             % Enable/disable artefact rejection
p2pThresh_uV     = 150;                                              % Peak-to-peak threshold per epoch per channel (microvolts)
rmsThresh_uV     = inf;                                              % Baseline RMS threshold (set finite if you want)

% RC speller layout (you said 9 rows, 8 cols earlier)
R = 9;                                                               % Number of rows
C = 8;                                                               % Number of columns
stimCodeMax = R + C;                                                 % StimulusCode should be 1..(R+C)

% Speller grid (OPTIONAL LOAD FROM FILE)
% If you have the exact speller layout used in the experiment, put it in a MAT file containing variable "grid"
% gridMatFile = baseDir + "/speller_grid.mat";                       % Example path
gridMatFile = "";                                                    % Leave "" to use default grid below

% Default grid (EDIT THIS ONCE YOU CONFIRM THE REAL LAYOUT)
% NOTE: This is a placeholder 9x8 = 72 symbols.
% Replace with the experiment's exact order if different.
defaultSymbols = [ ...
    "A","B","C","D","E","F","G","H", ...
    "I","J","K","L","M","N","O","P", ...
    "Q","R","S","T","U","V","W","X", ...
    "Y","Z","0","1","2","3","4","5", ...
    "6","7","8","9","_","-",".",",", ...
    "?","!","@","#","$","%","&","*", ...
    "(",")","/","\",";",":","'","""", ...
    "+","=","<",">","[","]","{","}", ...
    " ","SPACE","BKSP","ENTER","TAB","ESC","ALT","CTRL" ...
];                                                                   % 72 tokens (some are placeholders)
% ======================= END USER CONFIG =======================


%% ========================= LOAD / BUILD GRID =========================
grid = buildSpellerGrid(R, C, gridMatFile, defaultSymbols);          % Get grid as string matrix RxC
disp("Speller grid (preview):");                                     % Print preview
disp(grid);                                                          % Show grid


%% ========================= OPTION 1: POOLED TRAIN -> TEST =========================
disp(" ");                                                            % Spacer
disp("=== OPTION 1: POOLED MULTI-SESSION TRAIN -> SINGLE TEST SESSION ==="); % Banner

% --- Extract pooled training features/labels across training EDFs
[Xtr, ytr, infoTr] = extractAcrossFiles(baseDir, trainFiles, useEEGChannels, tPre, tPost, featWins, doArtefactReject, p2pThresh_uV, rmsThresh_uV); % Train data
fprintf("TOTAL TRAIN: trials=%d | features=%d | targets=%d | nontargets=%d\n", size(Xtr,1), size(Xtr,2), sum(ytr==1), sum(ytr==0)); % Summary

% --- Train LDA
ldaModel = fitcdiscr(Xtr, ytr, "DiscrimType","linear", "Prior","uniform"); % Train LDA with uniform prior
disp(" ");                                                            % Spacer
fprintf("LDA trained on %d trials.\n", size(Xtr,1));                  % Confirm

% --- Extract test session features/labels + keep per-flash metadata needed for selection decoding
[Xte, yte, infoTe] = extractOneFile(fullfile(baseDir, testFile), useEEGChannels, tPre, tPost, featWins, doArtefactReject, p2pThresh_uV, rmsThresh_uV); % Test data
fprintf("TEST file: %s | trials=%d | features=%d | targets=%d\n", testFile, size(Xte,1), size(Xte,2), sum(yte==1)); % Summary

% --- Score test flashes
[~, scoreTe] = predict(ldaModel, Xte);                                % LDA outputs posterior scores for each class
posClassCol = find(ldaModel.ClassNames==1, 1);                        % Column index for target class (1)
if isempty(posClassCol), posClassCol = 2; end                         % Fallback if class ordering differs
pTarget = scoreTe(:, posClassCol);                                    % Posterior P(target)
logOdds = log(pTarget ./ max(1-pTarget, eps));                        % Convert to log-odds for easier separation plots

% --- Plot score distribution (test)
figure;                                                               % New figure
hold on;                                                              % Overlay histograms
histogram(logOdds(yte==0), 12, "FaceAlpha",0.6);                      % Non-target distribution
histogram(logOdds(yte==1), 12, "FaceAlpha",0.6);                      % Target distribution
xlabel("Target score (log-odds)");                                    % X label
ylabel("Count");                                                      % Y label
title("TEST: LDA target-score distribution (log-odds)");              % Title
legend("Non-target","Target");                                        % Legend
grid on;                                                              % Grid

% --- Selection-level decoding + spelled text
disp(" ");                                                            % Spacer
disp("=== SELECTION-LEVEL RESULTS (TEST) ===");                       % Banner
selRes = decodeSelections(infoTe, logOdds, R, C, stimCodeMax, grid);  % Decode each selection into row/col + char

% --- Print selection metrics and table
printSelectionResults(selRes);                                        % Show accuracies + table
disp(" ");                                                            % Spacer
disp("Spelled text (per selection):");                                % Banner
disp(selRes.spelledText);                                             % Show spelled string


%% ========================= OPTION 2: LOSO (LEAVE-ONE-SESSION-OUT) =========================
disp(" ");                                                            % Spacer
disp("=== OPTION 2: LEAVE-ONE-SESSION-OUT (LOSO) ===");               % Banner

allFiles = [trainFiles, testFile];                                    % Use all available sessions in LOSO
losoAcc = nan(numel(allFiles),1);                                     % Preallocate accuracies

for k = 1:numel(allFiles)                                             % Loop each session as hold-out
    holdout = allFiles(k);                                            % This session is test
    trainSet = allFiles(allFiles~=holdout);                           % Remaining sessions are train
    
    % Extract training pooled
    [Xk, yk, ~] = extractAcrossFiles(baseDir, trainSet, useEEGChannels, tPre, tPost, featWins, doArtefactReject, p2pThresh_uV, rmsThresh_uV); % Train folds
    
    % Train LDA for this fold
    mk = fitcdiscr(Xk, yk, "DiscrimType","linear", "Prior","uniform"); % LDA
    
    % Extract holdout test data
    [Xh, yh, infoH] = extractOneFile(fullfile(baseDir, holdout), useEEGChannels, tPre, tPost, featWins, doArtefactReject, p2pThresh_uV, rmsThresh_uV); % Holdout
    [~, scH] = predict(mk, Xh);                                       % Score
    posColH = find(mk.ClassNames==1, 1);                              % Positive column
    if isempty(posColH), posColH = 2; end                             % Fallback
    pH = scH(:, posColH);                                             % Posterior
    logOddsH = log(pH ./ max(1-pH, eps));                             % Log-odds
    
    % Decode selections and compute RC accuracy
    selH = decodeSelections(infoH, logOddsH, R, C, stimCodeMax, grid); % Selection decoding
    losoAcc(k) = selH.accRC;                                          % Row+Col accuracy
    
    fprintf("LOSO hold-out %s => RC acc = %.3f\n", holdout, losoAcc(k)); % Report
end

fprintf("\nLOSO mean RC accuracy = %.3f (over %d sessions)\n", mean(losoAcc,"omitnan"), numel(losoAcc)); % Mean acc


%% ========================= LOCAL FUNCTIONS =========================
function grid = buildSpellerGrid(R, C, gridMatFile, defaultSymbols)
%BUILD SPELLER GRID Loads grid from MAT file if provided, otherwise uses defaultSymbols.

    if strlength(gridMatFile) > 0 && isfile(gridMatFile)              % If a grid file path is provided and exists
        S = load(gridMatFile);                                        % Load MAT file
        if isfield(S,"grid")                                          % Expect variable named "grid"
            grid = string(S.grid);                                    % Convert to string
            if ~isequal(size(grid), [R C])                            % Validate dimensions
                error("Loaded grid is %dx%d, expected %dx%d.", size(grid,1), size(grid,2), R, C); % Throw
            end
            return;                                                   % Done
        else
            error("MAT file does not contain variable named 'grid'.");% Throw
        end
    end
    
    if numel(defaultSymbols) < R*C                                    % Ensure enough symbols
        error("defaultSymbols has %d items but needs %d (R*C).", numel(defaultSymbols), R*C); % Throw
    end
    
    grid = reshape(string(defaultSymbols(1:R*C)), [C R]).';           % Fill row-major into RxC (reshape uses column-major)
end

function [Xall, yall, infoAll] = extractAcrossFiles(baseDir, files, useEEGChannels, tPre, tPost, featWins, doAR, p2pThr, rmsThr)
%EXTRACT ACROSS FILES Loops EDF files and concatenates features/labels and per-flash metadata.

    Xall = [];                                                        % Feature accumulator
    yall = [];                                                        % Label accumulator
    infoAll = [];                                                     % Metadata accumulator (struct array)
    
    disp("=== TRAIN EXTRACTION ===");                                  % Banner
    
    for i = 1:numel(files)                                            % Loop each EDF file
        f = fullfile(baseDir, files(i));                              % Full path
        [Xi, yi, infoi] = extractOneFile(f, useEEGChannels, tPre, tPost, featWins, doAR, p2pThr, rmsThr); % Extract
        Xall = [Xall; Xi]; %#ok<AGROW>                                % Append features
        yall = [yall; yi]; %#ok<AGROW>                                % Append labels
        infoAll = appendInfo(infoAll, infoi);                         % Append metadata
        fprintf("TRAIN file %d/%d: %s | trials=%d | features=%d | targets=%d\n", i, numel(files), files(i), size(Xi,1), size(Xi,2), sum(yi==1)); % Summary
    end
end

function infoAll = appendInfo(infoAll, infoi)
%APPENDINFO Concatenate metadata structs safely.

    if isempty(infoAll)                                               % If first
        infoAll = infoi;                                              % Set
    else
        infoAll = cat(1, infoAll, infoi);                             % Vertical concat
    end
end

function [X, y, info] = extractOneFile(edfPath, useEEGChannels, tPre, tPost, featWins, doAR, p2pThr, rmsThr)
%EXTRACTONEFILE Loads EDF, finds stimulus onsets, epochs EEG, artefact rejects, extracts features.
% Returns:
%   X    : Ntrials x Nfeatures
%   y    : Ntrials x 1 (1=target, 0=non-target)
%   info : struct with per-trial metadata needed for selection decoding

    fprintf("Loaded: %s | ", edfPath);                                 % Start log
    
    [tt, Fs] = loadEDFToTimetableAndFs(edfPath);                       % Load timetable and Fs robustly
    
    fprintf("Fs=%.3f Hz\n", Fs);                                       % Print Fs
    
    % ---- Extract epochs + labels + metadata
    [E, y, meta] = extractEpochs(tt, Fs, useEEGChannels, tPre, tPost); % Epoch extraction
    
    % ---- Artefact rejection
    if doAR                                                            % If enabled
        keep = artefactReject(E, Fs, tPre, p2pThr, rmsThr);            % Find good epochs
        E = E(:,:,keep);                                              % Keep epochs
        y = y(keep);                                                  % Keep labels
        meta = subsetMeta(meta, keep);                                 % Keep metadata aligned
        fprintf("Artefact rejection: kept %d / %d epochs\n", sum(keep), numel(keep)); % Log
    end
    
    % ---- Feature extraction
    X = extractFeatures(E, Fs, featWins);                              % Ntrials x features
    
    % ---- Build info struct (one row per epoch)
    info = meta;                                                       % Return meta as info (struct array)
end

function meta2 = subsetMeta(meta, keep)
%SUBSETMETA Applies logical index to struct array meta.

    meta2 = meta(keep);                                               % Subset
end

function [tt, Fs] = loadEDFToTimetableAndFs(edfPath)
%LOADEDFTOTIMETABLEANDFS Uses edfinfo to infer Fs robustly, then edfread.
% Avoids inferFs() on timetable time axis (which failed for you earlier).

    if ~isfile(edfPath)                                               % Validate file exists
        error("EDF not found: %s", edfPath);                           % Throw
    end
    
    info = edfinfo(edfPath);                                          % Read EDF metadata
    
    % Pick a signal to compute Fs (prefer EEG_Pz if present)
    sigNames = string(info.SignalLabels);                              % Signal labels
    
    % Choose first EEG-like signal for Fs estimation
    idx = find(contains(sigNames, "EEG", "IgnoreCase", true), 1);       % Find EEG channel
    if isempty(idx)                                                   % If none
        idx = 1;                                                      % Fallback to first signal
    end
    
    % Compute Fs = samples per data record / record duration
    nSampPerRec = double(info.NumSamples(idx));                        % Samples per record for that signal
    recDurSec   = seconds(info.DataRecordDuration);                    % Record duration in seconds
    Fs          = nSampPerRec / recDurSec;                             % Sampling rate
    
    if ~isfinite(Fs) || Fs <= 0                                        % Validate
        error("Invalid Fs computed from edfinfo.");                    % Throw
    end
    
    % Read full EDF into timetable
    tt = edfread(edfPath);                                             % Timetable with variables as signals/markers
    
    if height(tt) < 2                                                  % Safety: must have samples
        error("Timetable has fewer than 2 samples after edfread: %s", edfPath); % Throw
    end
end

function [E, y, meta] = extractEpochs(tt, Fs, useEEGChannels, tPre, tPost)
%EXTRACTEPOCHS Finds stimulus onset indices, extracts EEG epochs, and sets labels.
% Assumes marker variables exist: StimulusBegin, StimulusType, StimulusCode, CurrentTarget.
% Uses StimulusBegin rising edges as onsets.

    % ---- Get variable names
    vars = string(tt.Properties.VariableNames);                        % All variable names
    
    % ---- Find marker variables (robust by contains)
    vBegin = pickVar(vars, "StimulusBegin");                           % Begin marker
    vType  = pickVar(vars, "StimulusType");                            % Type marker
    vCode  = pickVar(vars, "StimulusCode");                            % Code marker
    vCT    = pickVar(vars, "CurrentTarget");                            % Current target
    
    % ---- Pull marker arrays and convert robustly to numeric
    stimBegin = toNumeric(tt.(char(vBegin)));                          % StimulusBegin numeric vector
    stimType  = toNumeric(tt.(char(vType)));                           % StimulusType numeric vector
    stimCode  = toNumeric(tt.(char(vCode)));                           % StimulusCode numeric vector
    currTarg  = toNumeric(tt.(char(vCT)));                             % CurrentTarget numeric vector
    
    % ---- Optional marker preview plot (first ~2s)
    nPrev = min(round(2*Fs), numel(stimBegin));                        % Samples for ~2 seconds
    tPrev = (0:nPrev-1)/Fs;                                            % Time axis
    figure;                                                           % New figure
    plot(tPrev, stimBegin(1:nPrev), "LineWidth",1.2); hold on;         % Plot begin
    plot(tPrev, stimCode(1:nPrev),  "LineWidth",1.2);                  % Plot code
    plot(tPrev, stimType(1:nPrev),  "LineWidth",1.2);                  % Plot type
    title("Markers preview (first ~2s)");                              % Title
    xlabel("Time (s)"); ylabel("Marker value"); grid on;               % Labels
    legend("StimulusBegin","StimulusCode","StimulusType");             % Legend
    
    % ---- Detect stimulus onsets: rising edges in StimulusBegin
    % Often StimulusBegin is 0/1; use threshold 0.5 and rising edge diff.
    b = stimBegin > 0.5;                                               % Binarize
    onsets = find(diff([0; b]) == 1);                                  % Rising edges
    
    fprintf("Detected %d stimulus onsets.\n", numel(onsets));           % Log
    
    if isempty(onsets)                                                 % If none found
        error("Detected 0 stimulus onsets. Check marker channels in EDF."); % Stop with helpful error
    end
    
    % ---- Build epoch sample offsets
    sPre  = round(tPre  * Fs);                                         % Samples before onset
    sPost = round(tPost * Fs);                                         % Samples after onset
    winN  = sPost - sPre + 1;                                          % Samples per epoch
    
    % ---- Get EEG channel matrix [Nsamp x Nch]
    Xsig = nan(height(tt), numel(useEEGChannels));                     % Preallocate
    for c = 1:numel(useEEGChannels)                                    % Loop channels
        vn = useEEGChannels(c);                                        % Channel name
        if ~any(vars == vn)                                            % Ensure exists
            error("EEG channel not found in EDF timetable: %s", vn);   % Throw
        end
        Xsig(:,c) = toNumeric(tt.(char(vn)));                          % Numeric signal column
    end
    
    % ---- Extract epochs
    nTr = numel(onsets);                                               % Number of trials
    E = nan(winN, size(Xsig,2), nTr);                                  % [time x ch x trial]
    y = zeros(nTr,1);                                                  % Labels (0/1)
    meta = repmat(struct( ...
        "onset", nan, ...
        "stimCode", nan, ...
        "stimType", nan, ...
        "currentTarget", nan, ...
        "fileSampleOnset", nan ...
    ), nTr, 1);                                                        % Struct array metadata
    
    % ---- Loop each onset and cut epoch window
    for k = 1:nTr                                                      % For each trial
        idx0 = onsets(k);                                              % Onset sample index
        a = idx0 + sPre;                                               % Start sample
        b2 = idx0 + sPost;                                             % End sample
        
        if a < 1 || b2 > height(tt)                                    % Boundary check
            continue;                                                  % Skip out-of-range epochs
        end
        
        E(:,:,k) = Xsig(a:b2, :);                                      % Copy epoch
        
        sc = stimCode(idx0);                                           % Code at onset
        st = stimType(idx0);                                           % Type at onset (target/non-target label)
        ct = currTarg(idx0);                                           % CurrentTarget at onset
        
        % In this dataset, StimulusType seems to encode target vs non-target.
        % If StimulusType is 1 for target and 0 for non-target, this works.
        % If StimulusType uses different coding, you can remap here.
        y(k) = double(st == 1);                                        % Label as 1 if target
        
        meta(k).onset = idx0;                                          % Store onset index
        meta(k).stimCode = sc;                                         % Store stimulus code
        meta(k).stimType = st;                                         % Store stimulus type
        meta(k).currentTarget = ct;                                    % Store current target
        meta(k).fileSampleOnset = idx0;                                % Store file onset sample
    end
    
    % ---- Remove any epochs that were skipped (all-NaN)
    good = squeeze(all(all(isfinite(E),1),2));                         % Trials with finite data
    E = E(:,:,good);                                                   % Keep good epochs
    y = y(good);                                                       % Keep labels
    meta = meta(good);                                                 % Keep metadata
    
    fprintf("Targets: %d | Non-targets: %d | Target ratio: %.4f\n", sum(y==1), sum(y==0), mean(y==1)); % Label stats
    fprintf("Using channels: %s\n", strjoin(useEEGChannels, ", "));     % Channels
    fprintf("Valid epochs kept: %d / %d\n", size(E,3), nTr);           % Epoch count
end

function v = pickVar(vars, key)
%PICKVAR Chooses a variable name from vars that contains key (case-insensitive).

    idx = find(contains(vars, key, "IgnoreCase", true), 1);            % Find first match
    if isempty(idx)                                                   % If not found
        error("Marker variable not found: %s", key);                   % Throw
    end
    v = vars(idx);                                                    % Return name
end

function x = toNumeric(x)
%TONUMERIC Robust conversion to a numeric column vector.
% Handles numeric, logical, string, char, cell arrays (common EDF quirks).

    if istimetable(x)                                                 %#ok<ISMT> 
        x = x.Variables;                                              % Unwrap timetable to raw array
    end
    
    if isnumeric(x)                                                   % If already numeric
        x = double(x(:));                                             % Column double
        return;                                                       % Done
    end
    
    if islogical(x)                                                   % If logical
        x = double(x(:));                                             % Convert to double
        return;                                                       % Done
    end
    
    if isstring(x)                                                    % If string array
        x = str2double(x(:));                                         % Convert to double (NaN for non-numeric)
        return;                                                       % Done
    end
    
    if ischar(x)                                                      % If char
        x = str2double(string(x(:)));                                 % Convert
        return;                                                       % Done
    end
    
    if iscell(x)                                                      % If cell array
        % Try to convert cell contents to numeric
        try                                                         
            xc = cellfun(@(z) localCellToDouble(z), x(:));            % Convert each cell element
            x = double(xc(:));                                        % Column vector
            return;                                                   % Done
        catch
            error("Could not numeric-convert a cell marker/signal.");  % Throw
        end
    end
    
    % Final fallback
    error("Unsupported data type for numeric conversion: %s", class(x)); % Throw
end

function d = localCellToDouble(z)
%LOCALCELLTODOUBLE Converts one cell element to double.

    if isnumeric(z)                                                   % Numeric inside cell
        d = double(z);                                                % Convert
        return;                                                       % Done
    end
    if islogical(z)                                                   % Logical inside cell
        d = double(z);                                                % Convert
        return;                                                       % Done
    end
    if isstring(z)                                                    % String inside cell
        d = str2double(z);                                            % Convert
        return;                                                       % Done
    end
    if ischar(z)                                                      % Char inside cell
        d = str2double(string(z));                                    % Convert
        return;                                                       % Done
    end
    d = NaN;                                                          % Unknown -> NaN
end

function keep = artefactReject(E, Fs, tPre, p2pThr, rmsThr)
%ARTEFACTREJECT Simple artefact rejection on EEG epochs.
% - Peak-to-peak threshold per channel
% - Optional baseline RMS threshold using first 100ms (if available)

    nTr = size(E,3);                                                  % Number of epochs
    keep = true(nTr,1);                                               % Keep mask
    
    % Baseline window indices (first 100 ms of epoch)
    baseN = min(size(E,1), round(0.10*Fs));                            % 100 ms or shorter if epoch shorter
    baseIdx = 1:baseN;                                                % Baseline indices
    
    for k = 1:nTr                                                      % Loop epochs
        ep = E(:,:,k);                                                % One epoch [time x ch]
        
        % Peak-to-peak per channel
        p2p = max(ep, [], 1) - min(ep, [], 1);                         % 1 x ch
        
        if any(p2p > p2pThr)                                          % If any channel exceeds threshold
            keep(k) = false;                                          % Reject
            continue;                                                 % Next epoch
        end
        
        % Baseline RMS per channel (optional)
        if isfinite(rmsThr)                                           % Only if threshold is finite
            base = ep(baseIdx, :);                                    % Baseline segment
            rmsv = sqrt(mean(base.^2, 1));                             % RMS
            if any(rmsv > rmsThr)                                     % Threshold check
                keep(k) = false;                                      % Reject
                continue;                                             % Next epoch
            end
        end
    end
end

function X = extractFeatures(E, Fs, featWins)
%EXTRACTFEATURES Mean amplitude in each window for each channel.
% E: [time x ch x trial]
% Output: [trial x (ch * nWins)]

    nTr = size(E,3);                                                  % Trials
    nCh = size(E,2);                                                  % Channels
    nW  = size(featWins,1);                                           % Windows
    
    X = nan(nTr, nCh*nW);                                             % Preallocate
    
    for k = 1:nTr                                                     % For each trial
        featRow = nan(1, nCh*nW);                                     % One feature row
        col = 1;                                                      % Feature index
        
        for c = 1:nCh                                                 % For each channel
            sig = E(:,c,k);                                           % Signal vector
            
            for w = 1:nW                                              % For each window
                a = max(1, round(featWins(w,1)*Fs));                  % Start index
                b = min(numel(sig), round(featWins(w,2)*Fs));         % End index
                featRow(col) = mean(sig(a:b), "omitnan");             % Mean amplitude in window
                col = col + 1;                                        % Advance feature col
            end
        end
        
        X(k,:) = featRow;                                             % Store features
    end
end

function selRes = decodeSelections(info, scores, R, C, stimCodeMax, grid)
%DECODESELECTIONS Groups flashes into selections using CurrentTarget changes,
% then picks row/col by summing scores by StimulusCode.
%
% info(k) must have fields:
%   - currentTarget
%   - stimCode

    n = numel(info);                                                  % Number of flashes
    
    stimCode = nan(n,1);                                              % Stimulus code per flash
    currTarg = nan(n,1);                                              % Current target per flash
    
    for i = 1:n                                                       % Loop flashes
        stimCode(i) = info(i).stimCode;                               % Code
        currTarg(i) = info(i).currentTarget;                          % CurrentTarget
    end
    
    % Identify selection boundaries by changes in CurrentTarget
    % (This matched your earlier working approach.)
    changeIdx = find(diff([currTarg(1); currTarg]) ~= 0);              % Indices where target changes
    selStart = changeIdx;                                             % Starts at each change
    selEnd   = [changeIdx(2:end)-1; n];                               % Ends just before next change
    
    % If diff logic produces empty (rare), fallback: one selection
    if isempty(selStart)                                              % If none detected
        selStart = 1;                                                 % Start
        selEnd   = n;                                                 % End
    end
    
    nSel = numel(selStart);                                           % Number of selections
    fprintf("Detected %d selections (from CurrentTarget changes).\n", nSel); % Log
    
    trueRow = nan(nSel,1);                                            % True row
    trueCol = nan(nSel,1);                                            % True col
    predRow = nan(nSel,1);                                            % Pred row
    predCol = nan(nSel,1);                                            % Pred col
    predChar = strings(nSel,1);                                       % Pred char
    trueChar = strings(nSel,1);                                       % True char
    correctRC = false(nSel,1);                                        % Correct row+col
    
    for s = 1:nSel                                                    % For each selection
        a = selStart(s);                                              % Start flash index
        b = selEnd(s);                                                % End flash index
        
        % Determine the "true target" for this selection robustly (no mode("omitnan"))
        ctSeg = currTarg(a:b);                                        % CurrentTarget segment
        ctSeg = ctSeg(isfinite(ctSeg));                               % Remove NaNs
        if isempty(ctSeg)                                             % If none
            trueTarg = NaN;                                           % Unknown
        else
            trueTarg = mode(ctSeg);                                   % Mode (works in older MATLAB)
        end
        
        % Convert true target index -> row/col if it refers to grid indices
        [tr, tc] = targetToRowCol(trueTarg, R, C);                    % Map
        trueRow(s) = tr;                                              % Save
        trueCol(s) = tc;                                              % Save
        
        % Sum scores by StimulusCode within selection
        scSeg  = stimCode(a:b);                                       % Codes for flashes
        scrSeg = scores(a:b);                                         % Scores for flashes
        
        % Only keep valid codes 1..(R+C)
        ok = isfinite(scSeg) & scSeg>=1 & scSeg<=stimCodeMax & isfinite(scrSeg); % Valid
        scSeg  = scSeg(ok);                                           % Filter
        scrSeg = scrSeg(ok);                                          % Filter
        
        sumByCode = zeros(stimCodeMax,1);                             % Accumulator per code
        for ii = 1:numel(scSeg)                                       % Loop flashes in selection
            sumByCode(scSeg(ii)) = sumByCode(scSeg(ii)) + scrSeg(ii); % Add score
        end
        
        % Decode: row codes = 1..R, col codes = (R+1)..(R+C)
        [~, rHat] = max(sumByCode(1:R));                               % Best row code
        [~, cHat] = max(sumByCode(R+1:R+C));                           % Best col offset
        cHat = cHat;                                                  % 1..C
        
        predRow(s) = rHat;                                            % Pred row
        predCol(s) = cHat;                                            % Pred col
        
        % Map to characters using grid
        predChar(s) = grid(rHat, cHat);                               % Predicted char
        
        if isfinite(tr) && isfinite(tc)                               % If GT exists
            trueChar(s) = grid(tr, tc);                               % True char
            correctRC(s) = (rHat==tr) && (cHat==tc);                  % Correct?
        else
            trueChar(s) = "";                                         % Unknown
            correctRC(s) = false;                                     % Unknown treated as false
        end
    end
    
    % Build result table
    T = table((1:nSel)', trueRow, predRow, trueCol, predCol, correctRC, predChar, trueChar, ...
        "VariableNames", ["Sel","TrueRow","PredRow","TrueCol","PredCol","CorrectRC","PredChar","TrueChar"]); % Table
    
    % Accuracies (only on selections where GT exists)
    hasGT = isfinite(trueRow) & isfinite(trueCol);                    % Valid GT selections
    nGT = sum(hasGT);                                                 % Count
    accRow = mean(predRow(hasGT)==trueRow(hasGT));                    % Row accuracy
    accCol = mean(predCol(hasGT)==trueCol(hasGT));                    % Col accuracy
    accRC  = mean(correctRC(hasGT));                                  % Row+Col accuracy
    
    % Spelled text from predicted chars
    spelled = join(predChar', "");                                    % Concatenate
    
    % Package results
    selRes = struct();                                                % Init struct
    selRes.table = T;                                                 % Table
    selRes.accRow = accRow;                                           % Row acc
    selRes.accCol = accCol;                                           % Col acc
    selRes.accRC  = accRC;                                            % RC acc
    selRes.nSel = nSel;                                               % Number selections
    selRes.nGT = nGT;                                                 % Number with GT
    selRes.spelledText = spelled;                                     % Spelled text
end

function [r, c] = targetToRowCol(targ, R, C)
%TARGETTOROWCOL Maps CurrentTarget index to row/col in RxC grid.
% Assumes CurrentTarget is 1..(R*C) in row-major order.

    if ~isfinite(targ)                                                % If NaN
        r = NaN; c = NaN;                                             % Unknown
        return;                                                       % Done
    end
    
    targ = round(targ);                                               % Must be integer-like
    if targ < 1 || targ > R*C                                         % Out of grid range
        r = NaN; c = NaN;                                             % Unknown mapping
        return;                                                       % Done
    end
    
    r = ceil(targ / C);                                               % Row index (1..R)
    c = targ - (r-1)*C;                                               % Col index (1..C)
end

function printSelectionResults(selRes)
%PRINTSELECTIONRESULTS Prints accuracies and a preview table.

    fprintf("Valid selections with GT row+col: %d / %d\n", selRes.nGT, selRes.nSel); % GT count
    fprintf("Row accuracy:     %.3f (%d/%d)\n", selRes.accRow, round(selRes.accRow*selRes.nGT), selRes.nGT); % Row acc
    fprintf("Col accuracy:     %.3f (%d/%d)\n", selRes.accCol, round(selRes.accCol*selRes.nGT), selRes.nGT); % Col acc
    fprintf("Row+Col accuracy: %.3f (%d/%d)\n", selRes.accRC,  round(selRes.accRC*selRes.nGT),  selRes.nGT); % RC acc
    
    disp(" ");                                                        % Spacer
    disp("First selections table (TEST):");                            % Label
    disp(selRes.table);                                               % Display
end
