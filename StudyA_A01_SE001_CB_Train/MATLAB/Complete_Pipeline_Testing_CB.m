%% ===============================================================
% COMPLETE PIPELINE – CHECKERBOARD P300 (CB) GENERALISATION
%% ===============================================================

clear; clc; close all;

%% ============================================================
% 0) PARAMETERS
%% ============================================================

files = [
    "A_01_SE001_CB_Train01.edf"
    "A_01_SE001_CB_Train02.edf"
    "A_01_SE001_CB_Train03.edf"
    "A_01_SE001_CB_Train04.edf"
    "A_01_SE001_CB_Train05.edf"
];

useEEG = ["EEG_Pz","EEG_Cz","EEG_POz","EEG_Oz"];
K = 5;   % Top-K decoding

%% ============================================================
% 1) EXTRACT ALL SESSIONS (POOLED TRAINING SET)
%% ============================================================

disp("=== EXTRACTING ALL CB SESSIONS ===");

Xall = []; 
yall = [];
metaAll = [];
allCharVars = [];

for f = 1:numel(files)
    fprintf("\n--- Loading %s ---\n", files(f));

    [X, y, meta, charVars] = extractCB_OneFile(files(f), useEEG);

    Xall   = [Xall;   X];
    yall   = [yall;   y];
    metaAll = cat(1, metaAll, meta);
    allCharVars = charVars;   % same for all files
end

fprintf("\nTOTAL pooled trials = %d\n", size(Xall,1));
fprintf("Detected %d character channels.\n", numel(allCharVars));

%% ============================================================
% 2) TRAIN LDA ON POOLED DATA
%% ============================================================

lda = fitcdiscr(Xall, yall, "DiscrimType","linear","Prior","uniform");
disp(" ");
fprintf("Trained pooled LDA on %d trials.\n", size(Xall,1));

%% ============================================================
% 3) LOSO CROSS-SESSION GENERALISATION
%% ============================================================

disp(" ");
disp("=== LOSO CROSS-SESSION GENERALISATION ===");

results = table(files, zeros(numel(files),1), zeros(numel(files),1), ...
    'VariableNames', {'Session','Acc_1Best','Acc_Top5'});

for f = 1:numel(files)

    holdout = files(f);
    trainIdx = setdiff(1:numel(files), f);
    
    % Build training data for this fold
    Xtrain = []; ytrain = [];
    for t = trainIdx
        [Xt, yt] = extractCB_OneFile(files(t), useEEG);
        Xtrain = [Xtrain; Xt];
        ytrain = [ytrain; yt];
    end

    ldaF = fitcdiscr(Xtrain, ytrain, "DiscrimType","linear","Prior","uniform");

    % Load test (hold-out) file
    [Xtest, ytest, metaTest, charVars] = extractCB_OneFile(holdout, useEEG);

    % Score
    [~, post] = predict(ldaF, Xtest);
    pos = find(ldaF.ClassNames == true);
    p = post(:,pos);
    p = max(min(p,1-1e-6),1e-6);
    scores = log(p./(1-p));

    % Decode character for each selection
    [acc1, accTop] = decodeCB_TopK(metaTest, scores, charVars, K);

    results.Acc_1Best(f) = acc1;
    results.Acc_Top5(f)  = accTop;

    fprintf("Hold-out %s → 1-best acc = %.3f | Top-%d acc = %.3f\n", ...
        holdout, acc1, K, accTop);
end

fprintf("\nMEAN 1-best accuracy = %.3f\n", mean(results.Acc_1Best));
fprintf("MEAN Top-%d accuracy = %.3f\n", K, mean(results.Acc_Top5));

disp(results);

%% ============================================================
% === FUNCTIONS BELOW =========================================
%% ============================================================

function [X, y, meta, charVars] = extractCB_OneFile(fname, useEEG)

    info = edfinfo(fname);
    tt   = edfread(fname);
    vars = string(tt.Properties.VariableNames);

    fs = info.NumSamples(1) / seconds(info.DataRecordDuration);

    %% Clean numeric conversion
    toNum = @(v) local_toNum(v);

    %% --- EEG Length = TRUE data length (NOT markers) ---
    eegLen = inf;
    for c = 1:numel(useEEG)
        eegLen = min(eegLen, numel(toNum(tt.(useEEG(c)))));
    end

    % MUST be reasonably long
    if eegLen < 300
        error("EEG length too short (%d samples). File is corrupted or truncated.", eegLen);
    end

    %% --- markers trimmed to EEG length ---
    stimBegin = toNum(tt.StimulusBegin); stimBegin = stimBegin(1:eegLen);
    stimType  = toNum(tt.StimulusType);  stimType  = stimType(1:eegLen);
    currTgt   = toNum(tt.CurrentTarget); currTgt   = currTgt(1:eegLen);

    %% --- onset detection ---
    stimOn = find(diff(stimBegin)>0)+1;
    stimOn = stimOn(stimOn <= eegLen);

    if isempty(stimOn)
        error("No valid stimulus onsets detected in %s", fname);
    end

    y = stimType(stimOn) > 0;
    currTgtOn = currTgt(stimOn);

    %% --- EEG extraction ---
    EEG = zeros(eegLen, numel(useEEG));

    for c = 1:numel(useEEG)
        sig = toNum(tt.(useEEG(c)));
        sig = sig(1:eegLen);

        % Clean
        sig(~isfinite(sig)) = NaN;
        sig = fillmissing(sig,'linear');
        sig(~isfinite(sig)) = 0;

        EEG(:,c) = sig;
    end

    %% --- Character presentation channels ---
    charVars = vars(contains(vars,"_") & ~startsWith(vars,"EEG_"));
    nChars = numel(charVars);

    CharMat = zeros(eegLen, nChars);
    for i = 1:nChars
        v = toNum(tt.(charVars(i)));
        v = v(1:eegLen);
        v(~isfinite(v)) = 0;
        CharMat(:,i) = v;
    end

    %% --- Filter ---
    bp = designfilt("bandpassiir", ...
        "FilterOrder",6, ...
        "HalfPowerFrequency1",0.5, ...
        "HalfPowerFrequency2",30, ...
        "SampleRate",fs);

    %% --- Epoching ---
    tmin=-0.2; tmax=0.8;
    preS = round(abs(tmin)*fs);
    postS = round(tmax*fs);
    win = preS+postS+1;

    nTr = numel(stimOn);
    nCh = numel(useEEG);
    E   = nan(win, nTr, nCh);

    for c = 1:nCh
        xf = filtfilt(bp, EEG(:,c));  % SAFE NOW

        for i = 1:nTr
            i1 = stimOn(i)-preS;
            i2 = stimOn(i)+postS;
            if i1 >= 1 && i2 <= eegLen
                seg = xf(i1:i2);
                seg = seg - mean(seg(1:preS));
                E(:,i,c) = seg;
            end
        end
    end

    valid = all(squeeze(all(~isnan(E),1)),2);
    E = E(:,valid,:);
    y = y(valid);
    stimOn = stimOn(valid);
    currTgtOn = currTgtOn(valid);

    %% --- Features ---
    featWin = [0.20 0.30;0.30 0.40;0.40 0.50;0.50 0.60];
    te = (-preS:postS)/fs;
    X = zeros(sum(valid), nCh * size(featWin,1));

    col = 1;
    for c = 1:nCh
        for w = 1:size(featWin,1)
            idx = te >= featWin(w,1) & te <= featWin(w,2);
            X(:,col) = squeeze(mean(E(idx,:,c),1));
            col = col+1;
        end
    end

    %% --- Output meta ---
    meta.CharMat = CharMat;
    meta.stimOn = stimOn;
    meta.currTgtOn = currTgtOn;

end


%% ============================================================
% DECODING FUNCTION – 1-BEST + TOP-K
%% ============================================================

function [acc1Best, accTopK] = decodeCB_TopK(meta, scores, charVars, K)

    CharMat = meta.CharMat;
    stimOn = meta.stimOn;
    currTgtOn = meta.currTgtOn;

    newSel = [true; diff(currTgtOn)~=0];
    selID = cumsum(newSel);
    nSel = max(selID);

    pred1 = strings(nSel,1);
    trueC = strings(nSel,1);
    predTop = strings(nSel, K);

    for s = 1:nSel
        idx = selID==s;

        scr = scores(idx);
        ons = stimOn(idx);

        acc = zeros(size(CharMat,2),1);
        hits = zeros(size(CharMat,2),1);

        for i=1:numel(ons)
            shown = find(CharMat(ons(i),:) > 0);
            acc(shown) = acc(shown) + scr(i);
            if scr(i) > 0
                hits(shown) = hits(shown) + 1;
            end
        end

        [~,ord] = sort(acc,'descend');

        pred1(s) = extractBefore(charVars(ord(1)),"_");

        topKchars = strings(1,K);
        for k=1:K
            topKchars(k) = extractBefore(charVars(ord(k)),"_");
        end
        predTop(s,:) = topKchars;

        [~,it] = max(hits);
        trueC(s) = extractBefore(charVars(it),"_");
    end

    acc1Best = mean(pred1 == trueC);
    accTopK = mean(any(predTop == trueC,2));
end

%% ============================================================
% LOCAL CLEAN NUMERIC CONVERTER
%% ============================================================

function x = local_toNum(v)
    % Flatten ANY EDF field safely into a numeric column vector

    % Case 1: already numeric
    if isnumeric(v) || islogical(v)
        x = double(v(:));
        return;
    end

    % Case 2: table cell from edfread
    if istable(v)
        v = v{:,1};
    end

    % Case 3: cell array → concatenate numeric content
    if iscell(v)
        % Each cell contains a vector, so concatenate all
        parts = cellfun(@(c) double(c(:)), v, 'UniformOutput', false);
        x = vertcat(parts{:});
    else
        % Case 4: string or char
        x = str2double(string(v(:)));
    end

    % Final: Clean non-finite values
    x(~isfinite(x)) = 0;
end

