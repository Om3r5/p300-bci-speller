%% ===============================================================
% FINAL CB PIPELINE (MAX1_ROBUST)
%
% Component            Setting
% Spatial filtering    xDAWN (1 component)
% Classifier           Linear LDA (uniform priors)
% Shrinkage            Gamma tuned via inner CV
% Decoding             MAX1_ROBUST
% Top-K                K = 5
% Preprocessing        Global z-score scaling + score calibration
% Cross-validation     LOSO (Leave-One-Session-Out)
%% ===============================================================

clear; clc; close all;

%% ============================================================
% 0) PARAMETERS
%% ============================================================

% Data folder: default to current folder. Override by defining `folder`.
dataFolder = pwd;
if exist("folder","var") == 1 && isfolder(folder)
    dataFolder = folder;
end

% Discover EDF files robustly.
d = dir(fullfile(dataFolder, "A_01_SE001_CB_Train*.edf"));
if isempty(d)
    d = dir(fullfile(dataFolder, "*.edf"));
end
files = string({d.name});
files = sort(files);

if isempty(files)
    error("No EDF files found in folder: %s", dataFolder);
end

useEEG = ["EEG_Pz","EEG_Cz","EEG_POz","EEG_Oz"];
K = 5;
featWin = [0.20 0.30;0.30 0.40;0.40 0.50;0.50 0.60];
nXdawnComp = 1; % fixed by spec
gammaGrid = [0.00 0.02 0.05 0.10];

% MAX1_ROBUST objective parameters
lambdaStd = 0.50;
minWeight = 0.20;

%% ============================================================
% 1) LOAD ALL SESSIONS
%% ============================================================

disp("=== EXTRACTING ALL CB SESSIONS ===");

allSessions = cell(numel(files),1);
allCharVars = [];

for f = 1:numel(files)
    fprintf("\n--- Loading %s ---\n", files(f));
    try
        filePath = fullfile(dataFolder, files(f));
        [X, y, meta, charVars] = extractCB_OneFile(filePath, useEEG, featWin);
        if isempty(y)
            warning("Skipping %s (no valid trials after preprocessing).", files(f));
            continue;
        end
        allSessions{f} = struct("X",X,"y",y,"meta",meta,"charVars",charVars,"file",files(f));
        if isempty(allCharVars)
            allCharVars = charVars;
        end
    catch ME
        warning("Skipping %s due to load/extract error: %s", files(f), ME.message);
    end
end

validMask = ~cellfun(@isempty, allSessions);
allSessions = allSessions(validMask);
files = files(validMask);
files = files(:);

if isempty(allSessions)
    error("No valid sessions loaded from folder: %s", dataFolder);
end

if numel(allSessions) < 2
    error("Need at least 2 valid sessions for LOSO. Found: %d", numel(allSessions));
end

totalTrials = sum(cellfun(@(s) numel(s.y), allSessions));
fprintf("\nTOTAL pooled trials = %d\n", totalTrials);
fprintf("Detected %d character channels.\n", numel(allCharVars));

%% ============================================================
% 2) LOSO OUTER EVALUATION
%% ============================================================

disp(" ");
disp("=== LOSO CROSS-SESSION GENERALISATION ===");

results = table(files, zeros(numel(files),1), zeros(numel(files),1), ...
    'VariableNames', {'Session','Acc_1Best','Acc_Top5'});

for f = 1:numel(files)
    holdout = files(f);
    trainIdx = setdiff(1:numel(files), f);
    trainSess = allSessions(trainIdx);
    testSess = allSessions{f};

    [bestGamma, bestDecCfg, innerStats] = select_max1_robust(trainSess, gammaGrid, featWin, nXdawnComp, K, lambdaStd, minWeight);

    [Xtrain, ytrain, W] = build_training_matrix(trainSess, featWin, nXdawnComp);
    Xtest = build_test_matrix(testSess, W, featWin);

    [Xtrain, mu, sig] = zscore_fit(Xtrain);
    Xtest = zscore_apply(Xtest, mu, sig);

    ldaF = fitcdiscr(Xtrain, ytrain, ...
        "DiscrimType","linear", ...
        "Prior","uniform", ...
        "Gamma", bestGamma);

    scoreCal = fit_score_calibration(compute_logodds(ldaF, Xtrain), ytrain);
    scores = apply_score_calibration(compute_logodds(ldaF, Xtest), scoreCal);

    [acc1, accTop, pred1, predTop, trueC] = decodeCB_TopK(testSess.meta, scores, testSess.charVars, K, bestDecCfg);

    results.Acc_1Best(f) = acc1;
    results.Acc_Top5(f)  = accTop;

    fprintf("Hold-out %s → 1-best = %.3f | Top-%d = %.3f | gamma=%.2f | dec=%s | inner(1=%.3f,5=%.3f,std=%.3f,min=%.3f)\n", ...
        holdout, acc1, K, accTop, bestGamma, char(bestDecCfg.name), ...
        innerStats.mean1, innerStats.mean5, innerStats.std1, innerStats.min1);
    predText = char(strjoin(pred1', ""));
    trueText = char(strjoin(trueC', ""));
    simPct = text_similarity_percent(predText, trueText);
    fprintf("Predicted text: %s\n", predText);
    fprintf("True text:      %s\n", trueText);
    fprintf("Text similarity: %.2f%%\n", simPct);
    fprintf("Top-%d letters per selection:\n", K);
    for s = 1:numel(pred1)
        topStr = strjoin(predTop(s,:), ",");
        fprintf("  %02d | Pred=%s | Top-%d=[%s] | True=%s\n", ...
            s, char(pred1(s)), K, char(topStr), char(trueC(s)));
    end
end

fprintf("\nMEAN 1-best accuracy = %.3f\n", mean(results.Acc_1Best));
fprintf("MEAN Top-%d accuracy = %.3f\n", K, mean(results.Acc_Top5));
disp(results);

%% ============================================================
% LOCAL FUNCTIONS
%% ============================================================

function [X, y, meta, charVars] = extractCB_OneFile(fname, useEEG, featWin)
    info = edfinfo(fname);
    tt   = edfread(fname);
    vars = string(tt.Properties.VariableNames);
    fs = info.NumSamples(1) / seconds(info.DataRecordDuration);

    toNum = @(v) local_toNum(v);

    eegLen = inf;
    for c = 1:numel(useEEG)
        eegLen = min(eegLen, numel(toNum(tt.(useEEG(c)))));
    end
    if eegLen < 300
        error("EEG length too short (%d samples). File is corrupted or truncated.", eegLen);
    end

    stimBegin = toNum(tt.StimulusBegin); stimBegin = stimBegin(1:eegLen);
    stimType  = toNum(tt.StimulusType);  stimType  = stimType(1:eegLen);
    currTgt   = toNum(tt.CurrentTarget); currTgt   = currTgt(1:eegLen);

    stimOn = find(diff(stimBegin)>0)+1;
    stimOn = stimOn(stimOn <= eegLen);
    if isempty(stimOn)
        error("No valid stimulus onsets detected in %s", fname);
    end

    y = stimType(stimOn) > 0;
    currTgtOn = currTgt(stimOn);

    EEG = zeros(eegLen, numel(useEEG));
    for c = 1:numel(useEEG)
        sig = toNum(tt.(useEEG(c)));
        sig = sig(1:eegLen);
        sig(~isfinite(sig)) = NaN;
        sig = fillmissing(sig,'linear');
        sig(~isfinite(sig)) = 0;
        EEG(:,c) = sig;
    end

    charVars = vars(contains(vars,"_") & ~startsWith(vars,"EEG_"));
    nChars = numel(charVars);
    CharMat = zeros(eegLen, nChars);
    for i = 1:nChars
        v = toNum(tt.(charVars(i)));
        v = v(1:eegLen);
        v(~isfinite(v)) = 0;
        CharMat(:,i) = v;
    end

    bp = designfilt("bandpassiir", ...
        "FilterOrder",6, ...
        "HalfPowerFrequency1",0.5, ...
        "HalfPowerFrequency2",30, ...
        "SampleRate",fs);

    tmin=-0.2; tmax=0.8;
    preS = round(abs(tmin)*fs);
    postS = round(tmax*fs);
    win = preS+postS+1;
    te = (-preS:postS)/fs;

    nTr = numel(stimOn);
    nCh = numel(useEEG);
    E = nan(win, nTr, nCh);
    for c = 1:nCh
        xf = filtfilt(bp, EEG(:,c));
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

    X = zeros(sum(valid), nCh * size(featWin,1));
    col = 1;
    for c = 1:nCh
        for w = 1:size(featWin,1)
            idx = te >= featWin(w,1) & te <= featWin(w,2);
            X(:,col) = squeeze(mean(E(idx,:,c),1));
            col = col+1;
        end
    end

    meta.CharMat = CharMat;
    meta.stimOn = stimOn;
    meta.currTgtOn = currTgtOn;
    meta.E = E;
    meta.te = te;
end

function [bestGamma, bestDecCfg, innerStats] = select_max1_robust(trainSess, gammaGrid, featWin, nXdawnComp, K, lambdaStd, minWeight)
    decodeCfgs = [ ...
        struct("name","raw","zscore",false,"flashNorm",false,"top1ByHits",false,"hitWeight",0.0), ...
        struct("name","z","zscore",true,"flashNorm",false,"top1ByHits",false,"hitWeight",0.0), ...
        struct("name","z_flash","zscore",true,"flashNorm",true,"top1ByHits",false,"hitWeight",0.0), ...
        struct("name","raw_top1_hits_b05","zscore",false,"flashNorm",false,"top1ByHits",true,"hitWeight",0.5), ...
        struct("name","raw_top1_hits_b10","zscore",false,"flashNorm",false,"top1ByHits",true,"hitWeight",1.0), ...
        struct("name","z_top1_hits_b05","zscore",true,"flashNorm",false,"top1ByHits",true,"hitWeight",0.5) ...
    ];

    nS = numel(trainSess);
    bestScore = -inf;
    bestGamma = gammaGrid(1);
    bestDecCfg = decodeCfgs(1);
    innerStats = struct("mean1",0.0,"mean5",0.0,"std1",1.0,"min1",0.0);

    for gi = 1:numel(gammaGrid)
        g = gammaGrid(gi);
        for di = 1:numel(decodeCfgs)
            dec = decodeCfgs(di);
            acc1Fold = zeros(nS,1);
            acc5Fold = zeros(nS,1);

            for h = 1:nS
                idxTr = setdiff(1:nS, h);
                [Xtr, ytr, W] = build_training_matrix(trainSess(idxTr), featWin, nXdawnComp);
                Xva = build_test_matrix(trainSess{h}, W, featWin);

                [Xtr, mu, sig] = zscore_fit(Xtr);
                Xva = zscore_apply(Xva, mu, sig);

                mdl = fitcdiscr(Xtr, ytr, ...
                    "DiscrimType","linear", ...
                    "Prior","uniform", ...
                    "Gamma", g);

                cal = fit_score_calibration(compute_logodds(mdl, Xtr), ytr);
                scores = apply_score_calibration(compute_logodds(mdl, Xva), cal);

                [a1, a5] = decodeCB_TopK(trainSess{h}.meta, scores, trainSess{h}.charVars, K, dec);
                acc1Fold(h) = a1;
                acc5Fold(h) = a5;
            end

            m1 = mean(acc1Fold);
            s1 = std(acc1Fold);
            mn1 = min(acc1Fold);
            m5 = mean(acc5Fold);
            score = m1 - lambdaStd*s1 + minWeight*mn1;

            if score > bestScore
                bestScore = score;
                bestGamma = g;
                bestDecCfg = dec;
                innerStats.mean1 = m1;
                innerStats.mean5 = m5;
                innerStats.std1 = s1;
                innerStats.min1 = mn1;
            end
        end
    end
end

function [X, y, W] = build_training_matrix(sessCell, featWin, nXdawnComp)
    Xraw = [];
    y = [];
    E = [];
    for i = 1:numel(sessCell)
        s = sessCell{i};
        Xraw = [Xraw; s.X];
        y = [y; s.y];
        E = cat(2, E, s.meta.E);
    end
    W = xdawn_fit(E, y, nXdawnComp);

    X = [];
    for i = 1:numel(sessCell)
        s = sessCell{i};
        Xxd = extract_xdawn_features(s.meta.E, W, s.meta.te, featWin);
        X = [X; [s.X, Xxd]];
    end
end

function X = build_test_matrix(sess, W, featWin)
    Xxd = extract_xdawn_features(sess.meta.E, W, sess.meta.te, featWin);
    X = [sess.X, Xxd];
end

function W = xdawn_fit(E, y, nComp)
    if ~islogical(y)
        y = y > 0;
    end
    [nT, nTr, nCh] = size(E);
    if nTr ~= numel(y)
        error("xDAWN fit: epochs/labels mismatch.");
    end
    if ~any(y) || ~any(~y)
        W = eye(nCh, min(nComp,nCh));
        return;
    end

    X = reshape(E, [], nCh);
    C = cov(X);

    Tt = squeeze(mean(E(:,y,:),2));
    Tn = squeeze(mean(E(:,~y,:),2));
    Tt = Tt - mean(Tt,1);
    Tn = Tn - mean(Tn,1);
    Rs = 0.5 * ((Tt' * Tt) / nT + (Tn' * Tn) / nT);

    reg = 1e-6 * trace(C) / max(nCh,1);
    [Uc, Dc] = eig(C + reg*eye(nCh));
    d = diag(Dc);
    d(d<=0) = eps;
    Wwhite = Uc * diag(1 ./ sqrt(d)) * Uc';

    M = Wwhite * Rs * Wwhite';
    [U, D] = eig(M);
    [~, idx] = sort(diag(D), "descend");
    U = U(:,idx);

    nComp = min([nComp, nCh, 3]);
    W = Wwhite' * U(:,1:nComp);
end

function X = extract_xdawn_features(E, W, te, featWin)
    Ep = apply_spatial_filter(E, W);
    baseIdx = te < 0;
    if any(baseIdx)
        b = mean(Ep(baseIdx,:,:), 1);
        Ep = Ep - repmat(b, size(Ep,1), 1, 1);
    end

    nComp = size(Ep,3);
    nW = size(featWin,1);
    X = zeros(size(Ep,2), nComp*nW);
    col = 1;
    for c = 1:nComp
        for w = 1:nW
            idx = te >= featWin(w,1) & te <= featWin(w,2);
            X(:,col) = squeeze(mean(Ep(idx,:,c),1));
            col = col + 1;
        end
    end
end

function Ep = apply_spatial_filter(E, W)
    [nT, nTr, nCh] = size(E);
    if size(W,1) ~= nCh
        error("xDAWN projection: channel mismatch.");
    end
    X = reshape(E, [], nCh);
    Z = X * W;
    Ep = reshape(Z, nT, nTr, size(W,2));
end

function [acc1Best, accTopK, pred1, predTop, trueC] = decodeCB_TopK(meta, scores, charVars, K, decodeCfg)
    if nargin < 5 || isempty(decodeCfg)
        decodeCfg = struct("name","raw","zscore",false,"flashNorm",false,"top1ByHits",false,"hitWeight",0.0);
    end

    CharMat = meta.CharMat;
    stimOn = meta.stimOn;
    currTgtOn = meta.currTgtOn;
    K = min(K, numel(charVars));

    newSel = [true; diff(currTgtOn)~=0];
    selID = cumsum(newSel);
    nSel = max(selID);

    pred1 = strings(nSel,1);
    trueC = strings(nSel,1);
    predTop = strings(nSel, K);

    for s = 1:nSel
        idx = selID==s;
        scr = scores(idx);
        if decodeCfg.zscore
            scr = (scr - mean(scr)) ./ max(std(scr), 1e-8);
        end
        ons = stimOn(idx);

        acc = zeros(size(CharMat,2),1);
        hits = zeros(size(CharMat,2),1);
        shownCount = zeros(size(CharMat,2),1);

        for i=1:numel(ons)
            shown = find(CharMat(ons(i),:) > 0);
            acc(shown) = acc(shown) + scr(i);
            shownCount(shown) = shownCount(shown) + 1;
            if scr(i) > 0
                hits(shown) = hits(shown) + 1;
            end
        end
        if decodeCfg.flashNorm
            acc = acc ./ max(shownCount,1);
        end

        [~, ord] = sort(acc,'descend');
        topOrd = ord(1:K);

        if decodeCfg.top1ByHits
            a = normalize_vec(acc(topOrd));
            h = normalize_vec(hits(topOrd));
            mix = a + decodeCfg.hitWeight * h;
            [~, ib] = max(mix);
            pred1(s) = extractBefore(charVars(topOrd(ib)),"_");
        else
            pred1(s) = extractBefore(charVars(topOrd(1)),"_");
        end

        predTop(s,:) = extractBefore(charVars(topOrd),"_");
        [~,it] = max(hits);
        trueC(s) = extractBefore(charVars(it),"_");
    end

    acc1Best = mean(pred1 == trueC);
    accTopK = mean(any(predTop == trueC,2));
end

function v = normalize_vec(x)
    x = x(:);
    sd = std(x);
    if sd < 1e-8
        v = x - mean(x);
    else
        v = (x - mean(x)) ./ sd;
    end
end

function [Xz, mu, sig] = zscore_fit(X)
    mu = mean(X,1);
    sig = std(X,0,1);
    sig(sig < 1e-8) = 1;
    Xz = (X - mu) ./ sig;
end

function Xz = zscore_apply(X, mu, sig)
    sig(sig < 1e-8) = 1;
    Xz = (X - mu) ./ sig;
end

function scores = compute_logodds(mdl, X)
    [~, post] = predict(mdl, X);
    pos = find(mdl.ClassNames == true);
    p = post(:,pos);
    p = max(min(p,1-1e-6),1e-6);
    scores = log(p./(1-p));
end

function cal = fit_score_calibration(scores, y)
    pos = scores(y==1);
    neg = scores(y==0);
    if isempty(pos) || isempty(neg)
        cal.bias = 0;
        cal.scale = 1;
        return;
    end
    cal.bias = 0.5 * (median(pos) + median(neg));
    s = std([pos; neg]);
    if s < 1e-8
        s = 1;
    end
    cal.scale = 1 / s;
end

function sout = apply_score_calibration(scores, cal)
    sout = (scores - cal.bias) * cal.scale;
end

function pct = text_similarity_percent(predText, trueText)
    predText = char(predText);
    trueText = char(trueText);
    m = max(length(predText), length(trueText));
    if m == 0
        pct = 100;
        return;
    end
    d = levenshtein_distance(predText, trueText);
    pct = max(0, (1 - d / m) * 100);
end

function d = levenshtein_distance(a, b)
    la = length(a);
    lb = length(b);
    D = zeros(la+1, lb+1);
    D(:,1) = 0:la;
    D(1,:) = 0:lb;
    for i = 2:la+1
        for j = 2:lb+1
            cost = ~(a(i-1) == b(j-1));
            D(i,j) = min([ ...
                D(i-1,j) + 1, ...    % deletion
                D(i,j-1) + 1, ...    % insertion
                D(i-1,j-1) + cost ...% substitution
            ]);
        end
    end
    d = D(la+1, lb+1);
end

function x = local_toNum(v)
    if isnumeric(v) || islogical(v)
        x = double(v(:));
        return;
    end
    if istable(v)
        v = v{:,1};
    end
    if iscell(v)
        parts = cellfun(@(c) double(c(:)), v, 'UniformOutput', false);
        x = vertcat(parts{:});
    else
        x = str2double(string(v(:)));
    end
    x(~isfinite(x)) = 0;
end
