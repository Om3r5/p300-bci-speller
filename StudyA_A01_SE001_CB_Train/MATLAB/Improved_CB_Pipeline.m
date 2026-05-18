%% ===============================================================
% COMPLETE PIPELINE – CHECKERBOARD P300 (CB) GENERALISATION
% - Multi-session pooled training
% - LOSO cross-session evaluation
% - Top-K decoding (K=5)
% - Fully cleaned EEG + CharMat (no NaN/Inf errors)
% - Symbol-aligned decoding
%
% Run: Complete_Pipeline_Testing_CB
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
featWin = [0.20 0.30;0.30 0.40;0.40 0.50;0.50 0.60];
nXdawnCompGrid = [1 2 3];

%% ============================================================
% 1) EXTRACT ALL SESSIONS (POOLED TRAINING SET)
%% ============================================================

disp("=== EXTRACTING ALL CB SESSIONS ===");

Xall = []; 
yall = [];
metaAll = [];
allCharVars = [];
allSessions = cell(numel(files),1);

for f = 1:numel(files)
    fprintf("\n--- Loading %s ---\n", files(f));

    [X, y, meta, charVars] = extractCB_OneFile(files(f), useEEG, featWin);

    Xall   = [Xall;   X];
    yall   = [yall;   y];
    metaAll = cat(1, metaAll, meta);
    allCharVars = charVars;   % same for all files
    allSessions{f} = struct("X",X,"y",y,"meta",meta,"charVars",charVars,"file",files(f));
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

policyCfgs = [ ...
    struct("name","max1","mode","max1","top5Floor",0.90,"alpha",0.80,"lambda",0.50,"minWeight",0.20,"prepMode","legacy_only"), ...
    struct("name","max1_robust","mode","max1_robust","top5Floor",0.90,"alpha",0.80,"lambda",0.50,"minWeight",0.20,"prepMode","legacy_only"), ...
    struct("name","top5_floor","mode","top5_floor","top5Floor",0.90,"alpha",0.80,"lambda",0.50,"minWeight",0.20,"prepMode","extended"), ...
    struct("name","balanced","mode","balanced","top5Floor",0.90,"alpha",0.80,"lambda",0.50,"minWeight",0.20,"prepMode","extended"), ...
    struct("name","dual_head_floor","mode","dual_head_floor","top5Floor",0.90,"alpha",0.80,"lambda",0.50,"minWeight",0.20,"prepMode","extended") ...
];

summary = table(strings(numel(policyCfgs),1), zeros(numel(policyCfgs),1), zeros(numel(policyCfgs),1), ...
    'VariableNames', {'Policy','Mean_1Best','Mean_Top5'});

for pIdx = 1:numel(policyCfgs)
    pcfg = policyCfgs(pIdx);
    fprintf("\n=== POLICY: %s ===\n", upper(char(pcfg.name)));

    results = table(files, zeros(numel(files),1), zeros(numel(files),1), ...
        'VariableNames', {'Session','Acc_1Best','Acc_Top5'});

    for f = 1:numel(files)

        holdout = files(f);
        trainIdx = setdiff(1:numel(files), f);

        trainSess = allSessions(trainIdx);
        testSess = allSessions{f};
        metaTest = testSess.meta;
        charVars = testSess.charVars;

        if string(pcfg.mode) == "dual_head_floor"
            pcfgTop = pcfg; pcfgTop.mode = "top5_floor"; pcfgTop.prepMode = "extended";
            pcfgOne = pcfg; pcfgOne.mode = "max1"; pcfgOne.prepMode = "legacy_only";

            [mTop, gTop, cTop, dTop, pTop, innerTop] = ...
                select_mode_inner_loso(trainSess, nXdawnCompGrid, featWin, K, pcfgTop);
            [mOne, gOne, cOne, dOne, pOne, innerOne] = ...
                select_mode_inner_loso(trainSess, nXdawnCompGrid, featWin, K, pcfgOne);

            cfgTop = struct("mode",mTop,"gamma",gTop,"comp",cTop,"dec",dTop,"prep",pTop);
            cfgOne = struct("mode",mOne,"gamma",gOne,"comp",cOne,"dec",dOne,"prep",pOne);

            scoresTop = score_fold(trainSess, testSess, featWin, cfgTop);
            scoresOne = score_fold(trainSess, testSess, featWin, cfgOne);

            [acc1, accTop] = decodeCB_TopK_dual(metaTest, scoresTop, dTop, scoresOne, dOne, charVars, K);

            fprintf("Hold-out %s → 1-best = %.3f | Top-%d = %.3f | TOP[mode=%s,nComp=%d,g=%.2f,dec=%s,prep=%s,inner(1=%.3f,5=%.3f)] | ONE[mode=%s,nComp=%d,g=%.2f,dec=%s,prep=%s,inner(1=%.3f,5=%.3f)]\n", ...
                holdout, acc1, K, accTop, ...
                char(mTop), cTop, gTop, char(dTop.name), char(pTop.name), innerTop.mean1, innerTop.mean5, ...
                char(mOne), cOne, gOne, char(dOne.name), char(pOne.name), innerOne.mean1, innerOne.mean5);
        else
            [bestMode, bestGamma, bestComp, bestDecodeCfg, bestPrepCfg, bestInner] = ...
                select_mode_inner_loso(trainSess, nXdawnCompGrid, featWin, K, pcfg);

            cfg = struct("mode",bestMode,"gamma",bestGamma,"comp",bestComp,"dec",bestDecodeCfg,"prep",bestPrepCfg);
            scores = score_fold(trainSess, testSess, featWin, cfg);
            [acc1, accTop] = decodeCB_TopK(metaTest, scores, charVars, K, bestDecodeCfg);

            fprintf("Hold-out %s → 1-best = %.3f | Top-%d = %.3f | mode=%s | nComp=%d | gamma=%.2f | dec=%s | prep=%s | inner(1=%.3f,5=%.3f)\n", ...
                holdout, acc1, K, accTop, char(bestMode), bestComp, bestGamma, ...
                char(bestDecodeCfg.name), char(bestPrepCfg.name), bestInner.mean1, bestInner.mean5);
        end

        results.Acc_1Best(f) = acc1;
        results.Acc_Top5(f)  = accTop;
    end

    mean1 = mean(results.Acc_1Best);
    mean5 = mean(results.Acc_Top5);
    summary.Policy(pIdx) = pcfg.name;
    summary.Mean_1Best(pIdx) = mean1;
    summary.Mean_Top5(pIdx) = mean5;

    fprintf("\nPOLICY %s → MEAN 1-best accuracy = %.3f | MEAN Top-%d accuracy = %.3f\n", ...
        upper(char(pcfg.name)), mean1, K, mean5);
    disp(results);
end

disp(" ");
disp("=== POLICY SUMMARY ===");
disp(summary);

%% ============================================================
% === FUNCTIONS BELOW =========================================
%% ============================================================

function [X, y, meta, charVars] = extractCB_OneFile(fname, useEEG, featWin)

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
    meta.E = E;
    meta.te = te;

end


%% ============================================================
% DECODING FUNCTION – 1-BEST + TOP-K
%% ============================================================

function [acc1Best, accTopK] = decodeCB_TopK(meta, scores, charVars, K, decodeCfg)

    if nargin < 5 || isempty(decodeCfg)
        decodeCfg = struct("name","raw","zscore",false,"flashNorm",false, ...
            "top1Aux","none","beta",0.0,"auxFlashNorm",false, ...
            "top1ByHits",false,"hitWeight",0.0);
    end
    if ~isfield(decodeCfg, "top1Aux"), decodeCfg.top1Aux = "none"; end
    if ~isfield(decodeCfg, "beta"), decodeCfg.beta = 0.0; end
    if ~isfield(decodeCfg, "auxFlashNorm"), decodeCfg.auxFlashNorm = false; end
    if ~isfield(decodeCfg, "top1ByHits"), decodeCfg.top1ByHits = false; end
    if ~isfield(decodeCfg, "hitWeight"), decodeCfg.hitWeight = 0.0; end
    if ~isfield(decodeCfg, "zscore"), decodeCfg.zscore = false; end
    if ~isfield(decodeCfg, "flashNorm"), decodeCfg.flashNorm = false; end
    if ~isfield(decodeCfg, "name"), decodeCfg.name = "raw"; end

    if K > numel(charVars)
        K = numel(charVars);
    end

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

        scrRaw = scores(idx);
        scr = transform_scores(scrRaw, decodeCfg.zscore);
        ons = stimOn(idx);

        acc = zeros(size(CharMat,2),1);
        shownCount = zeros(size(CharMat,2),1);
        hits = zeros(size(CharMat,2),1);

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

        [~,ord] = sort(acc,'descend');
        topOrd = ord(1:K);

        % Optional rerank of top-5 using auxiliary evidence to improve 1-best
        if isfield(decodeCfg, "top1Aux") && decodeCfg.top1Aux ~= "none"
            auxZ = strcmp(string(decodeCfg.top1Aux), "z");
            scrAux = transform_scores(scrRaw, auxZ);
            accAux = zeros(size(CharMat,2),1);
            auxCount = zeros(size(CharMat,2),1);
            for i=1:numel(ons)
                shown = find(CharMat(ons(i),:) > 0);
                accAux(shown) = accAux(shown) + scrAux(i);
                auxCount(shown) = auxCount(shown) + 1;
            end
            if isfield(decodeCfg, "auxFlashNorm") && decodeCfg.auxFlashNorm
                accAux = accAux ./ max(auxCount,1);
            end

            b = decodeCfg.beta;
            baseCand = normalize_vec(acc(topOrd));
            auxCand = normalize_vec(accAux(topOrd));
            mix = (1-b).*baseCand + b.*auxCand;
            [~, ib] = max(mix);
            pred1(s) = extractBefore(charVars(topOrd(ib)),"_");
        else
            pred1(s) = extractBefore(charVars(topOrd(1)),"_");
        end

        % Optional final top-1 rerank using hit evidence (Top-K list unchanged)
        if decodeCfg.top1ByHits
            baseCand = normalize_vec(acc(topOrd));
            hitCand = normalize_vec(hits(topOrd));
            mixHit = baseCand + decodeCfg.hitWeight * hitCand;
            [~, ih] = max(mixHit);
            pred1(s) = extractBefore(charVars(topOrd(ih)),"_");
        end

        topKchars = strings(1,K);
        for k=1:K
            topKchars(k) = extractBefore(charVars(topOrd(k)),"_");
        end
        predTop(s,:) = topKchars;

        [~,it] = max(hits);
        trueC(s) = extractBefore(charVars(it),"_");
    end

    acc1Best = mean(pred1 == trueC);
    accTopK = mean(any(predTop == trueC,2));
end

function s = transform_scores(scr, doZ)
    if doZ
        s = (scr - mean(scr)) ./ max(std(scr), 1e-8);
    else
        s = scr;
    end
end

function v = normalize_vec(x)
    x = x(:);
    mu = mean(x);
    sd = std(x);
    if sd < 1e-8
        v = x - mu;
    else
        v = (x - mu) ./ sd;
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

function g = tune_gamma_cv(X, y)
    grid = [0.00 0.02 0.05 0.10];
    if numel(y) < 400
        g = 0.10;
        return;
    end
    cv = cvpartition(y, 'KFold', 4);
    best = -inf;
    g = 0.10;
    for i = 1:numel(grid)
        b = zeros(cv.NumTestSets,1);
        for f = 1:cv.NumTestSets
            tr = training(cv,f);
            te = test(cv,f);
            mdl = fitcdiscr(X(tr,:), y(tr), ...
                "DiscrimType","linear", ...
                "Prior","uniform", ...
                "Gamma", grid(i));
            yhat = predict(mdl, X(te,:));
            b(f) = balanced_acc(y(te), yhat);
        end
        mb = mean(b);
        if mb > best
            best = mb;
            g = grid(i);
        end
    end
end

function b = balanced_acc(y, yhat)
    tp = sum(yhat==1 & y==1);
    fn = sum(yhat==0 & y==1);
    tn = sum(yhat==0 & y==0);
    fp = sum(yhat==1 & y==0);
    tpr = tp / max(tp+fn,1);
    tnr = tn / max(tn+fp,1);
    b = 0.5*(tpr+tnr);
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
        % Keep dims [1 x trials x comps] to avoid squeeze bugs when comps=1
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

function scores = score_fold(trainSess, testSess, featWin, cfg)
    [Xtrain, ytrain, W] = build_training_matrix(trainSess, cfg.mode, cfg.comp, featWin, cfg.prep.sessionNorm);
    Xtest = build_test_matrix(testSess, cfg.mode, W, featWin, cfg.prep.sessionNorm);

    if cfg.prep.globalScale
        [Xtrain, mu, sig] = zscore_fit(Xtrain);
        Xtest = zscore_apply(Xtest, mu, sig);
    end

    mdl = fitcdiscr(Xtrain, ytrain, ...
        "DiscrimType","linear", ...
        "Prior","uniform", ...
        "Gamma", cfg.gamma);

    scores = compute_logodds(mdl, Xtest);
    if cfg.prep.scoreCal
        cal = fit_score_calibration(compute_logodds(mdl, Xtrain), ytrain);
        scores = apply_score_calibration(scores, cal);
    end
end

function [acc1Best, accTopK] = decodeCB_TopK_dual(meta, scoresTop, cfgTop, scoresOne, cfgOne, charVars, K)

    % === Extract evidence from both heads ===
    [accA, hitsA] = selection_evidence(meta, scoresTop, cfgTop);
    [accB, hitsB] = selection_evidence(meta, scoresOne, cfgOne);

    nSel  = size(accA,1);
    nChar = size(accA,2);
    Kuse  = min(K, nChar);

    pred1   = strings(nSel,1);
    trueC   = strings(nSel,1);
    predTop = strings(nSel,Kuse);

    % === Fusion weights (start here, tune later) ===
    wA = 0.45;   % TOP head weight
    wB = 0.45;   % ONE head weight
    wH = 0.10;   % hit consistency weight

    for s = 1:nSel

        % Normalize per selection (important)
        a = normalize_vec(accA(s,:));
        b = normalize_vec(accB(s,:));
        h = normalize_vec(hitsB(s,:));

        % === GLOBAL FUSION (no restriction) ===
        fused = wA*a + wB*b + wH*h;

        % === Sort fused evidence ===
        [~, ord] = sort(fused, 'descend');
        topOrd = ord(1:Kuse);

        % === Predictions ===
        pred1(s) = extractBefore(charVars(topOrd(1)), "_");
        predTop(s,:) = extractBefore(charVars(topOrd), "_");

        % === Ground truth ===
        [~, it] = max(hitsA(s,:));
        trueC(s) = extractBefore(charVars(it), "_");
    end

    acc1Best = mean(pred1 == trueC);
    accTopK  = mean(any(predTop == trueC,2));
end

function [accMat, hitMat] = selection_evidence(meta, scores, decodeCfg)

    CharMat = meta.CharMat;
    stimOn = meta.stimOn;
    currTgtOn = meta.currTgtOn;

    newSel = [true; diff(currTgtOn)~=0];
    selID = cumsum(newSel);
    nSel = max(selID);
    nChar = size(CharMat,2);

    accMat = zeros(nSel,nChar);
    hitMat = zeros(nSel,nChar);

    for s = 1:nSel

        idx = selID==s;
        scrRaw = scores(idx);

        % Apply optional z-score
        if isfield(decodeCfg,"zscore") && decodeCfg.zscore
            scr = (scrRaw - mean(scrRaw)) ./ max(std(scrRaw),1e-8);
        else
            scr = scrRaw;
        end

        ons = stimOn(idx);

        acc = zeros(nChar,1);
        hits = zeros(nChar,1);
        shownCount = zeros(nChar,1);

        for i = 1:numel(ons)
            shown = find(CharMat(ons(i),:) > 0);

            acc(shown) = acc(shown) + scr(i);
            shownCount(shown) = shownCount(shown) + 1;

            if scr(i) > 0
                hits(shown) = hits(shown) + 1;
            end
        end

        if isfield(decodeCfg,"flashNorm") && decodeCfg.flashNorm
            acc = acc ./ max(shownCount,1);
        end

        accMat(s,:) = acc;
        hitMat(s,:) = hits;
    end
end


function [bestMode, bestGamma, bestComp, bestDecodeCfg, bestPrepCfg, bestInner] = ...
    select_mode_inner_loso(trainSess, nXdawnCompGrid, featWin, K, policyCfg)
    modes = ["raw","raw_xdawn"];
    gammaGrid = [0.00 0.02 0.05 0.10];
    decodeCfgs = [ ...
        struct("name","raw","zscore",false,"flashNorm",false,"top1Aux","none","beta",0.0,"auxFlashNorm",false,"top1ByHits",false,"hitWeight",0.0), ...
        struct("name","z","zscore",true,"flashNorm",false,"top1Aux","none","beta",0.0,"auxFlashNorm",false,"top1ByHits",false,"hitWeight",0.0), ...
        struct("name","z_flash","zscore",true,"flashNorm",true,"top1Aux","none","beta",0.0,"auxFlashNorm",false,"top1ByHits",false,"hitWeight",0.0), ...
        struct("name","z_top5_raw_top1_b035","zscore",true,"flashNorm",false,"top1Aux","raw","beta",0.35,"auxFlashNorm",false,"top1ByHits",false,"hitWeight",0.0), ...
        struct("name","z_top5_raw_top1_b055","zscore",true,"flashNorm",false,"top1Aux","raw","beta",0.55,"auxFlashNorm",false,"top1ByHits",false,"hitWeight",0.0), ...
        struct("name","zflash_top5_raw_top1_b035","zscore",true,"flashNorm",true,"top1Aux","raw","beta",0.35,"auxFlashNorm",false,"top1ByHits",false,"hitWeight",0.0), ...
        struct("name","raw_top1_hits_b05","zscore",false,"flashNorm",false,"top1Aux","none","beta",0.0,"auxFlashNorm",false,"top1ByHits",true,"hitWeight",0.5), ...
        struct("name","raw_top1_hits_b10","zscore",false,"flashNorm",false,"top1Aux","none","beta",0.0,"auxFlashNorm",false,"top1ByHits",true,"hitWeight",1.0), ...
        struct("name","z_top1_hits_b05","zscore",true,"flashNorm",false,"top1Aux","none","beta",0.0,"auxFlashNorm",false,"top1ByHits",true,"hitWeight",0.5) ...
    ];
    prepCfgsAll = [ ...
        struct("name","legacy","sessionNorm",false,"globalScale",false,"scoreCal",false), ...
        struct("name","scaled","sessionNorm",false,"globalScale",true,"scoreCal",false), ...
        struct("name","scaled_cal","sessionNorm",false,"globalScale",true,"scoreCal",true), ...
        struct("name","sessnorm_scaled_cal","sessionNorm",true,"globalScale",true,"scoreCal",true) ...
    ];
    switch string(policyCfg.prepMode)
        case "legacy_only"
            prepCfgs = prepCfgsAll(1);
        case "extended"
            prepCfgs = prepCfgsAll;
        otherwise
            prepCfgs = prepCfgsAll(1:2);
    end

    bestScore = -inf;
    bestFeasible = false;
    bestMode = "raw";
    bestGamma = 0.00;
    bestComp = 1;
    bestDecodeCfg = decodeCfgs(1);
    bestPrepCfg = prepCfgs(1);
    bestInner = struct("mean1",0.0,"mean5",0.0,"std1",1.0,"min1",0.0);

    nS = numel(trainSess);
    for mi = 1:numel(modes)
        mode = modes(mi);
        if strcmp(mode, "raw")
            compList = 1;
        else
            compList = nXdawnCompGrid;
        end
        for ci = 1:numel(compList)
            nComp = compList(ci);
        for gi = 1:numel(gammaGrid)
            g = gammaGrid(gi);
            for di = 1:numel(decodeCfgs)
                for pi = 1:numel(prepCfgs)
                    acc1Fold = zeros(nS,1);
                    acc5Fold = zeros(nS,1);
                    decCfg = decodeCfgs(di);
                    prep = prepCfgs(pi);

                    for h = 1:nS
                        idxTr = setdiff(1:nS, h);
                        [Xtr, ytr, W] = build_training_matrix(trainSess(idxTr), mode, nComp, featWin, prep.sessionNorm);
                        Xva = build_test_matrix(trainSess{h}, mode, W, featWin, prep.sessionNorm);

                        if prep.globalScale
                            [Xtr, mu, sig] = zscore_fit(Xtr);
                            Xva = zscore_apply(Xva, mu, sig);
                        end

                        mdl = fitcdiscr(Xtr, ytr, ...
                            "DiscrimType","linear", ...
                            "Prior","uniform", ...
                            "Gamma", g);

                        scores = compute_logodds(mdl, Xva);
                        if prep.scoreCal
                            cal = fit_score_calibration(compute_logodds(mdl, Xtr), ytr);
                            scores = apply_score_calibration(scores, cal);
                        end

                        [acc1, acc5] = decodeCB_TopK(trainSess{h}.meta, scores, trainSess{h}.charVars, K, decCfg);
                        acc1Fold(h) = acc1;
                        acc5Fold(h) = acc5;
                    end

                    [score, feasible, stats] = policy_score(acc1Fold, acc5Fold, policyCfg);

                    if feasible
                        if ~bestFeasible || score > bestScore
                            bestScore = score;
                            bestFeasible = true;
                            bestMode = mode;
                            bestGamma = g;
                            bestComp = nComp;
                            bestDecodeCfg = decCfg;
                            bestPrepCfg = prep;
                            bestInner = stats;
                        end
                    elseif ~bestFeasible && score > bestScore
                        % fallback only if no feasible candidate exists
                        bestScore = score;
                        bestMode = mode;
                        bestGamma = g;
                        bestComp = nComp;
                        bestDecodeCfg = decCfg;
                        bestPrepCfg = prep;
                        bestInner = stats;
                    end
                end
            end
        end
        end
    end
end

function [score, feasible, stats] = policy_score(acc1Fold, acc5Fold, policyCfg)
    mean1 = mean(acc1Fold);
    mean5 = mean(acc5Fold);
    std1 = std(acc1Fold);
    min1 = min(acc1Fold);
    stats = struct("mean1",mean1,"mean5",mean5,"std1",std1,"min1",min1);
    feasible = true;
    switch string(policyCfg.mode)
        case "max1"
            score = mean1;
        case "max1_robust"
            score = mean1 - policyCfg.lambda * std1 + policyCfg.minWeight * min1;
        case "balanced"
            score = policyCfg.alpha * mean1 + (1 - policyCfg.alpha) * mean5;
        case "top5_floor"
            feasible = mean5 >= policyCfg.top5Floor;
            if feasible
                score = mean1 + 1e-3 * mean5;
            else
                % fallback ranking: prefer higher Top-5, then 1-best
                score = mean5 + 1e-3 * mean1;
            end
        otherwise
            score = mean1;
    end
end

function [X, y, W] = build_training_matrix(sessCell, mode, nXdawnComp, featWin, doSessionNorm)
    X = [];
    y = [];
    E = [];
    for i = 1:numel(sessCell)
        s = sessCell{i};
        y = [y; s.y];
        E = cat(2, E, s.meta.E);
    end

    W = [];
    if strcmp(mode, "raw_xdawn")
        W = xdawn_fit(E, y, nXdawnComp);
    end

    for i = 1:numel(sessCell)
        s = sessCell{i};
        Xi = s.X;
        if strcmp(mode, "raw_xdawn")
            Xxd = extract_xdawn_features(s.meta.E, W, s.meta.te, featWin);
            Xi = [Xi, Xxd];
        end
        if doSessionNorm
            Xi = session_normalize(Xi);
        end
        X = [X; Xi];
    end
end

function X = build_test_matrix(sess, mode, W, featWin, doSessionNorm)
    X = sess.X;
    if strcmp(mode, "raw_xdawn")
        Xxd = extract_xdawn_features(sess.meta.E, W, sess.meta.te, featWin);
        X = [X, Xxd];
    end
    if doSessionNorm
        X = session_normalize(X);
    end
end

function Xn = session_normalize(X)
    m = mean(X,1);
    s = std(X,0,1);
    s(s < 1e-8) = 1;
    Xn = (X - m) ./ s;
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
