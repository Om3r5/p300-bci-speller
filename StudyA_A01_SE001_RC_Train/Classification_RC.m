%% ================= RC P300 CLASSIFICATION + COMPARISON METRICS =================
clear; clc; close all;

%% -------------------- 0) LOAD EDF --------------------
fname = "A_01_SE001_RC_Train01.edf";
info = edfinfo(fname);
tt   = edfread(fname);
fs = info.NumSamples(1) / seconds(info.DataRecordDuration);

fprintf("Loaded: %s\nFs = %.3f Hz\n", fname, fs);

toVec = @(v) local_flatten_to_numeric(v);
vars  = string(tt.Properties.VariableNames);

%% -------------------- 1) MARKERS --------------------
stimBegin = toVec(tt.StimulusBegin);
stimType  = toVec(tt.StimulusType);
stimCode  = toVec(tt.StimulusCode);
currTgt   = toVec(tt.CurrentTarget);

L = min([numel(stimBegin), numel(stimType), numel(stimCode), numel(currTgt)]);
stimBegin = stimBegin(1:L);
stimType  = stimType(1:L);
stimCode  = stimCode(1:L);
currTgt   = currTgt(1:L);

%% -------------------- 2) STIMULUS ONSETS --------------------
stimOn = find(diff(stimBegin) > 0) + 1;
if isempty(stimOn)
    stimOn = find(diff(stimCode) ~= 0) + 1;
end

y = stimType(stimOn) > 0;
codeOn = stimCode(stimOn);
currTgtOn = currTgt(stimOn);

fprintf("Detected %d stimulus onsets.\n", numel(stimOn));
fprintf("Targets: %d | Non-targets: %d\n", sum(y), sum(~y));

%% -------------------- 3) EEG CHANNELS --------------------
preferred = ["EEG_Pz","EEG_Cz","EEG_POz","EEG_Oz"];
chList = preferred(ismember(preferred, vars));
if isempty(chList)
    eegVars = vars(startsWith(vars,"EEG_"));
    chList = eegVars(1:4);
end
fprintf("Using channels: %s\n", strjoin(chList,", "));

EEG = struct();
for ch = chList
    EEG.(ch) = toVec(tt.(ch));
end

%% -------------------- 4) FILTER --------------------
bp = designfilt("bandpassiir", ...
    "FilterOrder",6, ...
    "HalfPowerFrequency1",0.5, ...
    "HalfPowerFrequency2",30, ...
    "SampleRate",fs);

%% -------------------- 5) EPOCHING --------------------
tmin = -0.2; tmax = 0.8;
preS = round(abs(tmin)*fs);
postS = round(tmax*fs);
te = (-preS:postS)/fs;

nTr = numel(stimOn); nCh = numel(chList);
E = nan(numel(te),nTr,nCh);

for c = 1:nCh
    x = filtfilt(bp, EEG.(chList(c)));
    for i = 1:nTr
        idx = stimOn(i)-preS : stimOn(i)+postS;
        if idx(1)>=1 && idx(end)<=numel(x)
            seg = x(idx);
            seg = seg - mean(seg(1:preS));
            E(:,i,c) = seg;
        end
    end
end

valid = all(~isnan(E),[1 3]);
E = E(:,valid,:);
y = y(valid);
codeOn = codeOn(valid);
currTgtOn = currTgtOn(valid);

fprintf("Valid epochs kept: %d / %d\n", sum(valid), nTr);

%% -------------------- 6) FEATURES --------------------
winEdges = [0.2 0.3; 0.3 0.4; 0.4 0.5; 0.5 0.6];
X = [];

for c = 1:nCh
    for w = 1:size(winEdges,1)
        idx = te>=winEdges(w,1) & te<=winEdges(w,2);
        X = [X squeeze(mean(E(idx,:,c),1))'];
    end
end

fprintf("Feature matrix: %d trials x %d features\n", size(X,1), size(X,2));

%% -------------------- 7) LDA --------------------
mdl = fitcdiscr(X,y,"DiscrimType","linear","Prior","uniform");
[~,post] = predict(mdl,X);
p = post(:,mdl.ClassNames==true);
p = min(max(p,1e-6),1-1e-6);
s = log(p./(1-p));

%% === RC LDA Target-score Distribution ===
figure("Name","RC LDA Target-score Distribution");
histogram(s(y==0), 'Normalization','count'); hold on;
histogram(s(y==1), 'Normalization','count');
grid on;
xlabel("Log-odds score");
ylabel("Count");
legend("Non-target","Target");
title("RC LDA Target-score Distribution");

%% -------------------- 8) SELECTION GROUPING --------------------
selID = cumsum([true; diff(currTgtOn)~=0]);
nSel = max(selID);
fprintf("Detected %d selections.\n", nSel);

%% -------------------- 9) RC DECODING --------------------
maxCode = max(codeOn);
R = 9; C = 8;    % known for this dataset

predRow = nan(nSel,1);
predCol = nan(nSel,1);
trueRow = nan(nSel,1);
trueCol = nan(nSel,1);

for k = 1:nSel
    idx = selID==k;
    codes = codeOn(idx);
    scores = s(idx);
    labels = y(idx);

    % ground truth
    rT = codes(labels==1 & codes<=R);
    cT = codes(labels==1 & codes>R);
    if ~isempty(rT), trueRow(k)=mode(rT); end
    if ~isempty(cT), trueCol(k)=mode(cT)-R; end

    % prediction
    for r = 1:R
        predScore(r) = mean(scores(codes==r),'omitnan');
    end
    for c = 1:C
        predScoreC(c) = mean(scores(codes==c+R),'omitnan');
    end

    [~,predRow(k)] = max(predScore);
    [~,predCol(k)] = max(predScoreC);
end

okRow = predRow==trueRow;
okCol = predCol==trueCol;
okRC  = okRow & okCol;

%% ==================== COMPARISON PLOTS ====================

%% ERP: Target vs Non-target
figure("Name","Grand-average ERP");
for c = 1:nCh
    subplot(nCh,1,c); hold on;
    plot(te, mean(E(:,y==0,c),2),'k');
    plot(te, mean(E(:,y==1,c),2),'r','LineWidth',1.5);
    ylabel(chList(c));
    if c==1, title("ERP: Target vs Non-target"); end
    if c==nCh, xlabel("Time (s)"); end
end
legend("Non-target","Target");

%% ERP Difference
figure("Name","ERP Difference");
for c = 1:nCh
    subplot(nCh,1,c);
    diffERP = mean(E(:,y==1,c),2)-mean(E(:,y==0,c),2);
    plot(te,diffERP,'b','LineWidth',1.5); grid on;
    ylabel(chList(c));
end
xlabel("Time (s)");

%% Per-selection score scatter
figure("Name","RC Score Accumulation");
for k = 1:min(nSel,6)
    subplot(3,2,k); hold on;
    idx = selID==k;
    scatter(codeOn(idx),s(idx),'filled');
    xline(R+0.5,'--k');
    title("Selection "+k);
    xlabel("StimulusCode"); ylabel("Log-odds");
end

%% ==================== METRICS ====================
metrics.RC_RowAcc = mean(okRow,"omitnan");
metrics.RC_ColAcc = mean(okCol,"omitnan");
metrics.RC_RCAcc  = mean(okRC,"omitnan");
metrics.MeanFlashesPerSel = mean(accumarray(selID,1));

disp(metrics);

%% ======================================================================
function x = local_flatten_to_numeric(v)
    if istable(v), v=v{:,1}; end
    if isnumeric(v)||islogical(v)
        x=double(v(:)); return
    end
    if iscell(v)
        x=vertcat(v{:}); x=double(x(:)); return
    end
    if isdatetime(v)
        x=seconds(v-v(1)); return
    end
    error("Unsupported EDF type");
end
