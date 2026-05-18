%% CHECKERBOARD P300 SPELLER — CORRECT CHARACTER-LEVEL DECODING
% Uses character presentation channels (A_1_1, B_1_2, ...)
% NOT row/column logic, NOT guessed checkerboard groups

clear; clc; close all;

%% ===================== 0) LOAD EDF =====================
fname = "A_01_SE001_CB_Train01.edf";
assert(isfile(fname), "EDF file not found.");

info = edfinfo(fname);
tt   = edfread(fname);

fs = info.NumSamples(1) / seconds(info.DataRecordDuration);
fprintf("Loaded: %s | Fs = %.3f Hz\n", fname, fs);

toVec = @(v) local_flatten_to_numeric(v);
vars  = string(tt.Properties.VariableNames);

%% ===================== 1) MARKERS =====================
stimBegin = toVec(tt.StimulusBegin);
stimType  = toVec(tt.StimulusType);
currTgt   = toVec(tt.CurrentTarget);

L = min([numel(stimBegin), numel(stimType), numel(currTgt)]);
stimBegin = stimBegin(1:L);
stimType  = stimType(1:L);
currTgt   = currTgt(1:L);

%% ===================== 2) STIMULUS ONSETS =====================
stimOn = find(diff(stimBegin) > 0) + 1;
assert(~isempty(stimOn), "No stimulus onsets detected.");

y         = stimType(stimOn) > 0;      % target vs non-target
currTgtOn = currTgt(stimOn);           % selection grouping

fprintf("Detected %d stimulus onsets\n", numel(stimOn));
fprintf("Targets: %d | Non-targets: %d\n", sum(y), sum(~y));

%% ===================== 3) EEG CHANNELS =====================
preferred = ["EEG_Pz","EEG_Cz","EEG_POz","EEG_Oz"];
chList = preferred(ismember(preferred, vars));
if isempty(chList)
    eegVars = vars(startsWith(vars,"EEG_"));
    chList = eegVars(1:min(4,numel(eegVars)));
end
fprintf("Using channels: %s\n", strjoin(chList,", "));

EEG = struct();
for ch = chList
    EEG.(ch) = toVec(tt.(ch));
end

L2 = min([L, min(structfun(@numel,EEG))]);
stimOn = stimOn(stimOn<=L2);
y = y(1:numel(stimOn));
currTgtOn = currTgtOn(1:numel(stimOn));
for ch = chList
    EEG.(ch) = EEG.(ch)(1:L2);
end

%% ===================== 4) CHARACTER PRESENTATION CHANNELS =====================
% These are channels like: A_1_1, B_1_2, ..., ENTER_8_4, etc.
charVars = vars(contains(vars, "_") & ~startsWith(vars,"EEG_"));
nChars   = numel(charVars);

fprintf("Detected %d character presentation channels\n", nChars);

% Flatten all character channels
CharMat = zeros(L2, nChars);
for i = 1:nChars
    CharMat(:,i) = toVec(tt.(charVars(i)));
end

%% ===================== 5) FILTER =====================
bp = designfilt("bandpassiir", ...
    "FilterOrder",6, ...
    "HalfPowerFrequency1",0.5, ...
    "HalfPowerFrequency2",30, ...
    "SampleRate",fs);

%% ===================== 6) EPOCHING =====================
tmin=-0.2; tmax=0.8;
preS=round(abs(tmin)*fs); postS=round(tmax*fs);
wlen=preS+postS+1;
te = (-(preS):postS)/fs;

nTr=numel(stimOn); nCh=numel(chList);
E = nan(wlen,nTr,nCh);

for c=1:nCh
    x=filtfilt(bp,EEG.(chList(c)));
    for i=1:nTr
        i1=stimOn(i)-preS; i2=stimOn(i)+postS;
        if i1>=1 && i2<=numel(x)
            seg=x(i1:i2);
            seg=seg-mean(seg(1:preS),"omitnan");
            E(:,i,c)=seg;
        end
    end
end

valid = all(squeeze(all(~isnan(E),1)),2);
E=E(:,valid,:); y=y(valid);
stimOn = stimOn(valid);
currTgtOn = currTgtOn(valid);

fprintf("Valid epochs: %d / %d\n",numel(y),nTr);

%% ===================== 7) FEATURES =====================
winEdges=[0.20 0.30;0.30 0.40;0.40 0.50;0.50 0.60];
nW=size(winEdges,1);
X=zeros(numel(y),nCh*nW);

col=1;
for c=1:nCh
    for w=1:nW
        idx=te>=winEdges(w,1)&te<=winEdges(w,2);
        X(:,col)=mean(E(idx,:,c),1,"omitnan")';
        col=col+1;
    end
end

fprintf("Feature matrix: %d trials x %d features\n",size(X));

%% ===================== 8) LDA =====================
mdl=fitcdiscr(X,y,"DiscrimType","linear","Prior","uniform");
[~,post]=predict(mdl,X);
ti=find(mdl.ClassNames==true);
p=post(:,ti);
p=min(max(p,1e-6),1-1e-6);
scores=log(p./(1-p));   % log-odds

%% ===================== 9) SELECTIONS =====================
newSel=[true;diff(currTgtOn)~=0];
selID=cumsum(newSel);
nSel=max(selID);

fprintf("Detected %d selections\n",nSel);

%% === ERP: Target vs Non-target (CB) ===
figure("Name","CB ERP: Target vs Non-target");
for c = 1:nCh
    subplot(nCh,1,c); hold on;
    plot(te, mean(E(:,y==0,c),2), 'k');
    plot(te, mean(E(:,y==1,c),2), 'r','LineWidth',1.5);
    ylabel(chList(c));
    if c==1, title("Grand-average ERP (CB)"); end
    if c==nCh, xlabel("Time (s)"); end
end
legend("Non-target","Target");

%% === ERP Difference (Target - Non-target) ===
figure("Name","CB ERP Difference (P300)");
for c = 1:nCh
    subplot(nCh,1,c);
    diffERP = mean(E(:,y==1,c),2) - mean(E(:,y==0,c),2);
    plot(te,diffERP,'b','LineWidth',1.5); grid on;
    ylabel(chList(c));
end
xlabel("Time (s)");


%% === P300 Metrics (CB) ===
p300win = te>=0.3 & te<=0.5;
p300amp = zeros(nCh,1);
p300lat = zeros(nCh,1);

for c = 1:nCh
    diffERP = mean(E(:,y==1,c),2) - mean(E(:,y==0,c),2);
    [p300amp(c),idx] = max(diffERP(p300win));
    p300lat(c) = te(find(p300win,1)+idx-1);
end

CB_P300 = table(chList',p300amp,p300lat, ...
    'VariableNames',["Channel","P300_Amplitude","P300_Latency_s"]);
disp(CB_P300);

%% === CB LDA Score Distribution ===
figure("Name","CB LDA Target-score Distribution");
histogram(scores(y==0)); hold on;
histogram(scores(y==1));
grid on;
xlabel("Log-odds score");
ylabel("Count");
legend("Non-target","Target");
title("CB LDA Target-score Distribution");

%% === CB Character Evidence Accumulation ===
figure("Name","CB Character Accumulation");
for k = 1:min(nSel,6)
    subplot(3,2,k); hold on;

    idx = selID==k;
    scores_k = scores(idx);
    onsets_k = stimOn(idx);

    acc = zeros(nChars,1);
    for i = 1:numel(onsets_k)
        acc(CharMat(onsets_k(i),:)>0) = ...
            acc(CharMat(onsets_k(i),:)>0) + scores_k(i);
    end

    scatter(1:nChars, acc, 'filled');
    title("Selection "+k);
    xlabel("Character index");
    ylabel("Accumulated log-odds");
end

%% ===================== 10) CB CHARACTER DECODING =====================
predChar = strings(nSel,1);
trueChar = strings(nSel,1);

for k=1:nSel
    idx = (selID==k);
    scores_k = scores(idx);
    y_k = y(idx);
    onsets_k = stimOn(idx);

    accScore = zeros(nChars,1);
    hitCount = zeros(nChars,1);

    for i=1:numel(onsets_k)
        t0 = onsets_k(i);
        charsShown = find(CharMat(t0,:) > 0);

        accScore(charsShown) = accScore(charsShown) + scores_k(i);
        if y_k(i)
            hitCount(charsShown) = hitCount(charsShown) + 1;
        end
    end

    [~,ip] = max(accScore);
    predChar(k) = extractBefore(charVars(ip),"_");

    if any(hitCount>0)
        [~,it] = max(hitCount);
        trueChar(k) = extractBefore(charVars(it),"_");
    end
end

%% ===================== 11) RESULTS =====================
ok = predChar == trueChar;
fprintf("\nCB symbol accuracy: %.3f (%d/%d)\n", mean(ok), sum(ok), nSel);

disp(table((1:nSel)', trueChar, predChar, ok, ...
    'VariableNames',["Sel","True","Pred","Correct"]));

fprintf("\nSpelled text:\n%s\n", strjoin(predChar,""));

%% === CB Metrics Summary ===
metrics.CB_SymbolAcc = mean(ok);
metrics.CB_MeanFlashesPerSel = mean(accumarray(selID,1));

disp(metrics);

%% ===================== HELPER =====================
function x=local_flatten_to_numeric(v)
    if istable(v), v=v{:,1}; end
    if isnumeric(v)||islogical(v)
        x=double(v(:)); return;
    end
    if iscell(v)
        parts=cellfun(@(c) double(c(:)),v,'UniformOutput',false);
        x=vertcat(parts{:}); return;
    end
    if isstring(v)||ischar(v)
        x=str2double(string(v(:))); return;
    end
    error("Unsupported EDF variable type.");
end
