%% bigP3BCI P300 Baseline Visualisation (Single EDF) - FULLY COMMENTED
% This script:
% 1) Loads an EDF file containing EEG + stimulus marker channels
% 2) Flattens EDF channels into continuous numeric vectors (EDF sometimes stores chunks/cells)
% 3) Detects stimulus onsets (when each flash happens)
% 4) Epochs EEG around each stimulus (extracts short windows around each flash)
% 5) Averages epochs to create ERPs (Target vs Non-target)
% 6) Computes a difference waveform and detects a P300 peak in a valid latency window

clear; clc; close all;                     % Reset workspace, command window, and close figures

fname = "A_01_SE001_CB_Train01.edf";        % EDF filename (must be in Current Folder or provide full path)

if ~isfile(fname)                          % Check that file exists before trying to read it
    error("Can't find %s. Put it in the MATLAB Current Folder or set full path.", fname);
end

info = edfinfo(fname);                     % Read EDF header metadata (channel labels, record duration, samples, etc.)
tt   = edfread(fname);                     % Read EDF data into a timetable/table-like object

fs = info.NumSamples(1) / seconds(info.DataRecordDuration); % Estimate sampling rate from EDF header
fprintf("Loaded: %s\nFs = %.3f Hz\n", fname, fs);            % Print file name and sampling rate

% ---- Helper function handle: converts EDF channel variable into a numeric vector ----
toVec = @(v) local_flatten_to_numeric(v);  % Anonymous function that calls the local helper at the bottom

% ---- Flatten marker channels (important: EDF variables can be stored as cell chunks) ----
stimBegin = toVec(tt.StimulusBegin);       % 0/1 pulse: stimulus onset marker
stimType  = toVec(tt.StimulusType);        % 0/1 label: target (1) vs non-target (0)
stimCode  = toVec(tt.StimulusCode);        % integer code identifying which row/column was flashed

% ---- Print lengths to confirm flattening worked ----
fprintf("\nLengths after flattening:\n");  % Header text
fprintf("StimulusBegin: %d\n", numel(stimBegin)); % Length of StimulusBegin vector
fprintf("StimulusType : %d\n", numel(stimType));  % Length of StimulusType vector
fprintf("StimulusCode : %d\n", numel(stimCode));  % Length of StimulusCode vector

% ---- Ensure all marker vectors are the same length ----
L = min([numel(stimBegin), numel(stimType), numel(stimCode)]); % Use shortest length to avoid indexing past end
stimBegin = stimBegin(1:L);                                    % Trim to L
stimType  = stimType(1:L);                                     % Trim to L
stimCode  = stimCode(1:L);                                     % Trim to L

% ---- Print unique values (sanity check marker encoding) ----
segN = min(50000, L);                  % Limit preview to first 50k samples (or shorter if file is small)
fprintf("\nUnique StimulusBegin values (first %d samples):\n", segN);
disp(unique(stimBegin(1:segN)));       % Typically [0 1]

fprintf("Unique StimulusType values (first %d samples):\n", segN);
disp(unique(stimType(1:segN)));        % Typically [0 1] (or sometimes [0 2])

fprintf("Unique StimulusCode values (first %d samples):\n", segN);
disp(unique(stimCode(1:segN)));        % Typically codes like 0..17 for row/column flashes

% ---- Plot first 10 seconds of markers (visual confirmation) ----
Nprev = min(round(10*fs), L);          % Number of samples in first 10 seconds (or less if signal shorter)
tprev = (0:Nprev-1)/fs;               % Time axis (seconds) for preview plot

figure("Name","Marker Preview (First 10s)");        % Create new figure for markers
subplot(3,1,1); plot(tprev, stimBegin(1:Nprev));    % Plot StimulusBegin
grid on; ylabel("StimBegin");                       % Add grid + y label
title("StimulusBegin (pulse at each flash)");       % Title for panel 1

subplot(3,1,2); plot(tprev, stimType(1:Nprev));     % Plot StimulusType
grid on; ylabel("StimType");                        % Add grid + y label
title("StimulusType (target vs non-target label)"); % Title for panel 2

subplot(3,1,3); plot(tprev, stimCode(1:Nprev));     % Plot StimulusCode
grid on; ylabel("StimCode"); xlabel("Time (s)");    % Add grid + labels
title("StimulusCode (which row/column flashed)");   % Title for panel 3

%% ---- Detect stimulus onsets ----
% Primary strategy: rising edges in StimulusBegin (0 -> 1)
stimOn = find(diff(stimBegin) > 0) + 1;     % diff>0 finds 0->1 transitions; +1 shifts back to onset index

% Fallback strategy: if StimulusBegin is not pulsing, use changes in StimulusCode
if isempty(stimOn)                          % If no onsets found using StimulusBegin
    fprintf("\nNo rising edges in StimulusBegin. Falling back to StimulusCode changes...\n");
    stimOn = find(diff(stimCode) ~= 0) + 1; % Stimulus changes often show as step changes in StimulusCode
end

fprintf("Detected %d stimulus onsets.\n", numel(stimOn)); % Print number of detected flashes
if isempty(stimOn)                                        % If still nothing found
    error("No stimulus onsets detected from StimulusBegin or StimulusCode changes."); % Stop execution
end

% Label each onset as target (1) or non-target (0)
isTarget = stimType(stimOn) > 0;            % Treat any positive value as target

fprintf("Targets: %d | Non-targets: %d | Target ratio: %.4f\n", ...
    sum(isTarget), sum(~isTarget), mean(isTarget));       % Print counts + target probability

%% ---- Choose EEG channels for ERP plots ----
preferred = ["EEG_Pz","EEG_Cz","EEG_POz","EEG_Oz"];        % Channels where P300 is often visible (midline/parietal)
vars = string(tt.Properties.VariableNames);               % Convert timetable variable names to string array
chList = preferred(ismember(preferred, vars));            % Keep only preferred channels that exist in this file

if isempty(chList)                                        % If preferred channels are missing
    eegVars = vars(startsWith(vars,"EEG_"));              % Find all EEG channels by name pattern
    chList = eegVars(1:min(4,numel(eegVars)));            % Use first 4 EEG channels as fallback
    warning("Preferred channels not found; using: %s", strjoin(chList,", "));
else
    fprintf("Using channels: %s\n", strjoin(chList,", "));% Print selected channels
end

% ---- Flatten EEG channels too (EDF may store them as cell chunks) ----
EEG = struct();                                           % Create a struct to store EEG vectors by channel name
for ch = chList                                           % Loop through each chosen channel
    EEG.(ch) = toVec(tt.(ch));                            % Flatten that channel and store as a numeric vector
end

% ---- Ensure EEG and markers are the same length ----
L2 = min([L, min(structfun(@numel, EEG))]);               % Find shortest length across markers and EEG channels
stimOn = stimOn(stimOn <= L2);                            % Remove any onsets that would exceed EEG length
isTarget = isTarget(1:numel(stimOn));                     % Keep target labels aligned with remaining onsets

for ch = chList                                           % For each EEG channel
    EEG.(ch) = EEG.(ch)(1:L2);                            % Trim EEG vector to L2
end

%% ---- Optional bandpass filter (common for P300) ----
useFilter = true;                                         % Turn filtering on/off
if useFilter
    bp = designfilt("bandpassiir", ...                    % Create an IIR bandpass filter object
        "FilterOrder", 6, ...                             % Filter order (controls steepness)
        "HalfPowerFrequency1", 0.5, ...                   % Lower cutoff frequency (Hz)
        "HalfPowerFrequency2", 30, ...                    % Upper cutoff frequency (Hz)
        "SampleRate", fs);                                % Sampling rate (Hz)
end

%% ---- Epoching settings ----
tmin = -0.2;                                              % Start of epoch relative to stimulus (seconds)
tmax = 0.8;                                               % End of epoch relative to stimulus (seconds)
preS  = round(abs(tmin)*fs);                              % Number of pre-stimulus samples
postS = round(tmax*fs);                                   % Number of post-stimulus samples
wlen  = preS + postS + 1;                                 % Total epoch length in samples
te = (-(preS):postS) / fs;                                % Time axis for epoch (seconds)

epochs = struct();                                        % Struct to store epoch matrices per channel

%% ---- Extract epochs for each channel ----
for ch = chList                                           % Loop over channels
    x = EEG.(ch);                                         % Get continuous EEG vector for this channel

    if useFilter
        x = filtfilt(bp, x);                              % Zero-phase filtering (no phase shift)
    end

    E = nan(wlen, numel(stimOn));                         % Preallocate epoch matrix: [time x trials]

    for i = 1:numel(stimOn)                               % Loop over each stimulus onset
        s0 = stimOn(i);                                   % Sample index of stimulus onset
        i1 = s0 - preS;                                   % Start sample of epoch
        i2 = s0 + postS;                                  % End sample of epoch

        if i1 >= 1 && i2 <= numel(x)                      % Check epoch window stays within signal bounds
            seg = x(i1:i2);                               % Extract epoch segment
            seg = seg - mean(seg(1:preS), "omitnan");     % Baseline correct using pre-stimulus mean
            E(:,i) = seg;                                 % Store epoch
        end
    end

    epochs.(ch) = E;                                      % Save epoch matrix for this channel
    fprintf("Channel %-8s | Valid epochs: %d / %d\n", ...
        ch, sum(all(~isnan(E),1)), size(E,2));            % Print how many epochs are valid
end

%% ---- Plot ERPs: Target vs Non-target ----
for ch = chList                                           % For each channel
    E = epochs.(ch);                                      % Epoch matrix for this channel

    erpT = mean(E(:, isTarget), 2, "omitnan");            % Average across target trials (columns)
    erpN = mean(E(:,~isTarget), 2, "omitnan");            % Average across non-target trials (columns)

    figure("Name","ERP " + ch);                           % Create figure per channel
    plot(te, erpN, "LineWidth", 1.2); hold on;            % Plot non-target ERP
    plot(te, erpT, "LineWidth", 1.2);                     % Plot target ERP
    xline(0, "--"); grid on;                              % Vertical line at stimulus onset + grid
    xlabel("Time (s)"); ylabel("Amplitude (baseline-corrected)");
    legend("Non-target","Target","Location","best");      % Label curves
    title("Checkerboard Paradigm Target vs Non-target ERP @ " + ch);            % Title
    xlim([0 0.8])
end

%% ---- P300 peak detection (difference waveform) ----
% Choose EEG_Pz if available (P300 often strongest there)
if ismember("EEG_Pz", chList)
    chPeak = "EEG_Pz";
else
    chPeak = chList(1);
end

E = epochs.(chPeak);                                      % Epochs at chosen peak channel
erpT = mean(E(:, isTarget), 2, "omitnan");                % Target ERP
erpN = mean(E(:,~isTarget), 2, "omitnan");                % Non-target ERP
diffERP = erpT - erpN;                                    % Difference waveform (isolates target-specific response)

win = te >= 0.25 & te <= 0.60;                            % Time window (s) where P300 is expected
[pk, idxLocal] = max(diffERP(win));                       % Find maximum in that window
idx = find(win,1,"first") + idxLocal - 1;                 % Convert local index to full index

p300_time = te(idx);                                      % P300 latency (seconds)
p300_amp  = diffERP(idx);                                 % P300 amplitude (in your EEG units)

figure("Name","P300 Peak Detection (" + chPeak + ")");    % Plot difference waveform
plot(te, diffERP, "LineWidth", 1.2); hold on;             % Plot target - non-target
plot(p300_time, p300_amp, "o", "MarkerSize", 8, "LineWidth", 1.5); % Mark detected peak
xline(0, "--"); grid on;
xlabel("Time (s)"); ylabel("Target - Non-target");
title(sprintf("Detected P300 peak @ %s: %.0f ms (amp = %.3f)", ...
    chPeak, p300_time*1000, p300_amp));                   % Title with latency and amplitude

fprintf("\nP300 peak detected @ %s: %.1f ms | amp = %.3f\n", ...
    chPeak, p300_time*1000, p300_amp);                    % Print peak summary

%% -------- Local helper function: flatten EDF variable to numeric vector --------
function x = local_flatten_to_numeric(v)
% This function converts EDF channel variables into a single numeric vector.
% EDF channels sometimes load as:
% - numeric arrays (easy)
% - cell arrays of numeric chunks (need concatenation)
% - mixed types (we convert what we can and replace unknowns with NaN)

    if istable(v)                                         % If variable is a table (rare), extract first column
        v = v{:,1};
    end

    if isnumeric(v) || islogical(v)                       % If already numeric/logical
        x = double(v(:));                                 % Convert to double column vector
        return;
    end

    if iscell(v)                                          % If stored as a cell array (chunks)
        parts = cell(size(v));                            % Preallocate cell array for numeric chunks
        for i = 1:numel(v)                                % Loop through each cell
            vi = v{i};                                    % Cell content

            if isempty(vi)                                % If empty
                parts{i} = NaN;                           % Use NaN placeholder
            elseif isnumeric(vi) || islogical(vi)          % If numeric chunk
                parts{i} = double(vi(:));                 % Convert chunk to column vector
            elseif ischar(vi) || isstring(vi)             % If string/char, try to convert to number
                parts{i} = str2double(string(vi));        % Convert to double
            else
                parts{i} = NaN;                           % Unknown type -> NaN
            end
        end
        x = vertcat(parts{:});                            % Concatenate all chunks into one long vector
        x = double(x(:));                                 % Ensure double column vector
        return;
    end

    if isstring(v) || ischar(v)                           % If string/char array
        x = str2double(string(v(:)));                     % Convert to numeric
        return;
    end

    if iscategorical(v)                                   % If categorical
        x = str2double(string(v(:)));                     % Convert category labels to numeric
        return;
    end

    if isdatetime(v)                                      % If datetime
        x = seconds(v - v(1));                             % Convert to elapsed seconds from start
        x = double(x(:));
        return;
    end

    if isduration(v)                                      % If duration
        x = seconds(v);                                   % Convert to seconds
        x = double(x(:));
        return;
    end

    error("Unsupported type for flattening EDF channel."); % If type not handled, throw error
end
