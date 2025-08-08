clear;
clc;

%
% bad, probably dont use
%

camproj('perspective')

% first
% folder = "Phase_encoding_pulse_length800_lr0.001_b1boost50_B1max500_B1[0.35, 1.75]_dt1e-05_202507150116_B0_B1_modulation_B1_phase_encoding_min_w_fc3000_B0range150_amp_constrain0";
% second
% folder = "Phase_encoding_pulse_length800_lr0.001_b1boost50_B1max500_B1[0.35, 1.75]_dt1e-05_202507151446_B0_B1_modulation_B1_phase_encoding_min_w_fc3000_B0range150_amp_constrain0";
% third
folder = "B1B0_testing_2025-07-16-01:41:36_learn/mats";

% fmt = '*_b1max*_rms*.mat';
fmt = '*_*.mat';
d = dir(fullfile(folder, fmt));
% lexical sort
d = natsortfiles(d);
nd = numel(d);

l = 1:nd;

exampleStruct = load(fullfile(folder, d(1).name));
% Build an "empty" template with the same fields
template = cell2struct( cell(size(fieldnames(exampleStruct))), ...
                        fieldnames(exampleStruct) );

% Pre‑allocate J-I sized struct array, all blanks for now
S(numel(l)) = template;
for k = 1:numel(l)
    S(k) = load(fullfile(folder, d(l(k)).name));
end

plot(S.loss)

exit;

fig = figure();
ax = axes(fig);
hold(ax, 'on');
% view(ax, 3);

winMap = winter(); sprMap = spring();

% ----- draw first frame so we have handles -----
s   = S(1);
% at  = squeeze(s.target_profile);
% pred = squeeze(s.predict_profile);
% pt = angle(pred(:, :, 1) + 1j*pred(:, :, 2));
% 
% Z1  = at;
% Z2  = pt;
% 
% title(ax, sprintf('Epoch %d - step %d - loss %f', s.epoch, s.step, s.loss));
% 
% C1  = colormapToTruecolor(winMap, Z1);
% C2  = colormapToTruecolor(sprMap, Z2);
% 
% h1  = surf(ax, Z1, C1);
% h2  = surf(ax, Z2, C2);

l1 = plot(ax, s.rRF, 'r');
l2 = plot(ax, s.iRF, 'b');

drawnow

for i = 1:numel(l)
    tic
    s = S(i);

    % at = squeeze(s.target_profile);
    % pred = squeeze(s.predict_profile);
    % pt = angle(pred(:, :, 1) + 1j*pred(:, :, 2));
    % 
    % Z1 = at;
    % Z2 = pt;
    % 
    % set(h1, 'ZData', Z1, 'CData', colormapToTruecolor(winMap, Z1));
    % set(h2, 'ZData', Z2, 'CData', colormapToTruecolor(sprMap, Z2));

    set(l1, 'YData', s.rRF);
    set(l2, 'YData', s.iRF);

    title(ax, sprintf('Epoch %d - step %d - loss %f', s.epoch, s.step, s.loss));

    pause(max(1 / 120 - toc, 0.0))
    % pause(0.01666)
    % drawnow limitrate
end

function tc = colormapToTruecolor(map,ZData)
% map is a n-by-3 colormap matrix
% ZData is a k-by-w matrix of ZData (or CData, I suppose)
% tc is a kxwx3 Truecolor array based on map and ZData values.
tcIdx = round(rescale(ZData,1,height(map)));
tc = reshape(map(tcIdx,:),[size(ZData),3]);
end
