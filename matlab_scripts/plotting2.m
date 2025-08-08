clear;

%
% USEFUL! plots loss, RF, measured phase, target phase, difference, and tilt angle through time (learning)
% `zheight` changes the z-slice you're looking at (must be scalar). If no z-axis, must be 1
% `l` changes which steps you're looking at (nd = end)
% `fps` is approximately how fast to go through, if `slow` is true, otherwise as fast as possible
% `folder` is where it pulls data from. ignore all the commented out paths
% the script generates a file containing all the data loaded on the first run so its quicker afterwards
%

% first run
% linear = "B1B0_testing_2025-07-22-18:17:14_learn_plus_0.0000/mats";
% negoff = "B1B0_testing_2025-07-22-18:17:15_learn_minus_-434.3200/mats";
% posoff = "B1B0_testing_2025-07-22-18:17:17_learn_minus_434.3200/mats";

% second run
% linear = "B1B0_testing_2025-07-29-02:50:29_mode=learn_sign=plus_offset=0.0000/mats";
% posoff = "B1B0_testing_2025-07-29-02:50:33_mode=learn_sign=minus_offset=-434.3200/mats";
% negoff = "B1B0_testing_2025-07-29-02:50:37_mode=learn_sign=minus_offset=434.3200/mats";
% folder = negoff;

% folders_ = { % 9xlin, 9xneg, 9xpos    ----    SGD, LBFGS, Rprop, ASGD, SGD-mom, Adagrad, SGD-nes, Adam, RMSProp
%     'B1B0_testing_2025-07-31-03:00:31_mode=learn_opt=SGD_sign=plus_offset=0.0000', ...
%     'B1B0_testing_2025-07-31-03:00:34_mode=learn_opt=LBFGS_sign=plus_offset=0.0000', ...
%     'B1B0_testing_2025-07-31-03:00:37_mode=learn_opt=Rprop_sign=plus_offset=0.0000', ...
%     'B1B0_testing_2025-07-31-03:34:24_mode=learn_opt=ASGD_sign=plus_offset=0.0000', ...
%     'B1B0_testing_2025-07-31-03:34:24_mode=learn_opt=SGD-mom_sign=plus_offset=0.0000', ...
%     'B1B0_testing_2025-07-31-04:03:32_mode=learn_opt=Adagrad_sign=plus_offset=0.0000', ...
%     'B1B0_testing_2025-07-31-04:08:22_mode=learn_opt=SGD-nes_sign=plus_offset=0.0000', ...
%     'B1B0_testing_2025-07-31-04:08:39_mode=learn_opt=Adam_sign=plus_offset=0.0000', ...
%     'B1B0_testing_2025-07-31-04:37:44_mode=learn_opt=RMSprop_sign=plus_offset=0.0000', ...
%     ...
%     'B1B0_testing_2025-07-31-04:42:23_mode=learn_opt=SGD_sign=minus_offset=-1000.0000', ...
%     'B1B0_testing_2025-07-31-05:11:34_mode=learn_opt=LBFGS_sign=minus_offset=-1000.0000', ...
%     'B1B0_testing_2025-07-31-04:42:26_mode=learn_opt=Rprop_sign=minus_offset=-1000.0000', ...
%     'B1B0_testing_2025-07-31-05:15:58_mode=learn_opt=ASGD_sign=minus_offset=-1000.0000', ...
%     'B1B0_testing_2025-07-31-05:15:58_mode=learn_opt=SGD-mom_sign=minus_offset=-1000.0000', ...
%     'B1B0_testing_2025-07-31-06:13:30_mode=learn_opt=Adagrad_sign=minus_offset=-1000.0000', ...
%     'B1B0_testing_2025-07-31-05:49:07_mode=learn_opt=SGD-nes_sign=minus_offset=-1000.0000', ...
%     'B1B0_testing_2025-07-31-05:49:22_mode=learn_opt=Adam_sign=minus_offset=-1000.0000', ...
%     'B1B0_testing_2025-07-31-06:47:12_mode=learn_opt=RMSprop_sign=minus_offset=-1000.0000', ...
%     ...
%     'B1B0_testing_2025-07-31-06:22:29_mode=learn_opt=SGD_sign=minus_offset=1000.0000', ...
%     'B1B0_testing_2025-07-31-07:20:35_mode=learn_opt=LBFGS_sign=minus_offset=1000.0000', ...
%     'B1B0_testing_2025-07-31-06:22:36_mode=learn_opt=Rprop_sign=minus_offset=1000.0000', ...
%     'B1B0_testing_2025-07-31-06:56:27_mode=learn_opt=ASGD_sign=minus_offset=1000.0000', ...
%     'B1B0_testing_2025-07-31-06:56:02_mode=learn_opt=SGD-mom_sign=minus_offset=1000.0000', ...
%     'B1B0_testing_2025-07-31-08:22:31_mode=learn_opt=Adagrad_sign=minus_offset=1000.0000', ...
%     'B1B0_testing_2025-07-31-07:29:34_mode=learn_opt=SGD-nes_sign=minus_offset=1000.0000', ...
%     'B1B0_testing_2025-07-31-07:29:59_mode=learn_opt=Adam_sign=minus_offset=1000.0000', ...
%     'B1B0_testing_2025-07-31-08:55:56_mode=learn_opt=RMSprop_sign=minus_offset=1000.0000', ...
% };

% folders_ = {
%     'B1B0_testing_2025-08-01-02:15:58_mode=learn_opt=LBFGS_sign=plus_offset=0.0000', ...
%     'B1B0_testing_2025-08-01-02:21:34_mode=learn_opt=LBFGS_sign=minus_offset=-4125.0000', ...
%     'B1B0_testing_2025-08-01-02:16:01_mode=learn_opt=LBFGS_sign=minus_offset=4125.0000', ...
%     ...
%     'B1B0_testing_2025-08-01-03:01:30_mode=learn_opt=Adam_sign=plus_offset=0.0000', ...
%     'B1B0_testing_2025-08-01-03:07:24_mode=learn_opt=Adam_sign=minus_offset=-4125.0000', ...
%     'B1B0_testing_2025-08-01-03:02:11_mode=learn_opt=Adam_sign=minus_offset=4125.0000', ...
%     ...
%     'B1B0_testing_2025-08-01-05:48:45_mode=learn_opt=Rprop_sign=plus_offset=0.0000', ...
%     'B1B0_testing_2025-08-01-05:52:30_mode=learn_opt=Rprop_sign=minus_offset=-4125.0000', ...
%     'B1B0_testing_2025-08-01-05:47:29_mode=learn_opt=Rprop_sign=minus_offset=4125.0000', ...
%     ...
%     'B1B0_testing_2025-08-01-08:35:31_mode=learn_opt=AdamW_sign=plus_offset=0.0000', ...
%     'B1B0_testing_2025-08-01-08:38:00_mode=learn_opt=AdamW_sign=minus_offset=-4125.0000', ...
%     'B1B0_testing_2025-08-01-08:33:06_mode=learn_opt=AdamW_sign=minus_offset=4125.0000', ...
% };

% % LBFGS testing
% folders_ = {
%     'B1B0_testing_2025-08-02-17:19:36_mode=learn_opt=LBFGS_sign=plus_offset=0.0000', ...
%     'B1B0_testing_2025-08-02-17:19:47_mode=learn_opt=LBFGS_sign=plus_offset=0.0000', ...
%     'B1B0_testing_2025-08-02-17:19:54_mode=learn_opt=LBFGS_sign=plus_offset=0.0000', ...
%     ...
%     'B1B0_testing_2025-08-02-18:51:14_mode=learn_opt=LBFGS_sign=minus_offset=-4125.0000', ...
%     'B1B0_testing_2025-08-02-18:51:16_mode=learn_opt=LBFGS_sign=minus_offset=-4125.0000', ...
%     'B1B0_testing_2025-08-02-18:51:19_mode=learn_opt=LBFGS_sign=minus_offset=-4125.0000', ...
%     ...
%     'B1B0_testing_2025-08-02-18:58:11_mode=learn_opt=LBFGS_sign=minus_offset=4125.0000', ...
%     'B1B0_testing_2025-08-02-18:58:17_mode=learn_opt=LBFGS_sign=minus_offset=4125.0000', ...
%     'B1B0_testing_2025-08-02-18:58:25_mode=learn_opt=LBFGS_sign=minus_offset=4125.0000', ...
% };

folders_ = {
    'B1B0_testing_2025-08-03-00:59:27_mode=learn_opt=AdamW_sign=plus_offset=0.0000', ...
    'B1B0_testing_2025-08-03-00:59:30_mode=learn_opt=AdamW_sign=minus_offset=0.0000', ...
    'B1B0_testing_2025-08-03-00:59:34_mode=learn_opt=AdamW_sign=plus_offset=4125.0000', ...
};

folder = [folders_{3 + 0 * 3} '/mats'];
% folder = 'B1B0_testing_2025-08-05-02:35:12_mode=learn_sign=plus_offset=4141.0000_opt=AdamW/mats';
folder = 'B1B0_testing_2025-08-07-23:45:06_mode=learn_sign=plus_offset=4141.0000_opt=LBFGS_tag=10/mats';

fmt = '*_*.mat';
d = dir(fullfile(folder, fmt));
d = natsortfiles(d);
nd = numel(d);
fprintf('Number of entries: %d\n', nd);

allfile = fullfile(folder, 'all.mat');
if isfile(allfile)
    tmp = load(allfile, 'S');
    S = tmp.S;
    fprintf("Loaded all-file\n");
else
    fprintf("Loading mats\n");
    exampleStruct = load(fullfile(folder, d(1).name));
    template = cell2struct(cell(size(fieldnames(exampleStruct))), ...
                                     fieldnames(exampleStruct) );
    
    S(nd) = template;
    for k = 1:nd
        S(k) = load(fullfile(folder, d(k).name));
    end

    save(allfile, 'S', '-v7.3');
    fprintf("Saved all-file\n");
end

l = 1:nd;
fps = 10; T = 1 / fps;
slow = true;

zheight = 3;

figure
% ax1 = subplot(4, 2, [1 2]); % ---- loss ----
% ax2 = subplot(4, 2, [3 4]); % ----  rf  ----
% ax3 = subplot(4, 2, [5 7]); % phase | delta
% ax4 = subplot(4, 2, [6 8]); % cmp3D | phi HM
% -> fifth plot bottom right for flip angle
t = tiledlayout(4, 6, 'TileSpacing', 'compact', 'Padding', 'compact');
ax1 = nexttile(t, [1 6]);
ax2 = nexttile(t, [1 6]);
ax3 = nexttile(t, [2 2]);
ax4 = nexttile(t, [2 2]);
ax5 = nexttile(t, [2 2]);

% ---------- add titles and stuff later ----------
axes(ax1);
l0 = plot(ax1, l, [S(l).loss]);
v = xline(ax1, l(1));
yscale(ax1, 'log');
xlabel('step (ish)'); ylabel('loss');
grid('on');
ax1.XMinorGrid = 'off'; ax1.YMinorGrid = 'off';
title('loss');

s = S(l(1));

axes(ax2);
hold(ax2, 'on');
l1 = plot(ax2, s.rRF(1, :));
l2 = plot(ax2, s.iRF(1, :));
xlabel('time step (dt=10µs)'); ylabel('amplitude [units?]')
title('RF');
legend(ax2, [l1 l2], {'Real', 'Imag'});

winMap = winter();
sprMap = spring();

axes(ax3);
tp = squeeze(s.target_profile(zheight, :, :));
tpp = squeeze(s.predict_profile(zheight, :, :, :));
pp = angle(tpp(:, :, 1) + 1j * tpp(:, :, 2));
xlabel('B1 inhom'); ylabel('B0 inhom'); zlabel('phase');
title('Phase vs B1/B0 (blue=target)');

hold(ax3, 'on'); view(ax3, 3); rotate3d(ax3, 'on');
s1 = surf(ax3, tp, CMtoTC(winMap, tp), 'EdgeColor', 'None');
s2 = surf(ax3, pp, CMtoTC(sprMap, pp), 'EdgeColor', 'None');

axes(ax4);
% hold(ax4, 'on'); view(ax4, 3); rotate3d(ax3, 'on');
% s3 = surf(ax4, pp - tp);

hm = imagesc(ax4, (pp - tp)');
set(ax4,'YDir','normal');
axis(ax4, 'equal', 'tight');
colormap(ax4, sprMap);
cb = colorbar(ax4, 'eastoutside');
xlabel('B0 inhom'); ylabel('B1 inhom');
title('Phase difference vs B1/B0');

axes(ax5);
hf = imagesc(ax5, acos(clip(tpp(:, :, 3), -1, 1))');
set(ax5, 'YDir','normal');
axis(ax5, 'equal', 'tight');
colormap(ax4, winMap);
cb = colorbar(ax5, 'eastoutside');
xlabel('B0 inhom'); ylabel('B1 inhom');
title('Flip angle vs B1/B0');

hT = sgtitle(f("Epoch {s.epoch}, step {s.step} - Loss = {s.loss}"));
if contains('amp', fields(S))
    aT = title(ax2, f("Amp {s.amp}, Frequency {s.freq}Hz, Phase {s.phase}rad"));
end

for k = l
    tic;
    s = S(k);

    set(hT, 'String', f("Epoch {s.epoch}, step {s.step} - Loss = {s.loss}"))
    if exist('aT', 'var')
        set(aT, 'String', f("Amp {s.amp}, Frequency {s.freq}Hz, Phase {s.phase}rad"))
    end
    set(v, 'Value', k);

    set(l1, 'YData', s.rRF(1, :));
    set(l2, 'YData', s.iRF(1, :));

    tp = squeeze(s.target_profile(zheight, :, :));
    tpp = squeeze(s.predict_profile(zheight, :, :, :));
    pp = angle(tpp(:, :, 1) + 1j * tpp(:, :, 2));

    set(s1, 'ZData', tp, 'CData', CMtoTC(winMap, tp));
    set(s2, 'ZData', pp, 'CData', CMtoTC(sprMap, pp));

    % set(s3, 'ZData', pp - tp);
    set(hm, 'CData', (pp - tp)');
    set(hf, 'CData', atan2(abs(tpp(:, :, 1) + 1j * tpp(:, :, 2)), tpp(:, :, 3))');

    if slow
        pause(min(T, T - toc));
    end
    drawnow limitrate;
end

function tc = CMtoTC(map,ZData)
    % map is a n-by-3 colormap matrix
    % ZData is a k-by-w matrix of ZData (or CData, I suppose)
    % tc is a kxwx3 Truecolor array based on map and ZData values.
    tcIdx = round(rescale(ZData,1,height(map)));
    tc = reshape(map(tcIdx,:),[size(ZData),3]);
end
