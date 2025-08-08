clear;

%
% pretty cool, maybe not that useful
% plots RF through (real) time - just a cool visualization
%

pos = 'B1B0_testing_2025-08-03-00:59:27_mode=learn_opt=AdamW_sign=plus_offset=0.0000';
neg = 'B1B0_testing_2025-08-03-00:59:30_mode=learn_opt=AdamW_sign=minus_offset=0.0000';
off = 'B1B0_testing_2025-08-03-00:59:34_mode=learn_opt=AdamW_sign=plus_offset=4125.0000';
folder = 'B1B0_testing_2025-08-05-02:35:12_mode=learn_sign=plus_offset=4141.0000_opt=AdamW';
% folder = neg;

circ_rad = 0.1174329746;

table = readtable(fullfile(folder, 'log.csv'));
[min_loss, idx] = min(table.loss);
%idx = 6;
row = table(idx, :);

chckpt = f('{row.epoch}_{row.batch}.mat');

% chckpt = '0_5723.mat';
% chckpt = '1_12395.mat';

S = load(fullfile(folder, 'mats', chckpt));

fps = 60; T = 1 / fps;

mean(abs(S.rRF + 1j * S.iRF))

figure
t = tiledlayout(5, 4, 'TileSpacing', 'compact', 'Padding', 'compact');
ax1 = nexttile(t, [1 4]);
ax2 = nexttile(t, [4 4]);

axes(ax1);
hold(ax1, 'on');
l1 = plot(ax1, S.rRF);
l2 = plot(ax1, S.iRF);
hX = xline(0, 'Label', '');
xlabel('Time step (dt=10µs)'); ylabel('Amplitude [Gauss]')
title('RF');
legend(ax1, [l1 l2], {'Real', 'Imag'});

axes(ax2)
hold on;
axis equal;
box on; grid on;

C = [0 0.4470 0.7410];
q = quiver(0, 0, 0, 0, 'LineWidth', 2, ...
                       'Color', [C, 1.0], ...
                       'AutoScale', 'off' ...
);

xlim([-0.13, 0.13]); ylim([-0.13, 0.13]);
xlabel('Re(RF) [Gauss]'); ylabel('Im(RF) [Gauss]');
hT = sgtitle('Magnetization at t=0.0');

theta = linspace(0, 2*pi, 300);
plot(circ_rad * cos(theta), circ_rad * sin(theta), 'LineWidth', 2);

trail = 50;
fade = 0.9;

history = nan(trail,2);
hTrail = scatter(nan, nan, 36, C, 'filled');
hTrail.MarkerFaceAlpha   = 'flat';
hTrail.AlphaDataMapping  = 'none';
hTrail.AlphaData         = zeros(trail,1);

for k = 1:size(S.rRF, 2)
    tic;
    
    U = S.rRF(k); V = S.iRF(k);
    set(q, 'UData', U, 'VData', V, 'Color', C);
    
    history = [ [U, V] ; history(1:end - 1, :) ];
    hTrail.XData = history(:, 1);
    hTrail.YData = history(:, 2);
    hTrail.AlphaData = fade .^ (0:trail - 1)';
    
    set(hT, 'String', f(f('Magnetization at {k * 10e-3}ms')));
    set(hX, 'Value', k);

    drawnow
    pause(min(T, T - toc))
    % drawnow limitrate;
end
