
%
% makes a nice looking (in my opinion) loss plot for training.
% I used it for phi1, phi21, phi22, or whatever ends up being used
%

folders = {
  "B1B0_testing_2025-07-29-02:50:29_mode=learn_sign=plus_offset=0.0000", ...
  "B1B0_testing_2025-07-29-02:50:33_mode=learn_sign=minus_offset=-434.3200", ...
  "B1B0_testing_2025-07-29-02:50:37_mode=learn_sign=minus_offset=434.3200" ...
};
folders = {
    'B1B0_testing_2025-08-03-00:59:27_mode=learn_opt=AdamW_sign=plus_offset=0.0000', ...
    'B1B0_testing_2025-08-03-00:59:30_mode=learn_opt=AdamW_sign=minus_offset=0.0000', ...
    'B1B0_testing_2025-08-03-00:59:34_mode=learn_opt=AdamW_sign=plus_offset=4125.0000', ...
};
labels = {'Positive B_0','Negative B_0','(B_1^+)^2'};
opacities = {0.1, 0.2, 0.0066};

C = lines(numel(folders));

figure; hold on;
for i = 1:numel(folders)
    % read in
    T    = readtable(fullfile(folders{i},'log.csv'));
    loss = T.loss;
    it   = (1:numel(loss))';

    % define log‑spaced bins and a matching alpha ramp
    % reduce this if you don't want it to be super slow!!!
    nBins = 50; % ~20-50 is reasonable. 100+ becomes pretty slow (but looks smoother)
    edges = logspace(log10(min(it)), log10(max(it)), nBins+1);
    alphas = linspace(0.8, opacities{i} / 5, nBins);

    % plot each bin separately with its own alpha
    for b = 1:nBins
        idx = it >= edges(b) & it < edges(b+1);
        if ~any(idx), continue, end

        scatter(it(idx), loss(idx), 0.5, ...
            'MarkerEdgeColor', C(i,:), ...
            'MarkerEdgeAlpha', alphas(b), ...
            'HandleVisibility','off');
    end

    % overlay running‑min curve
    rm = cummin(loss);
    plot(it, rm, ...
         'LineWidth',1.5, ...
         'Color',C(i,:)*0.6+0.4, ...
         'DisplayName',labels{i});
end

set(gca, ...
    'YScale','log', ...
    'XScale', 'log', ...
    'FontSize',12, ...
    'XMinorGrid','off', ...
    'YMinorGrid','off');
grid on;
xlabel('Iteration','FontSize',14);
ylabel('Loss','FontSize',14);
title('Loss with running minimum','FontSize',14);
legend('Location','best');
