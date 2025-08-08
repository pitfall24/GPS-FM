
%
% pretty much a copy of prediction_plotting.mlx (which is just for plotting volumes and stuff)
%

inhoms = load('inhoms.mat');
preds =  load('predictions.mat');
meas =   load('measurements.mat');

alpha = pi / 1000;
beta = pi / 2 / (2^2 - 0.05^2);

% plotrf(meas.RFphi22);
% hold on; plotrf(meas.RFphi21);

plotvol(preds.fatmap - inhoms.fatmap, 1)

function plotrf(phi)
    rRF = real(phi(1, :));
    iRF = imag(phi(1, :));
    plot(rRF); hold on;
    plot(iRF);
    legend('Re(RF)', 'Im(RF)');
    hold off;
end

function plotvol(vals, k_)
    cmin = min(vals(:, :, k_), [], 'all'); cmax = max(vals(:, :, k_), [], 'all');
    fprintf('vol min/max: %d, %d\n', cmin, cmax)
    
    hImg = imagesc(vals(:, :, 1), [cmin cmax]);
    colorbar;             
    axis image; % optional, for equal axes
    
    for k = k_
        set(hImg, 'CData', vals(:, :, k));
        drawnow;
        pause(0.1);
    end
end
