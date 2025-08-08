clear;
clc; clf;

%
% dont remember
%

camproj('perspective')
hold on;

folder = "B1B0_testing_2025-07-16-01:41:36_learn/mats";
load(folder + '/7_0.mat');

winMap = winter(); sprMap = spring();
title(f("Epoch {epoch} - Step {step} - Loss {loss}"))

at = squeeze(target_profile);
pred = squeeze(predict_profile);
pt = angle(pred(:, :, 1) + 1j*pred(:, :, 2));

Z1 = at;
Z2 = at - pt;

C1  = colormapToTruecolor(winMap, Z1);
C2  = colormapToTruecolor(sprMap, Z2);

%surf(Z1, C1);
surf(Z2, C2);

function tc = colormapToTruecolor(map,ZData)
% map is a n-by-3 colormap matrix
% ZData is a k-by-w matrix of ZData (or CData, I suppose)
% tc is a kxwx3 Truecolor array based on map and ZData values.
tcIdx = round(rescale(ZData,1,height(map)));
tc = reshape(map(tcIdx,:),[size(ZData),3]);
end
