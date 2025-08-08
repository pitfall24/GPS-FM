import scipy.io as sio
import matplotlib.pyplot as plt
import numpy as np
import torch

cmap = 'coolwarm'  # Updated color map

plt.rcParams.update({'font.size': 16})

Previous_B1_B0_path = 'Previous_scan_B0_B1.mat'
Estimated_B1_B0_path = '../Digital_phantom_simulation_W_log/B0_B1_estimating_lr0.01_202501211010_1200_to_1200/1_198_0.028492731973528862.mat'

# Load the content of the files
previous_data = sio.loadmat(Previous_B1_B0_path)
estimated_data = sio.loadmat(Estimated_B1_B0_path)

# Extract potential keys for RF pulse, target phase, and learned phase
previous_keys = previous_data.keys()
estimated_keys = estimated_data.keys()

Previous_B1 = estimated_data['target_B1']
Previous_B0 = estimated_data['target_B0']

Estimated_B1 = estimated_data['B1']
Estimated_B0 = estimated_data['B0']

Target_profile_p = np.angle(estimated_data['Target_profile'])
Target_profile_m = np.angle(estimated_data['Target_profile2'])
Estimated_profile_p = np.angle(estimated_data['Predict_profile'])
Estimated_profile_m = np.angle(estimated_data['Predict_profile2'])

# Plotting the corrected 2D phase profiles
fig, axs = plt.subplots(2, 4, figsize=(22, 18))

# File 1: Target Phase Profile
im1 = axs[0, 0].imshow(Target_profile_p, aspect='equal', cmap=cmap, vmin=0, vmax=0.8)
axs[0, 0].set_title('Target Phase Profile 1 [rad]')
#axs[0, 0].set_xlabel('B1 Range [rel]')
#axs[0, 0].set_ylabel('B0 Range [Hz]', fontsize=22)
axs[0, 0].xaxis.set_visible(False)  # 隐藏x轴
axs[0, 0].yaxis.set_visible(False)  # 隐藏y轴
plt.colorbar(im1, ax=axs[0, 0])

# File 1: Learned Phase Profile
im2 = axs[0, 1].imshow(Target_profile_m, aspect='equal', cmap=cmap, vmin=0, vmax=0.8)
axs[0, 1].set_title('Target Phase Profile 2 [rad]', fontsize=22)
# axs[0, 1].set_xlabel('B1 Range [rel]', fontsize=22)
axs[0, 1].xaxis.set_visible(False)  # 隐藏x轴
axs[0, 1].yaxis.set_visible(False)  # 隐藏y轴
plt.colorbar(im2, ax=axs[0, 1])

im3 = axs[1, 0].imshow(Estimated_profile_p, aspect='equal', cmap=cmap, vmin=0, vmax=0.8)
axs[1, 0].set_title('Predict Phase Profile 1 [rad]', fontsize=22)
# axs[1, 0].set_xlabel('B1 Range [rel]', fontsize=22)
#axs[1, 1].set_ylabel('B0 Range [Hz]')
axs[1, 0].xaxis.set_visible(False)  # 隐藏x轴
axs[1, 0].yaxis.set_visible(False)  # 隐藏y轴
plt.colorbar(im3, ax=axs[1, 0])

im4 = axs[1, 1].imshow(Estimated_profile_m, aspect='equal', cmap=cmap, vmin=0, vmax=0.8)
axs[1, 1].set_title('Predict Phase Profile 2 [rad]', fontsize=22)
#axs[0, 1].set_xlabel('B1 Range [rel]')
#axs[0, 1].set_ylabel('B0 Range [Hz]')
axs[1, 1].xaxis.set_visible(False)  # 隐藏x轴
axs[1, 1].yaxis.set_visible(False)  # 隐藏y轴
plt.colorbar(im4, ax=axs[1,1])

im5 = axs[0, 2].imshow(Estimated_profile_m, aspect='equal', cmap=cmap, vmin=0, vmax=0.8)
axs[0, 2].set_title('Predict Phase Profile 2 [rad]', fontsize=22)
#axs[0, 1].set_xlabel('B1 Range [rel]')
#axs[0, 1].set_ylabel('B0 Range [Hz]')
axs[0, 2].xaxis.set_visible(False)  # 隐藏x轴
axs[0, 2].yaxis.set_visible(False)  # 隐藏y轴
plt.colorbar(im5, ax=axs[0, 2])

im6 = axs[0,3].imshow(Estimated_profile_m, aspect='equal', cmap=cmap, vmin=0, vmax=0.8)
axs[0,3].set_title('Predict Phase Profile 2 [rad]', fontsize=22)
#axs[0, 1].set_xlabel('B1 Range [rel]')
#axs[0, 1].set_ylabel('B0 Range [Hz]')
axs[1, 1].xaxis.set_visible(False)  # 隐藏x轴
axs[1, 1].yaxis.set_visible(False)  # 隐藏y轴
plt.colorbar(im4, ax=axs[1,1])

im7 = axs[1, 1].imshow(Estimated_profile_m, aspect='equal', cmap=cmap, vmin=0, vmax=0.8)
axs[1, 1].set_title('Predict Phase Profile 2 [rad]', fontsize=22)
#axs[0, 1].set_xlabel('B1 Range [rel]')
#axs[0, 1].set_ylabel('B0 Range [Hz]')
axs[1, 1].xaxis.set_visible(False)  # 隐藏x轴
axs[1, 1].yaxis.set_visible(False)  # 隐藏y轴
plt.colorbar(im4, ax=axs[1,1])

im8 = axs[1, 1].imshow(Estimated_profile_m, aspect='equal', cmap=cmap, vmin=0, vmax=0.8)
axs[1, 1].set_title('Predict Phase Profile 2 [rad]', fontsize=22)
#axs[0, 1].set_xlabel('B1 Range [rel]')
#axs[0, 1].set_ylabel('B0 Range [Hz]')
axs[1, 1].xaxis.set_visible(False)  # 隐藏x轴
axs[1, 1].yaxis.set_visible(False)  # 隐藏y轴
plt.colorbar(im4, ax=axs[1,1])

plt.tight_layout()
plt.savefig('Profile_estimation_water.svg',format='svg')
#plt.show()
plt.close()

#
# Plotting the Field estimation results
fig, axs = plt.subplots(2, 2, figsize=(18, 12))

# File 1: Target Phase Profile
im1 = axs[0, 0].imshow(Previous_B0, aspect='auto', extent=[0.35, 1.75, -300, 300], cmap=cmap, vmin=-np.pi/2, vmax=np.pi/2)
axs[0, 0].set_title('Target Phase Profile 1 [rad]')
#axs[0, 0].set_xlabel('B1 Range [rel]')
axs[0, 0].set_ylabel('B0 Range [Hz]', fontsize=22)
plt.colorbar(im1, ax=axs[0, 0])

# File 1: Learned Phase Profile
im2 = axs[0, 1].imshow(Previous_B1, aspect='auto', extent=[0.35, 1.75, -300, 300], cmap=cmap, vmin=-np.pi/2, vmax=np.pi/2)
axs[0, 1].set_title('Predict Phase Profile 1 [rad]', fontsize=22)
axs[0, 1].set_xlabel('B1 Range [rel]', fontsize=22)
plt.colorbar(im2, ax=axs[0, 1])

# File 2: Learned Phase Profile
im5 = axs[1, 1].imshow(Estimated_B0, aspect='auto', extent=[0.35, 1.75, -300, 300], cmap=cmap, vmin=-np.pi/2, vmax=np.pi/2)
axs[1, 1].set_title('Predict Phase Profile 2 [rad]', fontsize=22)
axs[1, 1].set_xlabel('B1 Range [rel]', fontsize=22)
#axs[1, 1].set_ylabel('B0 Range [Hz]')
plt.colorbar(im5, ax=axs[1, 1])

im6 = axs[1, 2].imshow(Estimated_B1, aspect='auto', extent=[0.35, 1.75, -300, 300], cmap=cmap)
axs[1, 2].set_title('Profile 2 Difference [rad]', fontsize=22)
#axs[0, 1].set_xlabel('B1 Range [rel]')
#axs[0, 1].set_ylabel('B0 Range [Hz]')
plt.colorbar(im6, ax=axs[1,2])

plt.tight_layout()
plt.savefig('field_estimation_water.svg',format='svg')
#plt.show()
plt.close()
