import scipy.io as sio
import matplotlib.pyplot as plt
import numpy as np

cmap = 'coolwarm'  # Updated color map

plt.rcParams.update({'font.size': 16})

# Load the uploaded MATLAB files
file1_path = '2__484_b1max500.00006103515625_mrs358.7694091796875.mat'
file2_path = '2__174_b1max500.00006103515625_mrs334.54583740234375.mat'

# Load the content of the files
data1 = sio.loadmat(file1_path)
data2 = sio.loadmat(file2_path)

# Extract potential keys for RF pulse, target phase, and learned phase
keys_file1 = data1.keys()
keys_file2 = data2.keys()

target_phase_2d_1 = data1['Target_profile']
predict_phase_2d_1 = data1['Predict_profile']
designed_rfr1 = data1['Designed_RFr']#/42577
designed_rfi1 = data1['Designed_RFi']#/42577

# Extract relevant data from the second file
target_phase_2d_2 = data2['Target_profile']
predict_phase_2d_2 = data2['Predict_profile']
designed_rfr2 = data2['Designed_RFr']#/42577
designed_rfi2 = data2['Designed_RFi']#/42577

target_phase_2d_1_real = np.angle(target_phase_2d_1)
predict_phase_2d_1_real = np.angle(predict_phase_2d_1)
phase_difference = np.abs(target_phase_2d_1_real - predict_phase_2d_1_real)#/np.abs(target_phase_2d_1_real)

target_phase_2d_2_real = np.angle(target_phase_2d_2)
predict_phase_2d_2_real = np.angle(predict_phase_2d_2)
phase_difference_2 = np.abs(target_phase_2d_2_real - predict_phase_2d_2_real)#/np.abs(target_phase_2d_2_real)

# Plotting the corrected 2D phase profiles
fig, axs = plt.subplots(2, 3, figsize=(18, 12))

# File 1: Target Phase Profile
im1 = axs[0, 0].imshow(target_phase_2d_1_real, aspect='auto', extent=[0.35, 1.75, -300, 300], cmap=cmap, vmin=-np.pi/2, vmax=np.pi/2)
axs[0, 0].set_title('Target Phase Profile 1 [rad]')
#axs[0, 0].set_xlabel('B1 Range [rel]')
axs[0, 0].set_ylabel('B0 Range [Hz]', fontsize=22)
plt.colorbar(im1, ax=axs[0, 0])

# File 1: Learned Phase Profile
im2 = axs[0, 1].imshow(predict_phase_2d_1_real, aspect='auto', extent=[0.35, 1.75, -300, 300], cmap=cmap, vmin=-np.pi/2, vmax=np.pi/2)
axs[0, 1].set_title('Predict Phase Profile 1 [rad]', fontsize=22)
axs[0, 1].set_xlabel('B1 Range [rel]', fontsize=22)
plt.colorbar(im2, ax=axs[0, 1])

im3 = axs[0, 2].imshow(phase_difference, aspect='auto', extent=[0.35, 1.75, -300, 300], cmap=cmap)
axs[0, 2].set_title('Profile 1 Difference [rad]', fontsize=22)
plt.colorbar(im3, ax=axs[0, 2])

# File 2: Target Phase Profile
im4 = axs[1, 0].imshow(target_phase_2d_2_real, aspect='auto', extent=[0.35, 1.75, -300, 300], cmap=cmap, vmin=-np.pi/2, vmax=np.pi/2)
axs[1, 0].set_title('Target Phase Profile 2 [rad]', fontsize=22)
axs[1, 0].set_ylabel('B0 Range [Hz]', fontsize=22)
plt.colorbar(im4, ax=axs[1, 0])

# File 2: Learned Phase Profile
im5 = axs[1, 1].imshow(predict_phase_2d_2_real, aspect='auto', extent=[0.35, 1.75, -300, 300], cmap=cmap, vmin=-np.pi/2, vmax=np.pi/2)
axs[1, 1].set_title('Predict Phase Profile 2 [rad]', fontsize=22)
axs[1, 1].set_xlabel('B1 Range [rel]', fontsize=22)
#axs[1, 1].set_ylabel('B0 Range [Hz]')
plt.colorbar(im5, ax=axs[1, 1])

im6 = axs[1, 2].imshow(phase_difference_2, aspect='auto', extent=[0.35, 1.75, -300, 300], cmap=cmap)
axs[1, 2].set_title('Profile 2 Difference [rad]', fontsize=22)
#axs[0, 1].set_xlabel('B1 Range [rel]')
#axs[0, 1].set_ylabel('B0 Range [Hz]')
plt.colorbar(im6, ax=axs[1,2])

plt.tight_layout()
plt.savefig('Pulse_design_profiles.svg',format='svg')
#plt.show()
plt.close()


fig, axs = plt.subplots(2, 1, figsize=(18, 5))

axs[0].plot(designed_rfr1[0], label='$B_{1x}$', color='green')
axs[0].plot(designed_rfi1[0], label='$B_{1y}$', color='orange', linestyle='--')
#axs[0].set_xlim(0, 12)
axs[0].set_ylim(-600, 600)
#axs[0].set_title('File 1: Designed RF Pulse')
axs[0].set_xticks(np.linspace(0, 1200, 3))  # 设置刻度位置
axs[0].set_xticklabels([int(x) for x in np.linspace(0, 12, 3)])  # 设置刻度标签
#axs[0].set_xlabel('Index')
axs[0].set_ylabel('[Hz]', fontsize=22)
axs[0].legend()
axs[0].grid()

# File 2: Designed RF Pulse (Real and Imaginary)
axs[1].plot(designed_rfr2[0], label='$B_{1x}$', color='green')
axs[1].plot(designed_rfi2[0], label='$B_{1y}$', color='orange', linestyle='--')
#axs[1].set_xlim(0, 12)
axs[0].set_ylim(-600, 600)
#axs[1].set_title('File 2: Designed RF Pulse')
axs[1].set_xticks(np.linspace(0, 1200, 3))  # 设置刻度位置
axs[1].set_xticklabels([int(x) for x in np.linspace(0, 12, 3)])  # 设置刻度标签
axs[1].set_xlabel('Time [ms]', fontsize=22)
axs[1].set_ylabel('[Hz]', fontsize=22)
axs[1].legend()
axs[1].grid()

plt.tight_layout()
plt.savefig('Designed_pulse.svg',format='svg')
#plt.show()
plt.close()
