import numpy as np
from math import pi
import matplotlib.pyplot as plt
# Thêm GeneticAlgorithm vào import
from JCAS_libs import steering_vector, find_nulls, generate_des_pattern, two_step_ils, displace_pattern, opt_phi_H, opt_phi_AoD
from GA import GeneticAlgorithm

# Thiết lập hiển thị cho số phức
np.set_printoptions(precision=4, suppress=True)

# --- 1. Khởi tạo Tham số và Mô hình Kênh ---

M = 12 
lambda_val = 1 
desDirs_c = 0.0 

Q = 160
phi_step = 1
eqDir = np.arange(-1, 1, phi_step / Q)

theta = np.deg2rad(np.arange(-90, 90, 0.1))

Aq = steering_vector(np.rad2deg(np.arcsin(eqDir)), M) 
A = steering_vector(np.rad2deg(theta), M) 

theta_sense = np.deg2rad(-10) 
theta_DoA = 0 

# --- Mô hình Kênh (H) ---
L_ch = 8 
theta_t_LOS = 0; theta_r_LOS = 0
theta_t_NLOS = theta_t_LOS + np.deg2rad(-7 + 14 * np.random.rand(L_ch - 1))
theta_r_NLOS = theta_t_NLOS
theta_t = np.concatenate(([theta_t_LOS], theta_t_NLOS))
theta_r = np.concatenate(([theta_r_LOS], theta_r_NLOS))

b_LOS = np.sqrt(1/2) * (1 + 1j)
b_NLOS = np.sqrt(0.1/2) * (np.ones((L_ch - 1)) + 1j * np.ones((L_ch - 1)))
b = np.concatenate(([b_LOS], b_NLOS))

H = np.zeros((M, M), dtype=complex)
for i in range(L_ch):
    a_t = steering_vector(np.rad2deg(theta_t[i]), M).reshape(-1, 1) 
    a_r = steering_vector(np.rad2deg(theta_r[i]), M).reshape(-1, 1) 
    H = H + b[i] * (1/2) * a_r @ a_t.T


# --- 2. Beam Generation (Tối ưu hóa chùm tia tham chiếu) ---
print("--- Bắt đầu Tối ưu hóa Chùm tia Tham chiếu (ILS / GA) ---")

PdM, P_refGen, W0 = generate_des_pattern(eqDir, np.sin(desDirs_c), Aq, find_nulls)
W0 = W0.flatten() 

# 2.2. Chỉ số góc để xấp xỉ (alpha)
# SỬA LỖI LOGIC: Chỉ chọn các index của PdM > ngưỡng (ví dụ 1e-3) để lọc ra main lobe.
idx_main_lobe = np.where(PdM > 1e-3)[0] # Chỉ chọn vùng Main Lobe
idx_sparse = np.arange(0, eqDir.size, 4)
alpha = np.unique(np.concatenate((idx_sparse, idx_main_lobe)))

# 2.3. Chạy ILS
# Tắt cảnh báo Runtime khi chạy
with np.errstate(divide='ignore', invalid='ignore'):
    W_ref = two_step_ils(50, alpha, Aq, W0, np.ones_like(P_refGen), PdM).flatten()
print(f"Trạng thái tối ưu ILS: {np.sum(np.abs(np.abs(W_ref.T.conj() @ Aq) - PdM)):.4f} (Tổng lỗi)")
print("--- Hoàn thành ILS ---")

# --- THAY ĐỔI: SỬ DỤNG GENETIC ALGORITHM ---
print("--- Bắt đầu Tối ưu hóa Chùm tia (Genetic Algorithm) ---")

# Khởi tạo GA
# M: số anten (12), pop_size: 50, generations: 100
ga = GeneticAlgorithm(M=M, population_size=100, mutation_rate=0.2, crossover_rate=0.8)

# Chạy GA
# Lưu ý: GA sẽ trả về W_ref dạng vector phức
W_ref, history = ga.solve(generations=100, Aq=Aq, PdM=PdM, alpha=alpha)
W_ref = W_ref.flatten()

print(f"Trạng thái tối ưu GA: Error cuối cùng = {history[-1]:.4f}")
print("--- Hoàn thành GA ---")

# Vẽ biểu đồ quá trình hội tụ của GA (Optional)
plt.figure()
plt.plot(history)
plt.title('Quá trình hội tụ của Genetic Algorithm')
plt.xlabel('Thế hệ')
plt.ylabel('Sai số (MSE)')
plt.grid(True)
plt.show()

# --- 3. Simple Combination ---

spacing = 0.2
deltas = np.arange(-0.8, 0.8 + spacing, spacing)
N_deltas = deltas.size
W_dd = np.zeros((M, N_deltas), dtype=complex)
for i, delta in enumerate(deltas):
    W_dd[:, i] = displace_pattern(W_ref.reshape(-1, 1), delta, M).flatten()
    
rho = 0.5 
W_dd_norm = W_dd / np.linalg.norm(W_dd, axis=0) 

comBeamIdx = N_deltas // 2 
W_c = W_dd_norm[:, comBeamIdx].reshape(-1, 1) 

W_s_simple = W_dd_norm[:, 0].reshape(-1, 1)

W_t_simple = np.sqrt(rho) * W_c + np.sqrt(1 - rho) * W_s_simple
W_t_simple = W_t_simple / np.linalg.norm(W_t_simple)


# --- 4. Optimized Combination (Tối ưu hóa Pha) ---
print("--- Bắt đầu Tối ưu hóa Pha cho Combination ---")

W_s_opt = W_s_simple

# Case 1: H-Known
phi_opt_H = opt_phi_H(rho, H, W_c, W_s_opt)
phi_opt_H_rad = phi_opt_H[0] 

# Case 2: AoD-Known
a_c = steering_vector(np.rad2deg(theta_DoA), M).reshape(-1, 1)
phi_opt_AoD = opt_phi_AoD(rho, a_c, W_c, W_s_opt)
phi_opt_AoD_rad = phi_opt_AoD[0]

# Tạo vector BF tối ưu
W_t_opt_H = np.sqrt(rho) * W_c + np.sqrt(1 - rho) * np.exp(1j * phi_opt_H_rad) * W_s_opt
W_t_opt_H = W_t_opt_H / np.linalg.norm(W_t_opt_H)

W_t_opt_AoD = np.sqrt(rho) * W_c + np.sqrt(1 - rho) * np.exp(1j * phi_opt_AoD_rad) * W_s_opt
W_t_opt_AoD = W_t_opt_AoD / np.linalg.norm(W_t_opt_AoD)


# --- 5. Tính toán & Báo cáo Kết quả ---

# Hàm tính công suất nhận được (Đã chuẩn hóa)
def calculate_normalized_power(W_t, H, W_t_c):
    H_herm_H = H.T.conj() @ H
    denominator = np.real(W_t_c.T.conj() @ H_herm_H @ W_t_c)
    numerator = np.real(W_t.T.conj() @ H_herm_H @ W_t)
    # Tránh lỗi chia cho 0 nếu mẫu số quá nhỏ (nên dùng epsilon nếu cần, nhưng thường không cần với công thức này)
    return numerator / denominator


# Tính toán SCALAR Power Performance (Pr_): Giá trị vô hướng
Pr_simple = calculate_normalized_power(W_t_simple, H, W_c)
Pr_opt_H = calculate_normalized_power(W_t_opt_H, H, W_c)
Pr_opt_AoD = calculate_normalized_power(W_t_opt_AoD, H, W_c)


print("\n--- Kết quả Tối ưu hóa Pha ---")
print(f"Tham số rho: {rho}")
print(f"Pha Tối ưu (H-Known): {np.rad2deg(phi_opt_H_rad):.2f} độ")
print(f"Pha Tối ưu (AoD-Known): {np.rad2deg(phi_opt_AoD_rad):.2f} độ")
print("\n--- So sánh Công suất Nhận được (Đã chuẩn hóa) ---")
print(f"1. Simple Combination (phi=0): {Pr_simple.item():.4f}")
print(f"2. Optimized Combination (H-Known): {Pr_opt_H.item():.4f}")
print(f"3. Optimized Combination (AoD-Known): {Pr_opt_AoD.item():.4f}")

# Tính toán BEAM PATTERN ĐẦY ĐỦ (1 x N_theta)
P_c = np.abs(W_c.T.conj() @ A)
P_simple = np.abs(W_t_simple.T.conj() @ A)
P_opt_H = np.abs(W_t_opt_H.T.conj() @ A)
P_opt_AoD = np.abs(W_t_opt_AoD.T.conj() @ A)

# Sử dụng max gain của chùm truyền thông để chuẩn hóa tất cả về dB
P_max_ref = np.max(P_c) 

# Chuyển đổi sang dB
P_c_dB = 10 * np.log10(P_c / P_max_ref)
P_simple_dB = 10 * np.log10(P_simple / P_max_ref)
P_opt_H_dB = 10 * np.log10(P_opt_H / P_max_ref)
P_opt_AoD_dB = 10 * np.log10(P_opt_AoD / P_max_ref)


print(f"Độ lợi tối đa Optimized (H-Known) (dB): {np.max(P_opt_H_dB):.2f} dB")


# --- 6. Vẽ Biểu đồ so sánh Beam Pattern ---

plt.figure(figsize=(10, 6))

# Chuyển góc từ radian sang độ để dễ nhìn (angles_deg đã được tính ở trên)
angles_deg = np.rad2deg(theta)

# Vẽ các đường Beam Pattern
# Dùng P_..._dB (shape 1 x 1800) thay vì Pr_... (shape 1)
plt.plot(angles_deg, P_c_dB.flatten(), 'k--', label='Communication Ref Beam ($W_c$)')
plt.plot(angles_deg, P_simple_dB.flatten(), 'b', label=f'Simple Comb ($\\varphi=0$), $P_r$={Pr_simple.item():.4f}')
plt.plot(angles_deg, P_opt_H_dB.flatten(), 'r', label=f'Optimized Comb (H-Known), $P_r$={Pr_opt_H.item():.4f}')
plt.plot(angles_deg, P_opt_AoD_dB.flatten(), 'm', label=f'Optimized Comb (AoD-Known), $P_r$={Pr_opt_AoD.item():.4f}')

# Thiết lập giới hạn và nhãn
plt.xlabel('Góc $\\theta$ (Độ)')
plt.ylabel('Độ lợi Beamforming $|A(\\theta)|$ (dB)')
plt.title('So sánh Beam Patterns cho Combined Beamforming ($\\rho$={:.1f})'.format(rho))
plt.xlim([-90, 90])
plt.ylim([-30, 5]) 
plt.legend(loc='lower left')
plt.grid(True)

# Hiển thị biểu đồ
plt.show()