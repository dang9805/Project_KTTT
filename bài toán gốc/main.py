import numpy as np
from scipy.signal import find_peaks
from scipy.linalg import pinv
import matplotlib.pyplot as plt

from JCAS_libs_2 import *
from algorithms_optimize import *

# ==================== PHẦN 3: MAIN SCRIPTS ====================

def main():
    """Main script - tương đương main.m"""
    print("Đang chạy tối ưu hóa Beam Pattern...")
    
    theta = np.arange(-90, 90, 0.1) * np.pi / 180
    lambda_wave = 1
    M = 12
    
    # Tạo steering vector và phản hồi mảng
    A = generate_steering_vector(theta, M, lambda_wave)
    des_dirs_c = 0.0
    W_ref = np.zeros((M, 1), dtype=complex)
    
    Q = 160
    phi = 1
    eq_dir = np.arange(-1, 1, phi/Q)
    
    Aq = generate_quantized_arr_response(M, eq_dir)
    
    # Tạo mẫu mong muốn (Desired Pattern) và khởi tạo Capon
    PdM, P_ref_gen, W0 = generate_des_pattern(eq_dir, np.sin(des_dirs_c), Aq)
    
    P_init = np.ones(len(eq_dir))
    PM = P_init
    
    # Chọn các điểm alpha để tối ưu
    alpha_indices = np.sort(np.concatenate([
        np.where(np.isin(eq_dir, eq_dir[::4]))[0],
        np.where(PdM)[0]
    ]))
    
    # Chạy thuật toán ILS
    # W_ref[:, 0] = two_step_ILS(50, alpha_indices, Aq, W0, PM, PdM)

    # 1. Khởi tạo đối tượng GA
    # Bạn có thể tăng n_generations lên 1000 nếu muốn kết quả tốt hơn
    ga_solver = GeneticAlgorithm(M=M, pop_size=200, mutation_rate=0.1, n_generations=500)
    
    # 2. Chạy thuật toán
    # Truyền W0 vào để GA học nhanh hơn (khởi tạo lai)
    W_ga_result = ga_solver.run(Aq, PdM, alpha_indices, W0)
    
    # 3. Gán kết quả vào biến W_ref để vẽ đồ thị
    # Hàm decode của GA trả về (M, 1), ta gán vào cột 0 của W_ref
    W_ref[:, 0] = W_ga_result.flatten()
    
    # --- PHẦN VẼ BIỂU ĐỒ (PLOTTING) ---
    
    # 1. Tính toán Pattern sau tối ưu
    P_opt = np.abs(W_ref[:, 0].conj().T @ Aq)
    
    # Chuẩn hóa và chuyển sang dB
    def to_db_norm(x):
        return 20 * np.log10(np.abs(x) / np.max(np.abs(x)) + 1e-9)

    PdM_db = to_db_norm(PdM)
    P_ref_gen_db = to_db_norm(P_ref_gen)
    P_opt_db = to_db_norm(P_opt)
    
    # Hình 1: So sánh các Beam Pattern
    plt.figure(figsize=(12, 5))
    plt.plot(eq_dir, PdM_db, 'r--', linewidth=1.5, label='Desired Pattern (Mẫu mong muốn)')
    plt.plot(eq_dir, P_ref_gen_db, 'b:', linewidth=1.5, label='Conventional (Capon)')
    plt.plot(eq_dir, P_opt_db, 'k-', linewidth=1.5, label='Optimized (ILS)')
    
    plt.title('So sánh kết quả tối ưu hóa Beam Pattern')
    plt.xlabel('Equivalent Direction (sin($\\theta$))')
    plt.ylabel('Normalized Magnitude (dB)')
    plt.ylim([-50, 0])
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    
    # Hình 2: Scanning Beams (Các búp sóng quét)
    plt.figure(figsize=(12, 5))
    deltas = np.arange(-0.8, 0.81, 0.2) # Các bước dịch chuyển
    
    for delta in deltas:
        # Tạo trọng số dịch chuyển
        W_dd = displace_pattern(W_ref[:, 0], delta, M)
        # Tính phản hồi
        P_dd = np.abs(W_dd.conj().T @ Aq)
        plt.plot(eq_dir, to_db_norm(P_dd), label=f'Shift {delta:.1f}')
        
    plt.title('Scanning Beams (Mô phỏng quét búp sóng)')
    plt.xlabel('Equivalent Direction (sin($\\theta$))')
    plt.ylabel('Normalized Magnitude (dB)')
    plt.ylim([-40, 0])
    plt.grid(True, linestyle='--', alpha=0.7)
    # plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left') # Bỏ comment nếu muốn hiện chú thích
    
    print("Đã vẽ biểu đồ xong. Vui lòng xem cửa sổ đồ thị.")
    plt.show()
    
    return W_ref, Aq, eq_dir


def opt_quanti():
    """Optimization và quantization script"""
    print("Đang chạy mô phỏng kênh và tối ưu pha...")
    
    # --- Thiết lập môi trường và kênh truyền ---
    L = 8
    theta_t_LOS = 0
    theta_r_LOS = 0
    theta_t_NLOS = theta_t_LOS + (-7 + 14 * np.random.rand(L-1))
    theta_r_NLOS = theta_t_NLOS
    theta_t = np.concatenate([[theta_t_LOS], theta_t_NLOS])
    theta_r = np.concatenate([[theta_r_LOS], theta_r_NLOS])
    
    d_LOS = 100
    d_NLOS = 100 + 200 * np.random.rand(L-1)
    d = np.concatenate([[d_LOS], d_NLOS])
    tao_l = d / (3e8)
    
    v_A = 0
    v_o = 10 * np.random.rand(L-1)
    v = np.concatenate([[v_A], v_A * np.ones(L-1) + v_o])
    
    f_c = 3e10
    f_D = (v * f_c) / (3e8)
    
    b_LOS = np.sqrt(1/2) * (1 + 1j)
    b_NLOS = np.sqrt(0.1/2) * (np.ones(L-1) + 1j * np.ones(L-1))
    b = np.concatenate([[b_LOS], b_NLOS])
    
    M = 12
    H = np.zeros((M, M), dtype=complex)
    
    for i in range(L):
        a_t = steering_vector(theta_t[i], M)
        a_r = steering_vector(theta_r[i], M)
        H = H + b[i] * np.exp(1j * 2 * np.pi * f_D[i] * tao_l[i]) * (1/2) * np.outer(a_r, a_t.conj())
    
    theta_sense = -10
    theta_DoA = theta_t_LOS
    a_c = steering_vector(theta_DoA, M)
    w_t_c = (1/np.sqrt(M)) * a_c
    a_s = steering_vector(theta_sense, M)
    w_t_s = (1/np.sqrt(M)) * a_s
    
    # --- Quét pha (Phase Sweep) ---
    rho = 0.5
    phi_angle = np.arange(-180, 180, 0.1)
    phi = np.pi / 180 * phi_angle
    
    w_t = np.zeros((M, len(phi)), dtype=complex)
    P_r = np.zeros(len(phi))
    P_AoD = np.zeros(len(phi))
    
    for i in range(len(phi)):
        w_t[:, i] = np.sqrt(rho) * w_t_c + np.sqrt(1 - rho) * np.exp(1j * phi[i]) * w_t_s
        w_t[:, i] = w_t[:, i] / np.linalg.norm(w_t[:, i])
        
        P_r[i] = (1 / np.real(w_t_c.conj().T @ H.conj().T @ H @ w_t_c) * np.real(w_t[:, i].conj().T @ H.conj().T @ H @ w_t[:, i]))
        
        P_AoD[i] = (1 / np.linalg.norm(a_c.T @ w_t_c)**2 * np.linalg.norm(a_c.T @ w_t[:, i])**2)
    
    # --- Tối ưu hóa pha (Optimization) ---
    phi_opt = opt_phi_H(rho, H, w_t_c, w_t_s)
    phi_opt_angle = 180 / np.pi * phi_opt
    
    # Tính toán kết quả tối ưu 2 (AoD based)
    phi_opt_tilde = opt_phi_AoD(rho, a_c, w_t_c, w_t_s)
    w_t_opt2 = np.sqrt(rho) * w_t_c + np.sqrt(1 - rho) * np.exp(1j * phi_opt_tilde) * w_t_s
    w_t_opt2 = w_t_opt2 / np.linalg.norm(w_t_opt2)
    
    W = w_t_opt2
    
    # --- Mô phỏng quét Sensing ---
    scan_angle = np.arange(-12.5, 15, 2.5)
    power = np.zeros(len(scan_angle))
    
    for i in range(len(scan_angle)):
        a_hat = steering_vector(scan_angle[i], M)
        w_hat = (1/np.sqrt(M)) * a_hat
        power[i] = np.linalg.norm(w_t_opt2.conj().T @ H.conj().T @ w_hat)**2
    
    # --- PHẦN VẼ BIỂU ĐỒ ---
    
    # Hình 3: Ảnh hưởng của pha phi lên công suất
    plt.figure(figsize=(12, 5))
    plt.plot(phi_angle, 10*np.log10(P_r), 'b-', label='Received Power ($P_r$)')
    plt.plot(phi_angle, 10*np.log10(P_AoD), 'r--', label='AoD Power ($P_{AoD}$)')
    # Đánh dấu điểm tối ưu
    plt.axvline(x=phi_opt_angle[0], color='g', linestyle='-.', label=f'Optimal Phi (H): {phi_opt_angle[0]:.1f}°')
    
    plt.title(f'Công suất theo góc lệch pha ($\\rho$={rho})')
    plt.xlabel('Phase Angle $\\phi$ (degrees)')
    plt.ylabel('Normalized Power (dB)')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    
    # Hình 4: Kết quả quét (Sensing Scan)
    plt.figure(figsize=(10, 6))
    plt.plot(scan_angle, 10*np.log10(power), 'o-')
    plt.title('Sensing Beam Scanning Power')
    plt.xlabel('Scan Angle (degrees)')
    plt.ylabel('Power (dB)')
    plt.grid(True)
    
    print("Đã vẽ biểu đồ xong. Vui lòng xem cửa sổ đồ thị.")
    plt.show()
    
    return W, power, phi_angle, P_r, P_AoD


if __name__ == "__main__":
    print("==============================================")
    print("CHƯƠNG TRÌNH TỐI ƯU HÓA JCAS BEAMFORMING")
    print("==============================================")
    print("1. Chạy 'main()' - Tối ưu và quét Beam Pattern (ILS)")
    print("2. Chạy 'opt_quanti()' - Tối ưu pha và lượng tử hóa")
    
    choice = input("--> Nhập lựa chọn của bạn (1 hoặc 2): ")
    
    if choice == "1":
        W_ref, Aq, eq_dir = main()
        print("\nHoàn thành script 1.")
    elif choice == "2":
        W, power, phi_angle, P_r, P_AoD = opt_quanti()
        print("\nHoàn thành script 2.")
    else:
        print("Lựa chọn không hợp lệ! Vui lòng chạy lại.")