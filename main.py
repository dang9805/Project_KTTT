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
    
    # --- 1. CHẠY THUẬT TOÁN ILS ---
    print("\n[1/3] Đang chạy thuật toán ILS...")
    W_ILS_flat = two_step_ILS(50, alpha_indices, Aq, W0, PM, PdM)
    W_ILS = W_ILS_flat.reshape(M, 1)

    # --- 2. CHẠY THUẬT TOÁN RCGA (REAL-CODED) ---
    print("\n[2/3] Đang chạy thuật toán RCGA (Continuous)...")
    rcga_solver = RC_GeneticAlgorithm(M=M, pop_size=150, mutation_rate=0.1, n_generations=300)
    W_RCGA_result = rcga_solver.run(Aq, PdM, alpha_indices, W0)
    W_RCGA = W_RCGA_result.reshape(M, 1)

    # --- 3. CHẠY THUẬT TOÁN STANDARD GA ---
    print("\n[3/3] Đang chạy thuật toán Standard GA (Discrete Complex)...")
    
    # Cập nhật tham số: 5 bit pha, 3 bit biên độ
    std_ga_solver = Standard_GeneticAlgorithm(
        M=M, 
        n_bits_phase=5, 
        n_bits_amp=3,     # Thêm dòng này
        pop_size=150, 
        mutation_rate=0.1, 
        n_generations=300
    )
    
    W_StdGA_result = std_ga_solver.run(Aq, PdM, alpha_indices, initial_W0=W0)
    W_StdGA = W_StdGA_result.reshape(M, 1)
    
    # --- 4. TÍNH TOÁN PATTERN ĐỂ VẼ ---
    P_opt_ILS = np.abs(W_ILS.conj().T @ Aq).flatten()
    P_opt_RCGA = np.abs(W_RCGA.conj().T @ Aq).flatten()
    P_opt_StdGA = np.abs(W_StdGA.conj().T @ Aq).flatten()
    
    # Chuẩn hóa và chuyển sang dB
    def to_db_norm(x):
        return 20 * np.log10(np.abs(x) / np.max(np.abs(x)) + 1e-9)

    PdM_db = to_db_norm(PdM)
    P_ref_gen_db = to_db_norm(P_ref_gen)
    P_opt_ILS_db = to_db_norm(P_opt_ILS)
    P_opt_RCGA_db = to_db_norm(P_opt_RCGA)
    P_opt_StdGA_db = to_db_norm(P_opt_StdGA)
    
    # --- PHẦN VẼ BIỂU ĐỒ (PLOTTING) ---
    
    # Hình 1: So sánh các Beam Pattern
    plt.figure(figsize=(14, 6))
    plt.plot(eq_dir, PdM_db, 'r--', linewidth=2, label='Desired Pattern')
    plt.plot(eq_dir, P_ref_gen_db, 'b:', linewidth=1, label='Conventional (Capon)')
    
    # Vẽ các đường thuật toán
    plt.plot(eq_dir, P_opt_ILS_db, 'g-.', linewidth=1.5, label='ILS')
    plt.plot(eq_dir, P_opt_RCGA_db, 'k-', linewidth=1.5, label='RCGA (Continuous)')
    plt.plot(eq_dir, P_opt_StdGA_db, 'm--', linewidth=1.5, label='Standard GA (Discrete 5-bit)')
    
    plt.title('So sánh Beam Pattern: ILS vs RCGA vs Standard GA')
    plt.xlabel('Equivalent Direction (sin($\\theta$))')
    plt.ylabel('Normalized Magnitude (dB)')
    plt.ylim([-50, 0])
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(loc='lower right')
    
    # Hình 2: Scanning Beams (Sử dụng kết quả RCGA)
    plt.figure(figsize=(12, 5))
    deltas = np.arange(-0.8, 0.81, 0.2) 
    
    W_best_scan = W_RCGA[:, 0]
    
    for delta in deltas:
        W_dd = displace_pattern(W_best_scan, delta, M)
        P_dd = np.abs(W_dd.conj().T @ Aq)
        plt.plot(eq_dir, to_db_norm(P_dd), label=f'Shift {delta:.1f}')
        
    plt.title('Scanning Beams (RCGA Result)')
    plt.xlabel('Equivalent Direction (sin($\\theta$))')
    plt.ylabel('Normalized Magnitude (dB)')
    plt.ylim([-40, 0])
    plt.grid(True, linestyle='--', alpha=0.7)
    
    print("\nĐã vẽ biểu đồ xong. Vui lòng xem cửa sổ đồ thị.")
    plt.show()
    
    return W_RCGA, Aq, eq_dir


def opt_quanti():
    """Optimization và quantization script"""
    print("Đang chạy mô phỏng kênh và tối ưu pha...")
    # (Phần này giữ nguyên như cũ, chỉ rút gọn hiển thị để tập trung vào main)
    # ... Copy code cũ của bạn vào đây nếu cần chạy option 2 ...
    pass # Placeholder

if __name__ == "__main__":
    print("==============================================")
    print("CHƯƠNG TRÌNH TỐI ƯU HÓA JCAS BEAMFORMING")
    print("==============================================")
    print("1. Chạy 'main()' - Tối ưu và so sánh (ILS, RCGA, Standard GA)")
    
    choice = input("--> Nhập lựa chọn (1): ")
    
    if choice == "1":
        W_ref, Aq, eq_dir = main()
        print("\nHoàn thành.")
    else:
        print("Vui lòng nhập 1.")