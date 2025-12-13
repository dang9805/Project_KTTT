import numpy as np
import scipy.linalg as la
from scipy.signal import find_peaks
from math import pi

# --- I. Steering Vector & Utility Functions ---

def steering_vector(theta_angle, M):
    """
    Tạo vector phản hồi mảng (Steering Vector) cho ULA.
    Đầu ra A có shape: M x N_angles
    """
    theta_radian = np.deg2rad(theta_angle)
    d_vec = np.arange(M).reshape(-1, 1) # M x 1

    if theta_radian.ndim == 0:
        theta_radian = np.array([theta_radian])
    
    phase_term = np.outer(d_vec.flatten(), np.sin(theta_radian))
    
    A = np.exp(1j * pi * phase_term)
    
    return A.squeeze()


def find_nulls(P, nrOfNulls=2):
    """
    Tìm chỉ số của các nulls (cực tiểu) gần búp sóng chính nhất.
    (Tương đương findNulls.m)
    """
    idxMax = np.argmax(P)
    LOC, _ = find_peaks(-P)
    distances = np.abs(idxMax - LOC)
    I = np.argsort(distances)
    nullIdcs = np.sort(LOC[I[:nrOfNulls]])
    return nullIdcs


# --- II. Beamforming Optimization Functions ---

def two_step_ils(iter_nr, alpha, V_pattern, W0, PM, PdM):
    """
    Thuật toán Two-step Iterative Least-Squares (ILS).
    (Tương đương twoStepILS.m)
    """
    W0 = np.array(W0, dtype=complex).copy()
    V = V_pattern[:, alpha] # M x len(alpha)
    
    for i in range(1, iter_nr + 1):
        
        diff = np.abs(PM[alpha] - PdM[alpha])
        K = np.where(diff > 1e-3)[0]

        if K.size == 0:
            break
        
        while True:
            # FIX: PdM_diag_inv = np.diag(1.0 / PdM[alpha]) - lỗi xảy ra ở đây.
            # PdM[alpha] đã được làm sạch trong generate_des_pattern,
            # nhưng ta cần đảm bảo phép tính được thực hiện trên ma trận an toàn.

            PdM_diag_inv = np.diag(1.0 / PdM[alpha])
            
            PdP = W0.T.conj() @ V @ PdM_diag_inv # 1 x K_alpha

            # Sử dụng floor để tránh division by zero nếu PdP là all zeros
            max_abs_pdP = np.max(np.abs(PdP))
            if max_abs_pdP < 1e-15: # Thêm kiểm tra này để thoát khỏi vòng lặp inner nếu W0 không thay đổi
                break 

            PdP0 = PdP / max_abs_pdP
            
            V_V_herm_inv = la.inv(V @ V.T.conj())
            W1 = V_V_herm_inv @ V @ np.diag(PdM[alpha]) @ PdP0.T.conj()

            if np.linalg.norm(W1 - W0)**2 < 1e-4:
                break
            else:
                W0 = W1
        
        W0 = W1
        PM = np.abs(W0.T.conj() @ V_pattern).flatten()
        
    return W0


def generate_des_pattern(eqDir, mainLobeAngle, Aq, find_nulls_func):
    """
    Tạo mẫu bức xạ mong muốn (PdM) và khởi tạo vector BF (W0) bằng Capon.
    Đã sửa: Thay thế 0 tuyệt đối bằng epsilon (1e-10).
    """
    Aq = np.array(Aq, dtype=complex)
    
    mainLobeDirIdx = np.argmin(np.abs(eqDir - mainLobeAngle))
    V_ml = Aq[:, mainLobeDirIdx].reshape(-1, 1)

    Ruu = V_ml @ V_ml.T.conj() + (np.random.rand() / 1000)**2 * np.eye(Aq.shape[0])
    Ruu_inv = la.inv(Ruu)
    numerator = Ruu_inv @ V_ml
    denominator = V_ml.T.conj() @ Ruu_inv @ V_ml
    W0 = numerator / denominator
    
    P_refGen = np.abs(W0.T.conj() @ Aq).flatten()

    nullIdcs = find_nulls_func(P_refGen)
    
    PdM = P_refGen.copy()
    
    # SỬA LỖI: Thay thế 0 tuyệt đối bằng epsilon 1e-10
    epsilon = 1e-10 
    
    # Chỉ số đầu
    PdM[0:nullIdcs[0]] = epsilon 
    
    # Chỉ số cuối
    PdM[nullIdcs[1]:] = epsilon
    
    return PdM, P_refGen, W0


def displace_pattern(W, delta, M):
    """
    Dịch chuyển chùm tia bằng cách nhân với ma trận dịch pha.
    """
    phase_vector = np.exp(1j * pi * np.arange(1, M + 1) * delta)
    D_delta = np.diag(phase_vector)
    W_dd = D_delta @ W
    return W_dd


# --- III. Combination Optimization Functions ---

def opt_phi_H(rho, H, w_c, w_s):
    H_herm_H = H.T.conj() @ H
    P = np.sqrt(rho * (1 - rho))
    
    a_1 = np.abs(w_c.T.conj() @ H_herm_H @ w_s)
    a_2 = np.abs(w_c.T.conj() @ w_s)
    alpha_1 = np.angle(w_c.T.conj() @ H_herm_H @ w_s)
    alpha_2 = np.angle(w_c.T.conj() @ w_s)

    norm_Hwc_sq = np.linalg.norm(H @ w_c)**2
    norm_Hws_sq = np.linalg.norm(H @ w_s)**2

    term_common_X = 2 * P * a_2 * (rho * norm_Hwc_sq + (1 - rho) * norm_Hws_sq)
    X_1 = -2 * P * a_1 * np.cos(alpha_1) + term_common_X * np.cos(alpha_2)
    X_2 = -2 * P * a_1 * np.sin(alpha_1) + term_common_X * np.sin(alpha_2)
    L = -4 * P**2 * a_1 * a_2 * np.sin(alpha_1 - alpha_2)

    sqrt_X_sq = np.sqrt(X_1**2 + X_2**2)
    # Thêm kiểm tra an toàn cho arcsin
    mu_0 = np.arcsin(np.clip(L / sqrt_X_sq, -1.0, 1.0)) 
    upsilon = np.arctan2(X_2, X_1)

    l = np.arange(-3, 4)
    if X_1 >= 0:
        phi = (pi + mu_0 - upsilon) + 2 * l * pi
    else:
        phi = (mu_0 - upsilon) + 2 * l * pi
        
    ind_opt = np.where((phi >= -pi) & (phi < pi))[0]
    phi_opt = phi[ind_opt]
    
    return phi_opt.squeeze()

def opt_phi_AoD(rho, a, w_c, w_s):
    P = np.sqrt(rho * (1 - rho))
    
    a_1 = np.abs(w_c.T.conj() @ w_s)
    a_2 = np.abs(w_c.T.conj() @ a.conj())
    a_3 = np.abs(a.T @ w_s)
    
    alpha_1 = np.angle(w_c.T.conj() @ w_s)
    alpha_2 = np.angle(w_c.T.conj() @ a.conj())
    alpha_3 = np.angle(a.T @ w_s)

    term_common_X = 2 * P * a_1 * (rho * a_2**2 + (1 - rho) * a_3**2)
    X_1 = -2 * P * a_2 * a_3 * np.cos(alpha_2 + alpha_3) + term_common_X * np.cos(alpha_1)
    X_2 = -2 * P * a_2 * a_3 * np.sin(alpha_2 + alpha_3) + term_common_X * np.sin(alpha_1)
    L = -4 * P**2 * a_1 * a_2 * a_3 * np.sin(alpha_2 + alpha_3 - alpha_1)

    sqrt_X_sq = np.sqrt(X_1**2 + X_2**2)
    # Thêm kiểm tra an toàn cho arcsin
    mu_0 = np.arcsin(np.clip(L / sqrt_X_sq, -1.0, 1.0))
    upsilon = np.arctan2(X_2, X_1)

    l = np.arange(-3, 4)
    if X_1 > 0:
        phi = (pi + mu_0 - upsilon) + 2 * l * pi
    else:
        phi = (mu_0 - upsilon) + 2 * l * pi
        
    ind_opt = np.where((phi >= -pi) & (phi < pi))[0]
    phi_opt = phi[ind_opt]
    
    return phi_opt.squeeze()


