import numpy as np
from scipy.signal import find_peaks
from scipy.linalg import pinv
import matplotlib.pyplot as plt

# ==================== PHẦN 2: CÁC THUẬT TOÁN TỐI ƯU ====================

def IGSS_Q(a_1, a_2, L_max, epsilon_0, c, w):
    """IGSS_Q Algorithm"""
    M = len(w)
    K = len(c)
    rho = (np.sqrt(5) - 1) / 2
    
    l = 0
    a1_l = a_1
    a2_l = a_2
    d_l = a2_l - a1_l
    x1_l = a1_l + (1 - rho) * d_l
    x2_l = a1_l + rho * d_l
    
    while (l <= L_max) and (abs(d_l) > epsilon_0):
        Err_a1 = cal_error(a1_l, w, c)
        Err_a2 = cal_error(a2_l, w, c)
        Err_x1 = cal_error(x1_l, w, c)
        Err_x2 = cal_error(x2_l, w, c)
        
        errors = [Err_a1, Err_x1, Err_x2, Err_a2]
        I_min = np.argmin(errors)
        
        if I_min in [0, 1]:
            a2_l = x2_l
            x2_l = x1_l
            x1_l = a1_l + np.random.rand() * abs(a1_l - x2_l)
        elif I_min in [2, 3]:
            a1_l = x1_l
            x1_l = x2_l
            x2_l = x1_l + np.random.rand() * abs(x1_l - a2_l)
        
        d_l = a2_l - a1_l
        l = l + 1
    
    Err_x1 = cal_error(x1_l, w, c)
    Err_x2 = cal_error(x2_l, w, c)
    
    v_min = x1_l if Err_x1 < Err_x2 else x2_l
    
    q = np.zeros(M, dtype=complex)
    for i in range(M):
        diff = np.abs(v_min * w[i] * np.ones(K) - c)
        diff = diff**2
        min_ind = np.argmin(diff)
        q[i] = c[min_ind]
    
    return v_min, q


def BF_quantize(w, b):
    """
    BF quantization
    Input: 
        w: BF vector
        b: số bits quantization
    Output:
        w_hat_1, w_hat_2, c_1_hat, c_2_hat
    """
    M = len(w)
    delta = 2 * np.pi * 2**(-b)
    
    h_1 = np.sqrt(2 + 2**(2-b)) * np.sqrt(M)
    h_2 = np.sqrt(2 * M)
    
    c_1_hat = creat_codebook(0, b, b)
    c_2_hat = creat_codebook(delta/2, b, b)
    
    c_1 = c_1_hat / h_1
    c_2 = c_2_hat / h_2
    
    w_hat_1 = np.zeros(M, dtype=complex)
    w_hat_2 = np.zeros(M, dtype=complex)
    
    for i in range(M):
        diff_1 = np.abs(w[i] * np.ones(len(c_1)) - c_1)**2
        diff_2 = np.abs(w[i] * np.ones(len(c_2)) - c_2)**2
        
        ind_1 = np.argmin(diff_1)
        ind_2 = np.argmin(diff_2)
        
        w_hat_1[i] = c_1[ind_1]
        w_hat_2[i] = c_2[ind_2]
    
    return w_hat_1, w_hat_2, c_1_hat, c_2_hat


def two_step_ILS(iter_nr, alpha, V_pattern, W0, PM, PdM):
    """Two-step Iterative Least-Squares (ILS)"""
    for i in range(iter_nr):
        V = V_pattern[:, alpha]
        
        K = np.where(np.abs(PM[alpha] - PdM[alpha]) > 1e-3)[0]
        
        print(f"Iteration {i+1}, Total difference is {np.sum(np.abs(PM[alpha] - PdM[alpha]))}")
        
        if len(K) == 0:
            break
        
        while True:
            PdP = W0.conj().T @ V @ pinv(np.diag(PdM[alpha]))
            PdP0 = PdP / np.max(np.abs(PdP))
            W1 = np.linalg.inv(V @ V.conj().T) @ V @ np.diag(PdM[alpha]) @ PdP0.conj().T
            W1 = W1.flatten()
            
            if np.linalg.norm(W1 - W0)**2 < 1e-4:
                break
            else:
                W0 = W1
        
        W0 = W1
        PM = np.abs(W0.conj().T @ V_pattern)
    
    return W0


def opt_phi_AoD(rho, a, w_c, w_s):
    """Tối ưu phi cho AoD"""
    a_1 = np.abs(w_c.conj().T @ w_s)
    a_2 = np.abs(w_c.conj().T @ np.conj(a))
    a_3 = np.abs(a.T @ w_s)
    
    alpha_1 = np.angle(w_c.conj().T @ w_s)
    alpha_2 = np.angle(w_c.conj().T @ np.conj(a))
    alpha_3 = np.angle(a.T @ w_s)
    
    P = np.sqrt(rho * (1 - rho))
    L = -4 * P**2 * a_1 * a_2 * a_3 * np.sin(alpha_2 + alpha_3 - alpha_1)
    
    X_1 = (-2 * P * a_2 * a_3 * np.cos(alpha_2 + alpha_3) + 
           2 * P * a_1 * (rho * a_2**2 + (1 - rho) * a_3**2) * np.cos(alpha_1))
    
    X_2 = (-2 * P * a_2 * a_3 * np.sin(alpha_2 + alpha_3) + 
           2 * P * a_1 * (rho * a_2**2 + (1 - rho) * a_3**2) * np.sin(alpha_1))
    
    mu_0 = np.arcsin(L / np.sqrt(X_1**2 + X_2**2))
    upsilon = np.arctan(X_2 / X_1)
    
    l = np.arange(-3, 4)
    
    if X_1 > 0:
        phi = (np.pi + mu_0 - upsilon) * np.ones(len(l)) + 2 * l * np.pi
    elif X_1 < 0:
        phi = (mu_0 - upsilon) * np.ones(len(l)) + 2 * l * np.pi
    
    ind_opt = np.where((-np.pi <= phi) & (phi < np.pi))[0]
    phi_opt = phi[ind_opt]
    
    return phi_opt


def opt_phi_H(rho, H, w_c, w_s):
    """Tối ưu phi cho channel matrix H"""
    a_1 = np.abs(w_c.conj().T @ (H.conj().T @ H) @ w_s)
    a_2 = np.abs(w_c.conj().T @ w_s)
    
    alpha_1 = np.angle(w_c.conj().T @ (H.conj().T @ H) @ w_s)
    alpha_2 = np.angle(w_c.conj().T @ w_s)
    
    P = np.sqrt(rho * (1 - rho))
    L = -4 * P**2 * np.abs(a_1) * np.abs(a_2) * np.sin(alpha_1 - alpha_2)
    
    X_1 = (-2 * P * np.abs(a_1) * np.cos(alpha_1) + 
           2 * P * np.abs(a_2) * (rho * np.linalg.norm(H @ w_c)**2 + 
                                   (1 - rho) * np.linalg.norm(H @ w_s)**2) * np.cos(alpha_2))
    
    X_2 = (-2 * P * np.abs(a_1) * np.sin(alpha_1) + 
           2 * P * np.abs(a_2) * (rho * np.linalg.norm(H @ w_c)**2 + 
                                   (1 - rho) * np.linalg.norm(H @ w_s)**2) * np.sin(alpha_2))
    
    mu_0 = np.arcsin(L / np.sqrt(X_1**2 + X_2**2))
    upsilon = np.arctan(X_2 / X_1)
    
    l = np.arange(-3, 4)
    
    if X_1 >= 0:
        phi = (np.pi + mu_0 - upsilon) * np.ones(len(l)) + 2 * l * np.pi
    else:
        phi = (mu_0 - upsilon) * np.ones(len(l)) + 2 * l * np.pi
    
    ind_opt = np.where((-np.pi <= phi) & (phi < np.pi))[0]
    phi_opt = phi[ind_opt]
    
    return phi_opt
