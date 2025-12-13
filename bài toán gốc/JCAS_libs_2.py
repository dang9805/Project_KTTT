import numpy as np
from scipy.signal import find_peaks
from scipy.linalg import pinv
import matplotlib.pyplot as plt

# ==================== PHẦN 1: CÁC HÀM CƠ BẢN ====================

def creat_codebook(phi, b_1, b_2):
    """Tạo codebook cho quantization"""
    delta_1 = 2 * np.pi * 2**(-b_1)
    delta_2 = 2 * np.pi * 2**(-b_2)
    
    B_1 = np.array([i * delta_1 for i in range(2**b_1)])
    B_2 = np.array([phi + i * delta_2 for i in range(2**b_2)])
    
    c = []
    for b1 in B_1:
        for b2 in B_2:
            c_new = np.exp(1j * b1) + np.exp(1j * b2)
            
            c_new_real = 0 if abs(c_new.real) <= 1e-7 else c_new.real
            c_new_imag = 0 if abs(c_new.imag) <= 1e-7 else c_new.imag
            
            c_new = c_new_real + 1j * c_new_imag
            c.append(c_new)
    
    c_unique = np.unique(c)
    c_unique = c_unique[c_unique != 0]
    
    return c_unique


def displace_pattern(W, delta, M):
    """
    Tạo BF settings với displaced pattern
    W: BF vector ban đầu
    delta: equivalent directions (-1...1)
    M: số phần tử array
    """
    D_delta = np.diag(np.exp(1j * np.pi * np.arange(1, M+1) * delta))
    W_dd = D_delta @ W
    return W_dd


def FBND(x, M):
    """FBND algorithm"""
    eta = np.exp(1j * 2 * np.pi / M)
    arg = np.angle(x) * M / (2 * np.pi)
    g = np.round(arg).astype(int)
    
    u = np.argsort(g - arg)
    p = np.conj(x) * eta**g
    v = np.concatenate([[np.sum(p)], p[u] * (eta - 1)])
    
    best = np.argmax(np.abs(np.cumsum(v)))
    g[u[:best]] = g[u[:best]] + 1
    g = np.mod(g - g[0], M)
    
    return g


def find_nulls(P, nr_of_nulls=2):
    """Tìm indices tương ứng với nulls của pattern P"""
    peaks, properties = find_peaks(-P)
    idx_max = np.argmax(P)
    distances = np.abs(idx_max - peaks)
    sorted_indices = np.argsort(distances)
    null_indices = np.sort(peaks[sorted_indices[:nr_of_nulls]])
    return null_indices


def generate_des_pattern(theta, main_lobe_angle, V_pattern):
    """Tạo pattern magnitude (PdM) với main lobe hướng về main_lobe_angle"""
    main_lobe_dir_idx = np.argmin(np.abs(theta - main_lobe_angle))
    
    v_main = V_pattern[:, main_lobe_dir_idx:main_lobe_dir_idx+1]
    Ruu = v_main @ v_main.conj().T + (np.random.rand()/1000)**2 * np.eye(V_pattern.shape[0])
    
    W0 = np.linalg.inv(Ruu) @ v_main / (v_main.conj().T @ np.linalg.inv(Ruu) @ v_main)
    W0 = W0.flatten()
    
    P_ref_gen = np.abs(W0.conj().T @ V_pattern)
    
    null_idcs = find_nulls(P_ref_gen)
    PdM = P_ref_gen.copy()
    PdM[:null_idcs[0]] = 0
    PdM[null_idcs[1]:] = 0
    
    return PdM, P_ref_gen, W0


def generate_quantized_arr_response(M, eq_dir):
    """Tạo quantized array response"""
    Aq = np.zeros((M, len(eq_dir)), dtype=complex)
    
    for m in range(M):
        for q in range(len(eq_dir)):
            Aq[m, q] = np.exp(1j * np.pi * m * eq_dir[q])
    
    return Aq


def generate_steering_vector(theta, M, lambda_wave):
    """Tạo steering vector từ array response vector"""
    V_pattern = np.zeros((M, len(theta)), dtype=complex)
    x = lambda_wave / 2
    
    for i in range(M):
        V_pattern[i, :] = np.exp(1j * 2 * np.pi / lambda_wave * x * i * np.sin(theta))
    
    return V_pattern


def steering_vector(theta_angle, M):
    """Tạo steering vector cho góc theta_angle (degrees)"""
    d_vec = np.arange(M)
    theta_radian = np.pi / 180 * theta_angle
    phase = -np.pi * d_vec * np.sin(theta_radian)
    a = np.exp(1j * phase)
    return a


def cal_error(v, w, c):
    """Tính quantization error"""
    M = len(w)
    K = len(c)
    q = np.zeros(M, dtype=complex)
    
    for i in range(M):
        diff = np.abs(v * w[i] * np.ones(K) - c)
        diff = diff**2
        min_ind = np.argmin(diff)
        q[i] = c[min_ind]
    
    e = np.real(np.sum(v * w - q))
    return e