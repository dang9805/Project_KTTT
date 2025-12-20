import numpy as np
from scipy.signal import find_peaks
from scipy.linalg import pinv
import matplotlib.pyplot as plt

from JCAS_libs_2 import *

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
    """BF quantization"""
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
        
        # print(f"Iteration {i+1}, Total difference is {np.sum(np.abs(PM[alpha] - PdM[alpha]))}")
        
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

# ------------------ RCGA (Real-Coded GA) -----------------------

class RC_GeneticAlgorithm:
    def __init__(self, M, pop_size=100, mutation_rate=0.1, n_generations=500, fitness_func=None):
        self.M = M
        self.pop_size = pop_size
        self.mutation_rate = mutation_rate
        self.n_generations = n_generations
        self.fitness_func = fitness_func
        self.population = []
        
    def initialize_population(self, W0=None):
        self.population = np.random.uniform(-1, 1, (self.pop_size, 2 * self.M))
        if W0 is not None:
            W0_encoded = np.concatenate([np.real(W0).flatten(), np.imag(W0).flatten()])
            self.population[0] = W0_encoded
            for i in range(1, 21):
                noise = np.random.normal(0, 0.1, 2 * self.M)
                self.population[i] = W0_encoded + noise

    def decode(self, chromosome):
        w_real = chromosome[:self.M]
        w_imag = chromosome[self.M:]
        return (w_real + 1j * w_imag).reshape(self.M, 1)

    def calculate_fitness(self, Aq, PdM, alpha_idx):
        scores = []
        errors = []
        for ind in self.population:
            W = self.decode(ind)
            P_actual = np.abs(W.conj().T @ Aq).flatten()
            error = np.linalg.norm(P_actual[alpha_idx] - PdM[alpha_idx])
            errors.append(error)
            scores.append(1.0 / (error + 1e-9))
        return np.array(scores), np.array(errors)

    def select_parents(self, fitness_scores):
        probs = fitness_scores / np.sum(fitness_scores)
        indices = np.random.choice(self.pop_size, size=2, p=probs)
        return self.population[indices[0]], self.population[indices[1]]

    def crossover(self, p1, p2):
        beta = np.random.rand()
        child = beta * p1 + (1 - beta) * p2
        return child

    def mutation(self, child):
        if np.random.rand() < self.mutation_rate:
            noise = np.random.normal(0, 0.1, size=child.shape)
            child += noise
        return child

    def run(self, Aq, PdM, alpha_idx, initial_W0=None):
        self.initialize_population(initial_W0)
        best_W = None
        best_error = float('inf')
        
        for gen in range(self.n_generations):
            scores, errors = self.calculate_fitness(Aq, PdM, alpha_idx)
            min_err_idx = np.argmin(errors)
            if errors[min_err_idx] < best_error:
                best_error = errors[min_err_idx]
                best_W = self.decode(self.population[min_err_idx])
            
            # if gen % 50 == 0:
            #     print(f"RCGA Gen {gen}: Best Error = {best_error:.5f}")
            
            new_pop = []
            new_pop.append(self.population[min_err_idx])
            while len(new_pop) < self.pop_size:
                p1, p2 = self.select_parents(scores)
                child = self.crossover(p1, p2)
                child = self.mutation(child)
                new_pop.append(child)
            self.population = np.array(new_pop)
        return best_W

# ------------------ Standard GA (Discrete Complex: Amplitude + Phase) -----------------------

class Standard_GeneticAlgorithm:
    def __init__(self, M, n_bits_phase=5, n_bits_amp=3, pop_size=100, mutation_rate=0.1, n_generations=500):
        """
        GA chuẩn (Rời rạc) hỗ trợ cả Pha và Biên độ
        n_bits_phase: Số bit pha (ví dụ 5 bit = 32 mức)
        n_bits_amp: Số bit biên độ (ví dụ 3 bit = 8 mức)
        """
        self.M = M
        self.pop_size = pop_size
        self.mutation_rate = mutation_rate
        self.n_generations = n_generations
        
        # 1. Tạo Codebook Pha (0 đến 2pi)
        n_levels_phase = 2**n_bits_phase
        phases = np.linspace(0, 2*np.pi, n_levels_phase, endpoint=False)
        
        # 2. Tạo Codebook Biên độ (0.1 đến 1.0)
        # Lưu ý: Không để 0 để tránh tắt hẳn anten
        n_levels_amp = 2**n_bits_amp
        amps = np.linspace(0.1, 1.0, n_levels_amp)
        
        # 3. Kết hợp thành Codebook Phức (Complex Codebook)
        # Tổng số mức = n_levels_phase * n_levels_amp
        self.codebook = []
        for a in amps:
            for p in phases:
                self.codebook.append(a * np.exp(1j * p))
        
        self.codebook = np.array(self.codebook)
        self.n_levels = len(self.codebook) # Kích thước không gian tìm kiếm mỗi gen
        self.population = []

    def initialize_population(self, W0=None):
        # Khởi tạo ngẫu nhiên
        self.population = np.random.randint(0, self.n_levels, (self.pop_size, self.M))
        
        # Hybrid Initialization: Ánh xạ W0 sang Codebook phức
        if W0 is not None:
            # Flatten W0
            w0_flat = W0.flatten()
            w0_indices = np.zeros(self.M, dtype=int)
            
            # Tìm index trong codebook gần với giá trị W0 nhất (Euclidean distance)
            # Cách này bảo toàn cả hướng và biên độ tốt nhất có thể
            for i in range(self.M):
                distances = np.abs(self.codebook - w0_flat[i])
                w0_indices[i] = np.argmin(distances)
            
            # Gán cho 30% dân số đầu
            n_hybrid = int(self.pop_size * 0.3)
            for i in range(n_hybrid):
                if i == 0:
                    self.population[i] = w0_indices
                else:
                    # Biến dị nhẹ: Thay đổi ngẫu nhiên 1 gen
                    mutated = w0_indices.copy()
                    idx_mut = np.random.randint(0, self.M)
                    # Chọn một index ngẫu nhiên khác trong codebook
                    mutated[idx_mut] = np.random.randint(0, self.n_levels)
                    self.population[i] = mutated

    def decode(self, chromosome):
        """Chuyển index thành vector trọng số phức từ Codebook"""
        w = self.codebook[chromosome]
        return w.reshape(self.M, 1)

    def calculate_fitness(self, Aq, PdM, alpha_idx):
        scores = []
        errors = []
        for ind in self.population:
            W = self.decode(ind)
            P_actual = np.abs(W.conj().T @ Aq).flatten()
            error = np.linalg.norm(P_actual[alpha_idx] - PdM[alpha_idx])
            errors.append(error)
            scores.append(1.0 / (error + 1e-9))
        return np.array(scores), np.array(errors)

    def select_parents(self, fitness_scores):
        probs = fitness_scores / np.sum(fitness_scores)
        indices = np.random.choice(self.pop_size, size=2, p=probs)
        return self.population[indices[0]], self.population[indices[1]]

    def crossover(self, p1, p2):
        mask = np.random.rand(self.M) > 0.5
        child = np.where(mask, p1, p2)
        return child

    def mutation(self, child):
        for i in range(self.M):
            if np.random.rand() < self.mutation_rate:
                child[i] = np.random.randint(0, self.n_levels)
        return child

    def run(self, Aq, PdM, alpha_idx, initial_W0=None):
        self.initialize_population(initial_W0)
        best_W = None
        best_error = float('inf')
        
        for gen in range(self.n_generations):
            scores, errors = self.calculate_fitness(Aq, PdM, alpha_idx)
            
            min_err_idx = np.argmin(errors)
            if errors[min_err_idx] < best_error:
                best_error = errors[min_err_idx]
                best_W = self.decode(self.population[min_err_idx])
            
            # In log mỗi 50 gen
            if gen % 50 == 0:
                print(f"Standard GA Gen {gen}: Best Error = {best_error:.5f}")
            
            new_pop = []
            new_pop.append(self.population[min_err_idx]) # Elitism
            
            while len(new_pop) < self.pop_size:
                p1, p2 = self.select_parents(scores)
                child = self.crossover(p1, p2)
                child = self.mutation(child)
                new_pop.append(child)
            
            self.population = np.array(new_pop)
            
        return best_W