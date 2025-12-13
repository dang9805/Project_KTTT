import numpy as np
from math import pi

# --- IV. Genetic Algorithm Implementation ---

class GeneticAlgorithm:
    def __init__(self, M, population_size=100, mutation_rate=0.1, crossover_rate=0.8, elite_size=2):
        self.M = M  # Số lượng phần tử ăng-ten
        self.pop_size = population_size
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.elite_size = elite_size
        
        # Quần thể ban đầu: Các góc pha ngẫu nhiên từ -pi đến pi
        self.population = np.random.uniform(-pi, pi, (self.pop_size, self.M))

    def calculate_fitness(self, population, Aq, PdM, alpha):
        """
        Tính fitness: Càng khớp với PdM tại các điểm alpha thì fitness càng cao (error càng thấp)
        """
        fitness_scores = []
        errors = []
        
        # Chuẩn bị dữ liệu để tính toán nhanh
        # PdM[alpha] là mục tiêu
        target = PdM[alpha]
        
        for i in range(self.pop_size):
            phases = population[i]
            # Tạo vector trọng số từ pha: W = exp(j * phases)
            W = np.exp(1j * phases).reshape(-1, 1) # M x 1
            
            # Tính mẫu bức xạ: |W^H * Aq|
            # Chỉ tính tại các cột tương ứng với alpha để tiết kiệm thời gian
            Aq_subset = Aq[:, alpha]
            P = np.abs(W.T.conj() @ Aq_subset).flatten()
            
            # Tính sai số (MSE - Mean Squared Error)
            mse = np.mean((P - target)**2)
            
            errors.append(mse)
            # Fitness = 1 / (mse + epsilon) để tránh chia cho 0
            fitness_scores.append(1.0 / (mse + 1e-10))
            
        return np.array(fitness_scores), np.array(errors)

    def selection(self, fitness_scores):
        """Tournament Selection"""
        selected_indices = []
        for _ in range(self.pop_size):
            # Chọn ngẫu nhiên 3 cá thể để đấu
            candidates = np.random.choice(self.pop_size, 3, replace=False)
            # Lấy người có fitness cao nhất trong 3 người
            best_idx = candidates[np.argmax(fitness_scores[candidates])]
            selected_indices.append(best_idx)
        return self.population[selected_indices]

    def crossover(self, parent1, parent2):
        """Uniform Crossover"""
        if np.random.rand() < self.crossover_rate:
            # Tạo mask ngẫu nhiên
            mask = np.random.rand(self.M) > 0.5
            child = np.zeros(self.M)
            child[mask] = parent1[mask]
            child[~mask] = parent2[~mask]
            return child
        return parent1.copy()

    def mutation(self, individual):
        """Gaussian Mutation: Cộng thêm nhiễu nhỏ vào pha"""
        for i in range(self.M):
            if np.random.rand() < self.mutation_rate:
                # Cộng nhiễu Gaussian (mean=0, std=0.1 rad)
                noise = np.random.normal(0, 0.1)
                individual[i] += noise
                
                # Giữ pha trong khoảng [-pi, pi]
                individual[i] = (individual[i] + pi) % (2 * pi) - pi
        return individual

    def solve(self, generations, Aq, PdM, alpha):
        best_solution = None
        best_error = float('inf')
        history = []

        print(f"Bắt đầu chạy GA với {generations} thế hệ...")

        for gen in range(generations):
            # 1. Tính fitness
            fitness_scores, errors = self.calculate_fitness(self.population, Aq, PdM, alpha)
            
            # 2. Theo dõi kết quả tốt nhất
            min_err_idx = np.argmin(errors)
            if errors[min_err_idx] < best_error:
                best_error = errors[min_err_idx]
                best_solution = self.population[min_err_idx].copy()
            
            if gen % 10 == 0:
                print(f"Gen {gen}: Best Error = {best_error:.6f}")
            history.append(best_error)

            # 3. Elitism: Giữ lại những cá thể tốt nhất
            sorted_indices = np.argsort(fitness_scores)[::-1] # Giảm dần
            new_population = [self.population[i] for i in sorted_indices[:self.elite_size]]

            # 4. Tạo thế hệ mới
            parents = self.selection(fitness_scores)
            
            while len(new_population) < self.pop_size:
                # Chọn cha mẹ ngẫu nhiên từ tập đã qua selection
                p1 = parents[np.random.randint(0, self.pop_size)]
                p2 = parents[np.random.randint(0, self.pop_size)]
                
                child = self.crossover(p1, p2)
                child = self.mutation(child)
                new_population.append(child)
            
            self.population = np.array(new_population)

        # Trả về Vector trọng số phức (W) từ pha tốt nhất
        W_best = np.exp(1j * best_solution).reshape(-1, 1)
        return W_best, history