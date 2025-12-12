def calculate_tour_distance(tour, distance_matrix):
    total_distance = 0
    for i in range(len(tour)):
        from_city = tour[i]
        to_city = tour[(i + 1) % len(tour)]
        total_distance += distance_matrix[from_city][to_city]
    return total_distance