class Normalization:
    @staticmethod
    def min_max_normalize(data, new_min=0, new_max=1):
        old_min = min(data)
        old_max = max(data)
        if old_max == old_min:
            return [new_min] * len(data)
        
        normalized = []
        for value in data:
            normalized_val = ((value - old_min) / (old_max - old_min)) * (new_max - new_min) + new_min
            normalized.append(normalized_val)
        return normalized
    
    @staticmethod
    def z_score_normalize(data):
        mean_val = sum(data) / len(data)
        variance = sum((x - mean_val) ** 2 for x in data) / len(data)
        std_dev = variance ** 0.5
        
        if std_dev == 0:
            return [0] * len(data)
        
        return [(x - mean_val) / std_dev for x in data]
    
    @staticmethod
    def decimal_scaling_normalize(data):
        max_abs = max(abs(x) for x in data)
        if max_abs == 0:
            return data
        
        j = 0
        while max_abs >= 1:
            max_abs /= 10
            j += 1
        
        scaling_factor = 10 ** j
        return [x / scaling_factor for x in data]