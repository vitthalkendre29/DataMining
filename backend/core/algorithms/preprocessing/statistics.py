import math

class Statistics:
    @staticmethod
    def mean(data):
        return sum(data) / len(data)
    
    @staticmethod
    def median(data):
        sorted_data = sorted(data)
        n = len(sorted_data)
        if n % 2 == 0:
            return (sorted_data[n//2 - 1] + sorted_data[n//2]) / 2
        return sorted_data[n//2]
    
    @staticmethod
    def mode(data):
        frequency = {}
        for value in data:
            frequency[value] = frequency.get(value, 0) + 1
        max_freq = max(frequency.values())
        return [k for k, v in frequency.items() if v == max_freq]
    
    @staticmethod
    def variance(data):
        mean_val = Statistics.mean(data)
        return sum((x - mean_val) ** 2 for x in data) / len(data)
    
    @staticmethod
    def standard_deviation(data):
        return math.sqrt(Statistics.variance(data))
    
    @staticmethod
    def range_val(data):
        return max(data) - min(data)