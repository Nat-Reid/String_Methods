import numpy as np

DIMENSION = 2
WELL_SHIFT = np.array([0.75, 1.5])
WELL_STRETCH = np.array([2, 0.4])


N_WAVES = 8

NOISE_AMPLITUDES = np.full(N_WAVES, 0.15)
NOISE_FREQUENCIES = np.random.default_rng(43).normal(
    2, 5, (N_WAVES, DIMENSION)
)
NOISE_PHASES = np.random.default_rng(43).uniform(
    0, 2*np.pi, N_WAVES
)




DELTA = 0.01
SPRING_LENGTH = np.sqrt((0.02**2)*DIMENSION)*1.2 #allow for stretching of path
SPRING_CONSTANT = 200
BENDING_CONSTANT = 10