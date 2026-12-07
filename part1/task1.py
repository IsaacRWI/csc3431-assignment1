import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

kI = 4
KI = 1e5
lambdaI = 0.2
kR = 0.1
KR = 4e7
lambdaR = 8e-4
gamma = 0.4
delta = 2e-4

def model(t, y, Ae):
    Ai, R = y
    D = (Ai * R)**2

    dAi_dt = ((kI * D) / (KI + D)) + lambdaI + gamma * (Ae - Ai)
    dR_dt = (kR * D / (KR + D)) + lambdaR - delta * R

    return [dAi_dt, dR_dt]

print(model((0,100000), [0,0], 50))