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

y0 = [0, 0]
Ae = 75  # 65 middle point
t_span = (0, 100000)
t_eval=np.linspace(t_span[0], t_span[1], 1000)

Ae_values = np.linspace(0, 100, 101)

low_y = [0, 0]
high_y = [0, 500]

final_Ai_low = []
final_Ai_high = []

solution = solve_ivp(
    model,
    t_span,
    y0,
    args=(Ae,),
    t_eval=t_eval
)

print(solution)

time = solution.t
Ai = solution.y[0]
R = solution.y[1]

plt.plot(time, R)

plt.xlabel("Time (seconds)")
plt.ylabel("LuxR concentration")
plt.title("LuxR concentration over time")

plt.show()