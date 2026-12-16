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

def equilibrium(t, y, Ae):
    derivatives = model(t, y, Ae)
    tolerance = 1e-5
    return max(abs(derivatives[0]), abs(derivatives[1])) - tolerance

equilibrium.terminal = True
equilibrium.direction = -1

print(model((0,100000), [0,0], 50))

y0 = [0, 0]
Ae = 64  # above 63 will trigger
t_span = (0, 10000000)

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
    events=equilibrium,
    rtol=1e-9,
    atol=1e-11
)
print("Equilibrium value:", equilibrium(solution.t[-1], solution.y[:, -1], Ae))

print(solution)

time = solution.t
Ai = solution.y[0]
R = solution.y[1]

plt.plot(time, R)

plt.xlabel("Time (seconds)")
plt.ylabel("LuxR concentration")
plt.title(f"LuxR concentration over time (Ae={Ae}m/cell)")

plt.show()