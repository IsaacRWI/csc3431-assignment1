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


y0 = [0, 0]
Ae = 50  # 65 middle point
t_span = (0, 100000)
t_eval=np.linspace(t_span[0], t_span[1], 1000)

Ae_values = np.linspace(0, 100, 101)

low_y = [0, 0]
high_y = [0, 500]

final_Ai_low = []
final_Ai_high = []

count = 0
for i in Ae_values:
    count += 1
    print(count)
    low_solution = solve_ivp(
        model,
        t_span,
        low_y,
        args=(i,)
    )

    high_solution = solve_ivp(
        model,
        t_span,
        high_y,
        args=(i,)
    )

    final_Ai_low.append(low_solution.y[0,-1])
    final_Ai_high.append(high_solution.y[0, -1])

print(len(final_Ai_low))
print(len(final_Ai_high))


print("Low initial state:")
print(final_Ai_low[0], final_Ai_low[50], final_Ai_low[100])

print("High initial state:")
print(final_Ai_high[0], final_Ai_high[50], final_Ai_high[100])

print("Final time:", low_solution.t[-1])

plt.figure(figsize=(9, 6))

plt.plot(Ae_values, final_Ai_low, label="Low initial state (0, 0)")
plt.plot(Ae_values, final_Ai_high, label="High initial state (0, 500)")

plt.xlabel("External AHL concentration (Ae)")
plt.ylabel("Final intracellular AHL concentration (Ai)")
plt.title("hysteresis in the LuxI/LuxR circuit")

plt.legend()
plt.grid()
plt.show()
