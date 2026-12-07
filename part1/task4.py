import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

kI = 4
KI = 1e5
lambdaI = 0.2
kR = [0.05, 0.1, 0.2]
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


final_Ai_high = []
plt.figure(figsize=(9, 6))

count = 0
for i in kR:
    kR = i
    final_Ai_low = []
    for j in Ae_values:
        count += 1
        print(count)
        low_solution = solve_ivp(
            model,
            t_span,
            low_y,
            args=(j,)
        )

        final_Ai_low.append(low_solution.y[0,-1])

    plt.plot(
        Ae_values,
        final_Ai_low,
        label=f"kR = {i}"
    )

plt.xlabel("External AHL concentration (Ae)")
plt.ylabel("Final intracellular AHL concentration (Ai)")
plt.title("Effect of kR on the activation threshold")
plt.legend()
plt.grid()
plt.show()

