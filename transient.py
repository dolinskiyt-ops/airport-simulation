# Тривалість перехідного періоду і тривалість одного експерименту (формула Т: |yi(T) - yj(T)| < eps)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from airport import Params, build_base
from petri import PetriSim

EPS = 0.6                        # задана точність оцінювання середнього часу очікування, хв
DAYS = 60
N = 5                            # кількість пробних прогонів
checkpoints = [360, 720, 1440, 2880, 7200, 14400, 21600, 28800, 36000, 43200, 57600, 72000, 86400]

curves_w, curves_q, table_w, table_q = [], [], {c: [] for c in checkpoints}, {c: [] for c in checkpoints}
for k in range(N):
    net = build_base(Params())
    sim = PetriSim(net, seed=k + 1)
    P2 = net.p('P2')
    xs, yw, yq = [], [], []
    state = {'i': 0, 'last': 0.0}

    def trace(t, sim=sim, P2=P2, xs=xs, yw=yw, yq=yq, state=state):
        # накопичені середні від моменту 0: час очікування і довжина черги
        if t - state['last'] >= 30 or t >= DAYS * 1440:
            state['last'] = t
            w = sum(P2.ages) / len(P2.ages) if P2.ages else 0.0
            q = P2.area / t
            xs.append(t / 1440)
            yw.append(w)
            yq.append(q)
        while state['i'] < len(checkpoints) and t >= checkpoints[state['i']]:
            c = checkpoints[state['i']]
            table_w[c].append(sum(P2.ages) / len(P2.ages))
            table_q[c].append(P2.area / t)
            state['i'] += 1

    sim.trace = trace
    sim.run(DAYS * 1440, 0.0)
    curves_w.append((xs, yw))
    curves_q.append((xs, yq))

print(f'Накопичене середнє часу очікування контейнера (хв) і довжини черги (контейнерів) від моменту 0, {N} прогонів')
print(f'задана точність eps = {EPS} хв')
print(f'{"момент, хв":>10} | ' + ' '.join(f'{"W" + str(k + 1):>6}' for k in range(N)) + f' | {"розкид W":>8} | '
      + ' '.join(f'{"L" + str(k + 1):>6}' for k in range(N)) + f' | {"розкид L":>8}')
found = None
for c in checkpoints:
    w, q = table_w[c], table_q[c]
    dw, dq = max(w) - min(w), max(q) - min(q)
    print(f'{c:>10} | ' + ' '.join(f'{x:>6.2f}' for x in w) + f' | {dw:>8.3f} | '
          + ' '.join(f'{x:>6.2f}' for x in q) + f' | {dq:>8.3f}')
# найменший момент, починаючи з якого розкид не перевищує eps на всіх наступних контрольних точках
for i, c in enumerate(checkpoints):
    if all(max(table_w[x]) - min(table_w[x]) < EPS for x in checkpoints[i:]):
        found = c
        break
print(f'\nрозкид середнього часу очікування менший за {EPS} хв, починаючи з T = {found} хв ({found / 1440:.0f} діб)')

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for k in range(N):
    ax[0].plot(*curves_q[k], linewidth=1, label=f'прогін {k + 1}')
    ax[1].plot(*curves_w[k], linewidth=1, label=f'прогін {k + 1}')
ax[0].set_xlim(0, 10)
ax[0].set_ylim(30, 75)
ax[0].axvline(1, color='gray', linestyle='--', linewidth=0.8)
ax[0].set_xlabel('модельний час, доби')
ax[0].set_ylabel('середня довжина черги, контейнерів')
ax[0].set_title('Накопичене середнє довжини черги (перші 10 діб)')
ax[1].set_ylim(26, 31)
ax[1].axvline(found / 1440, color='gray', linestyle='--', linewidth=0.8)
ax[1].set_xlabel('модельний час, доби')
ax[1].set_ylabel('середній час очікування, хв')
ax[1].set_title('Накопичене середнє часу очікування')
for a in ax:
    a.legend(fontsize=8)
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig('results/transient.png', dpi=150)
print('графік збережено: results/transient.png')
