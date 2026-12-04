# Кількість повторних прогонів за нерівністю Чебишева: p = sigma^2 / (eps^2 (1 - beta))
import math
from airport import Params, replicate
from common import TIME, WARMUP

BETA = 0.95                     # довірча ймовірність
PILOT = 20                      # пробні прогони
targets = [('wait_mean', 'середній час очікування, хв', 0.3),
           ('util_small', 'завантаженість малих літаків', 0.01),
           ('util_large', 'завантаженість великих літаків', 0.01)]

res = replicate(Params(), PILOT, TIME, WARMUP, seed0=1001)
print(f'Пробні прогони: {PILOT}, час моделювання {TIME:.0f} хв, перехідний період {WARMUP:.0f} хв, beta = {BETA}')
print(f'{"вихідна змінна":<32} | {"середнє":>8} | {"sigma":>7} | {"eps":>6} | {"p":>4}')
need = 0
for key, name, eps in targets:
    v = [r[key] for r in res]
    m = sum(v) / len(v)
    s = (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5
    p = math.ceil(s ** 2 / (eps ** 2 * (1 - BETA)))
    need = max(need, p)
    print(f'{name:<32} | {m:>8.3f} | {s:>7.4f} | {eps:>6} | {p:>4}')
print(f'\nнеобхідна кількість прогонів: {need}')

# точність, яку забезпечує прийнята кількість прогонів RUNS
from common import RUNS
print(f'прийнято RUNS = {RUNS}, точність оцінювання при цьому:')
for key, name, _ in targets:
    v = [r[key] for r in res]
    m = sum(v) / len(v)
    s = (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5
    print(f'  {name:<32} eps = {s / math.sqrt(RUNS * (1 - BETA)):.4f}')
