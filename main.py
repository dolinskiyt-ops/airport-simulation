# Базова модель: статистичні характеристики часу очікування і завантаженості літаків,
# ідентифікація закону розподілу часу очікування за критерієм хі-квадрат
import random
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from airport import Params, simulate
from common import TIME, WARMUP, RUNS

p = Params()
print('Базова модель вантажного аеропорту (мережа Петрі)')
print(f'контейнери кожні {p.arrival_interval} хв; малі літаки: {p.small_count} x {p.small_capacity}, '
      f'великі: {p.large_count} x {p.large_capacity}; рейс N({p.flight_mean:.0f}; {p.flight_dev:.0f}) '
      f'у межах [{p.flight_min:.0f}; {p.flight_max:.0f}] хв')
print(f'час моделювання {TIME:.0f} хв, перехідний період {WARMUP:.0f} хв, {RUNS} прогонів\n')

keys = [('wait_mean', 'середній час очікування, хв', 2), ('wait_std', 'СКВ часу очікування, хв', 2),
        ('wait_min', 'мінімальний час очікування, хв', 2), ('wait_max', 'максимальний час очікування, хв', 2),
        ('queue_mean', 'середня довжина черги, конт.', 2), ('queue_max', 'максимальна довжина черги, конт.', 0),
        ('util_small', 'завантаженість малих літаків', 3), ('util_large', 'завантаженість великих літаків', 3),
        ('flights_small', 'рейсів малих літаків', 0), ('flights_large', 'рейсів великих літаків', 0),
        ('shipped', 'вивезено контейнерів', 0)]
res = []
sample = []
rnd = random.Random(2026)
for k in range(RUNS):
    sim, r = simulate(p, k + 1, TIME, WARMUP)
    res.append(r)
    sample += rnd.sample(r['waits'], 25)     # випадкова вибірка для перевірки закону розподілу
    del r['waits']

t_cr = stats.t.ppf(0.975, RUNS - 1)
print(f'{"характеристика":<34} | {"середнє":>9} | {"мін.":>9} | {"макс.":>9} | {"+/- (0.95)":>10}')
for key, name, d in keys:
    v = [r[key] for r in res]
    m = sum(v) / RUNS
    s = (sum((x - m) ** 2 for x in v) / (RUNS - 1)) ** 0.5
    print(f'{name:<34} | {m:>9.{d}f} | {min(v):>9.{d}f} | {max(v):>9.{d}f} | {t_cr * s / RUNS ** 0.5:>10.3f}')
print('(мін., макс. - найменше і найбільше значення серед прогонів; +/- - половина довірчого інтервалу)')

# ідентифікація закону розподілу: 25 випадкових значень з кожного прогону
x = np.array(sample)
n = len(x)
a, b = 0.0, 69.5                      # межі можливих значень: (140 - 1) * 0.5 = 69.5 хв
m, v = x.mean(), x.var(ddof=1)
mu, var = (m - a) / (b - a), v / (b - a) ** 2
alpha = mu * (mu * (1 - mu) / var - 1)
beta = (1 - mu) * (mu * (1 - mu) / var - 1)
# суміш двох рівномірних законів: U(0; 39.5) з вагою 1 - w і U(0; 69.5) з вагою w,
# вага w - за методом моментів: m = (1 - w) * 39.5 / 2 + w * 69.5 / 2
w = (m - 39.5 / 2) / (69.5 / 2 - 39.5 / 2)


class Mixture:
    def cdf(self, t):
        return (1 - w) * np.clip(t / 39.5, 0, 1) + w * np.clip(t / 69.5, 0, 1)

    def pdf(self, t):
        return (1 - w) * ((t >= 0) & (t <= 39.5)) / 39.5 + w * ((t >= 0) & (t <= 69.5)) / 69.5


edges = np.linspace(a, b, 11)
obs, _ = np.histogram(x, bins=edges)
cands = [('рівномірний [0; 69.5]', stats.uniform(a, b - a), 0),
         (f'нормальний ({m:.2f}; {x.std(ddof=1):.2f})', stats.norm(m, x.std(ddof=1)), 2),
         (f'експоненціальний ({m:.2f})', stats.expon(0, m), 1),
         (f'бета ({alpha:.3f}; {beta:.3f}) на [0; 69.5]', stats.beta(alpha, beta, a, b - a), 2),
         (f'суміш U(0; 39.5) і U(0; 69.5), w = {w:.3f}', Mixture(), 1)]
print(f'\nІдентифікація закону розподілу часу очікування, вибірка n = {n}')
print(f'середнє {m:.2f} хв, СКВ {x.std(ddof=1):.2f} хв, мін. {x.min():.2f}, макс. {x.max():.2f}; 10 інтервалів по 6.95 хв')
print('спостережувані частоти: ' + ' '.join(str(o) for o in obs))
print(f'{"гіпотеза":<40} | {"хі-квадрат":>10} | {"f":>3} | {"кр. зн.":>7} | висновок')
for name, dist, k in cands:
    c = dist.cdf(edges)
    c[0], c[-1] = 0.0, 1.0
    exp = n * np.diff(c)
    chi = ((obs - exp) ** 2 / exp).sum()
    f = len(obs) - 1 - k
    cr = stats.chi2.ppf(0.95, f)
    print(f'{name:<40} | {chi:>10.2f} | {f:>3} | {cr:>7.2f} | ' + ('приймається' if chi < cr else 'відхиляється'))

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
xs = np.linspace(a, b, 300)
ax[0].hist(x, bins=edges, density=True, color='#9db7d5', edgecolor='black', linewidth=0.6, label='вибірка')
ax[0].plot(xs, Mixture().pdf(xs), color='black', label='суміш рівномірних')
ax[0].plot(xs, stats.norm(m, x.std(ddof=1)).pdf(xs), color='gray', linestyle='--', label='нормальний')
ax[0].set_xlabel('час очікування, хв')
ax[0].set_ylabel('щільність, 1/хв')
ax[0].set_title('Гістограма відносних частот')
ax[0].legend(fontsize=9)
xx = np.sort(x)
ax[1].step(xx, np.arange(1, n + 1) / n, where='post', color='#4a7ab5', label='емпірична')
ax[1].plot(xs, Mixture().cdf(xs), color='black', label='суміш рівномірних')
ax[1].set_xlabel('час очікування, хв')
ax[1].set_ylabel('F(t)')
ax[1].set_title('Функція розподілу')
ax[1].legend(fontsize=9)
for g in ax:
    g.grid(alpha=0.3)
fig.tight_layout()
fig.savefig('results/wait_distribution.png', dpi=150)
print('\nграфіки збережено: results/wait_distribution.png')
