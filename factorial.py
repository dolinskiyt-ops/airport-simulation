# Повний факторний експеримент 2^3 з моделлю аеропорту
# відгук y - середній час очікування контейнера, хв
# x1 - кількість малих літаків (3; 4), x2 - кількість великих літаків (2; 3),
# x3 - середній час рейсу, хв (150; 180)
import itertools
from dataclasses import replace
from scipy import stats
from airport import Params
from common import TIME, RUNS, run_many

ALPHA = 0.05
levels = {'x1': (3, 4), 'x2': (2, 3), 'x3': (150.0, 180.0)}
m = RUNS
plan = list(itertools.product((-1, 1), repeat=3))   # кодовані рівні
N = len(plan)


def main():
    print('Повний факторний експеримент 2^3, відгук - середній час очікування контейнера, хв')
    print('x1 - малих літаків (3; 4), x2 - великих літаків (2; 3), x3 - середній час рейсу (150; 180) хв')
    print(f'у кожній точці {m} прогонів по {TIME:.0f} хв\n')
    ps = []
    for x1, x2, x3 in plan:
        p = replace(Params(),
                    small_count=levels['x1'][(x1 + 1) // 2],
                    large_count=levels['x2'][(x2 + 1) // 2],
                    flight_mean=levels['x3'][(x3 + 1) // 2])
        ps.append(replace(p, flight_min=p.flight_mean - 60, flight_max=p.flight_mean + 60))

    # окремі випадкові числа для кожної точки плану (незалежні досліди)
    Y = [[r['wait_mean'] for r in res] for res in run_many(ps, m, seeds=[100 * (i + 1) for i in range(N)])]
    means = [sum(y) / m for y in Y]
    variances = [sum((v - mu) ** 2 for v in y) / (m - 1) for y, mu in zip(Y, means)]
    print('Матриця планування і результати')
    print(f'{"N":>2} | {"x1":>3} {"x2":>3} {"x3":>3} | {"y мін.":>7} {"y макс.":>7} | {"y сер.":>7} {"s^2":>7}')
    for i, (row, y) in enumerate(zip(plan, Y)):
        print(f'{i + 1:>2} | {row[0]:>3} {row[1]:>3} {row[2]:>3} | {min(y):>7.2f} {max(y):>7.2f} | '
              f'{means[i]:>7.3f} {variances[i]:>7.4f}')

    # 1. Однорідність дисперсій - критерій Кохрена
    f1, f2 = m - 1, N
    G = max(variances) / sum(variances)
    F_c = stats.f.ppf(1 - ALPHA / f2, f1, (f2 - 1) * f1)
    G_cr = F_c / (F_c + f2 - 1)
    print(f'\nКритерій Кохрена: G = {G:.4f}, G кр = {G_cr:.4f} -> дисперсії '
          + ('однорідні' if G < G_cr else 'неоднорідні'))

    # 2. Коефіцієнти регресії з усіма взаємодіями
    names = ['b0', 'b1', 'b2', 'b3', 'b12', 'b13', 'b23', 'b123']
    cols = [[1, x1, x2, x3, x1 * x2, x1 * x3, x2 * x3, x1 * x2 * x3] for x1, x2, x3 in plan]
    b = [sum(cols[i][j] * means[i] for i in range(N)) / N for j in range(N)]

    # 3. Значущість коефіцієнтів - критерій Стьюдента
    s2 = sum(variances) / N                 # дисперсія відтворюваності
    sb = (s2 / (N * m)) ** 0.5
    f3 = N * (m - 1)
    t_cr = stats.t.ppf(1 - ALPHA / 2, f3)
    print(f'\nКоефіцієнти регресії (кодовані фактори), критерій Стьюдента: t кр = {t_cr:.3f} (f = {f3})')
    significant = []
    for name, bj in zip(names, b):
        t = abs(bj) / sb
        sig = t > t_cr
        if sig:
            significant.append(name)
        print(f'  {name:>4} = {bj:>8.4f}   t = {t:>8.2f}   ' + ('значущий' if sig else 'незначущий'))
    terms = {'b0': '', 'b1': 'x1', 'b2': 'x2', 'b3': 'x3', 'b12': 'x1x2', 'b13': 'x1x3', 'b23': 'x2x3', 'b123': 'x1x2x3'}
    eq = ' '.join(f'{"+" if b[names.index(n)] >= 0 else "-"} {abs(b[names.index(n)]):.3f}{terms[n]}' for n in significant)
    print('\nРівняння регресії зі значущими коефіцієнтами:')
    print('  y = ' + eq.lstrip('+ '))

    # 4. Адекватність - критерій Фішера
    d = len(significant)
    y_hat = [sum(b[names.index(n)] * cols[i][names.index(n)] for n in significant) for i in range(N)]
    if N > d:
        s2_ad = m / (N - d) * sum((yh - mu) ** 2 for yh, mu in zip(y_hat, means))
        F = s2_ad / s2
        F_cr = stats.f.ppf(1 - ALPHA, N - d, f3)
        print(f'\nКритерій Фішера: F = {F:.3f}, F кр = {F_cr:.3f} -> рівняння '
              + ('адекватне' if F < F_cr else 'неадекватне'))
    else:
        print('\nУсі коефіцієнти значущі (d = N): рівняння точно відтворює середні значення відгуку')

    # індекс кореляції рівняння регресії (за середніми в точках плану)
    y_bar = sum(means) / N
    R = (1 - sum((yh - mu) ** 2 for yh, mu in zip(y_hat, means)) / sum((mu - y_bar) ** 2 for mu in means)) ** 0.5
    print(f'Індекс кореляції R = {R:.4f}')

    # 5. Дисперсійний аналіз (вплив кожного фактора і взаємодії)
    print('\nДисперсійний аналіз')
    print(f'{"джерело":>10} | {"SS":>10} {"f":>3} {"MS":>10} {"F":>9} {"p":>8} | {"частка SS":>9}')
    ss_err = sum((v - mu) ** 2 for y, mu in zip(Y, means) for v in y)
    ss_effects = [(names[j], N * m * b[j] ** 2) for j in range(1, N)]
    ss_total = sum(s for _, s in ss_effects) + ss_err
    for name, ss in ss_effects:
        F = ss / (ss_err / f3)
        pv = 1 - stats.f.cdf(F, 1, f3)
        print(f'{terms[name]:>10} | {ss:>10.3f} {1:>3} {ss:>10.3f} {F:>9.1f} {pv:>8.4f} | {ss / ss_total:>9.3f}')
    print(f'{"похибка":>10} | {ss_err:>10.3f} {f3:>3} {ss_err / f3:>10.4f} {"":>9} {"":>8} | {ss_err / ss_total:>9.3f}')
    print(f'{"разом":>10} | {ss_total:>10.3f} {N * m - 1:>3}')


if __name__ == '__main__':
    main()
