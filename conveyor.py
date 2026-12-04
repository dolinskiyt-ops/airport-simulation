# Модифікована система: вантаження через конвеєри, load_time хв на контейнер
from dataclasses import replace
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from airport import Params, build_conveyor
from petri import PetriSim
from common import TIME, WARMUP, RUNS, run_many, avg

period = TIME - WARMUP


def capacity(p):
    # пропускна здатність парку літаків, контейнерів за хвилину:
    # кожен літак за цикл (вантаження + рейс) перевозить свою місткість
    small = p.small_count * p.small_capacity / (p.small_capacity * p.load_time + p.flight_mean)
    large = p.large_count * p.large_capacity / (p.large_capacity * p.load_time + p.flight_mean)
    return small + large


def header(name):
    print(f'{name:>22} | {"C":>5} | {"вивез./хв":>9} | {"очік. сер.":>10} {"макс.":>8} | {"черга сер.":>10} '
          f'{"в кінці":>7} | {"рейс м.":>7} {"рейс в.":>7} {"вант. м.":>8} {"вант. в.":>8} | {"зав. конв.":>10}')


def row(name, p, res):
    print(f'{name:>22} | {capacity(p):>5.3f} | {avg(res, "shipped") / period:>9.3f} | {avg(res, "wait_mean"):>10.1f} '
          f'{avg(res, "wait_max"):>8.1f} | {avg(res, "queue_mean"):>10.1f} {avg(res, "queue_end"):>7.0f} | '
          f'{avg(res, "util_small"):>7.3f} {avg(res, "util_large"):>7.3f} {avg(res, "loading_small"):>8.3f} '
          f'{avg(res, "loading_large"):>8.3f} | {avg(res, "conveyor_util"):>10.3f}')


base = Params(load_time=1.0)
groups = [
    ('1. Кількість конвеєрів K (3 малих і 2 великих літаки, 1 хв/конт.)', 'K',
     [(str(k), replace(base, conveyors=k)) for k in (1, 2, 3, 4, 5)]),
    ('2. Чотири малі літаки (1 хв/конт.)', 'K',
     [(str(k), replace(base, small_count=4, conveyors=k)) for k in (2, 3, 4)]),
    ('3. П\'ять малих літаків (1 хв/конт.)', 'K',
     [(str(k), replace(base, small_count=5, conveyors=k)) for k in (2, 3, 4)]),
    ('4. Швидший конвеєр (3 малих і 2 великих літаки)', 'вантаж., хв; K',
     [('0.75; 3', replace(base, load_time=0.75, conveyors=3))]
     + [(f'0.5; {k}', replace(base, load_time=0.5, conveyors=k)) for k in (2, 3, 4)]),
    ('Для порівняння - базова система без часу вантаження', 'система', [('базова', Params())]),
]


def anova(title, items):
    # однофакторний дисперсійний аналіз: q значень фактора, p прогонів у кожному
    q, pr = len(items), RUNS
    ys = [[r['wait_mean'] for r in res] for _, res in items]
    means = [sum(y) / pr for y in ys]
    total = sum(means) / q
    d_f = pr * sum((m - total) ** 2 for m in means) / (q - 1)
    d_r = sum((v - m) ** 2 for y, m in zip(ys, means) for v in y) / (q * (pr - 1))
    F = d_f / d_r
    F_cr = stats.f.ppf(0.95, q - 1, q * (pr - 1))
    print(f'\n{title}')
    print('  ' + ', '.join(f'{name}: {m:.2f} хв' for (name, _), m in zip(items, means)))
    print(f'  факторна дисперсія {d_f:.3f}, залишкова {d_r:.3f}, F = {F:.2f}, F кр = {F_cr:.2f} ({q - 1}; {q * (pr - 1)})'
          f' -> вплив ' + ('значущий' if F > F_cr else 'незначущий'))


# варіанти для графіка довжини черги
variants = [('3 малих, K = 1', replace(base, conveyors=1)),
            ('3 малих, K = 3', replace(base, conveyors=3)),
            ('4 малих, K = 3', replace(base, small_count=4, conveyors=3)),
            ('0.5 хв/конт., K = 2', replace(base, load_time=0.5, conveyors=2))]


def main():
    print(f'Модифікована система, час моделювання {TIME:.0f} хв, перехідний період {WARMUP:.0f} хв, {RUNS} прогонів')
    print('C - пропускна здатність парку літаків, контейнерів/хв (надходить 2 контейнери/хв); очікування - у хв')
    print('рейс, вант. - частка часу, яку літак проводить у рейсі і на конвеєрі; зав. конв. - завантаженість конвеєрів')
    allres = run_many([p for _, _, rows in groups for _, p in rows])
    found = {}
    i = 0
    for title, name, rows in groups:
        print(f'\n{title}')
        header(name)
        for value, p in rows:
            found[(title[0], value)] = allres[i]
            row(value, p, allres[i])
            i += 1

    print('\nДисперсійний аналіз впливу кількості конвеєрів на середній час очікування (стійкі варіанти)')
    anova('Вантаження 0.5 хв/конт., фактор K = 2, 3, 4', [(f'K = {k}', found[('4', f'0.5; {k}')]) for k in (2, 3, 4)])
    anova('П\'ять малих літаків, фактор K = 3, 4', [(f'K = {k}', found[('3', str(k))]) for k in (3, 4)])
    anova('Чотири малі літаки, фактор K = 3, 4', [(f'K = {k}', found[('2', str(k))]) for k in (3, 4)])

    # довжина черги в часі (один прогін)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for name, p in variants:
        sim = PetriSim(build_conveyor(p), seed=1)
        xs, ys = [], []

        def trace(t, P2=sim.net.p('P2'), xs=xs, ys=ys):
            if not xs or t / 1440 - xs[-1] >= 20 / 1440:
                xs.append(t / 1440)
                ys.append(P2.mark)

        sim.trace = trace
        sim.run(TIME, 0.0)
        ax.plot(xs, ys, linewidth=1, label=name)
    ax.set_yscale('symlog', linthresh=100)
    ax.set_xlabel('модельний час, доби')
    ax.set_ylabel('довжина черги, контейнерів')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig('results/conveyor_queue.png', dpi=150)
    print('\nграфік збережено: results/conveyor_queue.png')


if __name__ == '__main__':
    main()
