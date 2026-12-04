# Верифікація моделі: на кожному етапі змінюється один параметр, середнє RUNS прогонів
from dataclasses import replace
from airport import Params
from common import TIME, WARMUP, RUNS, run_many, avg

base = Params()
period = TIME - WARMUP
stages = [
    ('Етап 1. Інтервал між контейнерами, хв', 'інтервал',
     [(v, replace(base, arrival_interval=v)) for v in (0.5, 0.6, 0.75, 1.0)]),
    ('Етап 2. Середній час рейсу, хв (межі: середнє +/- 60 хв)', 'час рейсу',
     [(int(v), replace(base, flight_mean=v, flight_min=v - 60, flight_max=v + 60)) for v in (150.0, 180.0, 210.0, 240.0)]),
    ('Етап 3. Кількість малих літаків', 'малих літаків',
     [(v, replace(base, small_count=v)) for v in (2, 3, 4, 5)]),
    ('Етап 4. Кількість великих літаків', 'великих літаків',
     [(v, replace(base, large_count=v)) for v in (1, 2, 3, 4)]),
    # тести: 10 малих - літак завжди є, очікування (80 - 1) * 0.5 / 2 = 19.75 хв, максимум 39.5 хв;
    # тільки великі літаки - (140 - 1) * 0.5 / 2 = 34.75 хв, максимум 69.5 хв
    ('Етап 5. Тестові випадки з відомим результатом', 'тест',
     [('10 малих', replace(base, small_count=10)), ('0 малих, 5 вел.', replace(base, small_count=0, large_count=5))]),
]


def main():
    print(f'Верифікація моделі, час моделювання {TIME:.0f} хв, перехідний період {WARMUP:.0f} хв, середнє {RUNS} прогонів')
    print('Літтл - відношення середньої черги до добутку інтенсивності надходження на середній час очікування (має бути 1)')
    print('баланс - надійшло контейнерів = вивезено + на складі (у всіх прогонах)')

    allres = run_many([p for _, _, rows in stages for _, p in rows])
    i = 0
    for title, name, rows in stages:
        print(f'\n{title}')
        print(f'{name:>16} | {"очік. сер.":>10} {"макс.":>7} | {"черга сер.":>10} | {"зав. малих":>10} '
              f'{"зав. вел.":>9} | {"вивезено/хв":>11} | {"Літтл":>7} | {"баланс":>6}')
        for value, p in rows:
            res = allres[i]
            i += 1
            lam = 1 / p.arrival_interval
            little = avg(res, 'queue_mean') / (lam * avg(res, 'wait_mean'))
            balance = all(r['balance'] for r in res)
            print(f'{str(value):>16} | {avg(res, "wait_mean"):>10.2f} {avg(res, "wait_max"):>7.2f} | '
                  f'{avg(res, "queue_mean"):>10.2f} | {avg(res, "util_small"):>10.3f} {avg(res, "util_large"):>9.3f} | '
                  f'{avg(res, "shipped") / period:>11.3f} | {little:>7.4f} | {str(balance):>6}')


if __name__ == '__main__':
    main()
