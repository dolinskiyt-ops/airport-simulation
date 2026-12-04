# Спільні умови проведення одного експерименту (визначені в transient.py і runs.py)
import multiprocessing
from airport import replicate

TIME = 43200.0      # час моделювання, хв (30 діб)
WARMUP = 1440.0     # перехідний період, статистика за який не враховується, хв (1 доба)
RUNS = 20           # кількість повторних прогонів


def _job(args):
    p, runs, seed0 = args
    res = replicate(p, runs, TIME, WARMUP, seed0)
    for r in res:
        del r['waits']
    return res


def run_many(params, runs=RUNS, seeds=None):
    # прогони для списку варіантів параметрів, варіанти виконуються паралельно
    seeds = seeds or [1] * len(params)
    # кожен варіант - в окремому процесі (паралельне виконання)
    with multiprocessing.get_context('spawn').Pool() as pool:
        return pool.map(_job, [(p, runs, s) for p, s in zip(params, seeds)])


def avg(res, key):
    return sum(r[key] for r in res) / len(res)
