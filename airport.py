# Модель вантажного аеропорту (завдання № 17) на основі стохастичної мережі Петрі
#
# Базова модель - мережа з переходами T1..T5, вантаження миттєве.
# Модифікація - вантаження конвеєрами по load_time хв на контейнер,
# фрагмент мережі з конвеєром повторюється conveyors разів.
# Одиниця модельного часу - 1 хв.
from dataclasses import dataclass
from petri import Place, Transition, PetriNet, PetriSim


@dataclass
class Params:
    arrival_interval: float = 0.5      # інтервал між контейнерами, хв
    small_count: int = 3               # кількість малих літаків
    small_capacity: int = 80
    large_count: int = 2               # кількість великих літаків
    large_capacity: int = 140
    flight_mean: float = 180.0         # час рейсу туди й назад, хв
    flight_dev: float = 60.0
    flight_min: float = 120.0
    flight_max: float = 240.0
    load_time: float = 0.0             # час вантаження одного контейнера, хв (0 - миттєво)
    conveyors: int = 1                 # кількість конвеєрів


def flight_time(rnd, p):
    # нормальний розподіл, обмежений [flight_min; flight_max]: значення поза межами відкидаються
    while True:
        x = rnd.gauss(p.flight_mean, p.flight_dev)
        if p.flight_min <= x <= p.flight_max:
            return x


def const(v):
    return lambda rnd: v


def build_base(p):
    # мережа Петрі базової моделі (рисунок 2.1)
    P1 = Place('P1', 1)                          # генератор контейнерів
    P2 = Place('P2', track_age=True)             # контейнери на складі
    P3 = Place('P3', p.small_count)              # малі літаки в аеропорту
    P4 = Place('P4')                             # малий літак вилетів
    P5 = Place('P5', p.large_count)              # великі літаки в аеропорту
    P6 = Place('P6')                             # великий літак вилетів
    P7 = Place('P7')                             # вивезено контейнерів
    flight = lambda rnd: flight_time(rnd, p)
    T1 = Transition('T1', const(p.arrival_interval)).add_in(P1).add_out(P1).add_out(P2)
    T2 = Transition('T2', const(0.0), priority=1).add_in(P2, p.small_capacity).add_in(P3) \
        .add_out(P4).add_out(P7, p.small_capacity)
    T3 = Transition('T3', flight).add_in(P4).add_out(P3)
    T4 = Transition('T4', const(0.0), priority=0).add_in(P2, p.large_capacity).add_in(P5) \
        .add_out(P6).add_out(P7, p.large_capacity)
    T5 = Transition('T5', flight).add_in(P6).add_out(P5)
    return PetriNet('airport', [P1, P2, P3, P4, P5, P6, P7], [T1, T2, T3, T4, T5])


def build_conveyor(p):
    # мережа Петрі модифікованої системи (рисунок 2.2), фрагмент конвеєра k = 1..K
    P1 = Place('P1', 1)
    P2 = Place('P2')
    P3 = Place('P3', p.small_count)              # малі літаки в аеропорту
    P6 = Place('P6')                             # малий літак вилетів
    P7 = Place('P7', p.large_count)              # великі літаки в аеропорту
    P10 = Place('P10')                           # великий літак вилетів
    flight = lambda rnd: flight_time(rnd, p)
    places = [P1, P2, P3, P6, P7, P10]
    trs = [Transition('T1', const(p.arrival_interval)).add_in(P1).add_out(P1).add_out(P2),
           Transition('T5', flight).add_in(P6).add_out(P3),
           Transition('T9', flight).add_in(P10).add_out(P7)]
    for k in range(1, p.conveyors + 1):
        C = Place(f'P11.{k}', 1)                 # конвеєр k вільний
        S = Place(f'P4.{k}')                     # малий літак на конвеєрі k
        SL = Place(f'P5.{k}', track_age=True)    # контейнери, завантажені в малий літак
        L = Place(f'P8.{k}')                     # великий літак на конвеєрі k
        LL = Place(f'P9.{k}', track_age=True)    # контейнери, завантажені у великий літак
        places += [C, S, SL, L, LL]
        load = const(p.load_time)
        trs += [
            Transition(f'T2.{k}', const(0.0), priority=2).add_in(P3).add_in(C).add_out(S),
            Transition(f'T3.{k}', load, priority=0).add_in(P2).add_in(S).add_out(S).add_out(SL, carry='P2'),
            Transition(f'T4.{k}', const(0.0), priority=3).add_in(SL, p.small_capacity).add_in(S)
            .add_out(P6).add_out(C),
            Transition(f'T6.{k}', const(0.0), priority=1).add_in(P7).add_in(C).add_out(L),
            Transition(f'T7.{k}', load, priority=0).add_in(P2).add_in(L).add_out(L).add_out(LL, carry='P2'),
            Transition(f'T8.{k}', const(0.0), priority=3).add_in(LL, p.large_capacity).add_in(L)
            .add_out(P10).add_out(C),
        ]
    return PetriNet('airport-conveyor', places, trs)


def simulate(p, seed=None, time=43200.0, warmup=1440.0, trace=None):
    conv = p.load_time > 0
    net = build_conveyor(p) if conv else build_base(p)
    sim = PetriSim(net, seed)
    sim.trace = trace
    sim.run(time, warmup)
    return sim, results(sim, p)


def results(sim, p):
    net = sim.net
    conv = p.load_time > 0
    K = p.conveyors if conv else 0
    if conv:
        waits = []
        for k in range(1, K + 1):
            waits += net.p(f'P5.{k}').ages + net.p(f'P9.{k}').ages
        fs, fl = 'T5', 'T9'
    else:
        waits = net.p('P2').ages
        fs, fl = 'T3', 'T5'
    n = len(waits)
    mean = sum(waits) / n if n else 0.0
    std = (sum((w - mean) ** 2 for w in waits) / (n - 1)) ** 0.5 if n > 1 else 0.0
    ns, nl = p.small_count, p.large_count
    r = {
        'shipped': n,
        'wait_mean': mean,
        'wait_std': std,
        'wait_min': min(waits) if n else 0.0,
        'wait_max': max(waits) if n else 0.0,
        'queue_mean': sim.mean_mark('P2'),
        'queue_max': net.p('P2').max,
        'queue_end': net.p('P2').mark,
        'util_small': sim.mean_busy(fs) / ns if ns else 0.0,
        'util_large': sim.mean_busy(fl) / nl if nl else 0.0,
        'flights_small': net.tr(fs).entered,
        'flights_large': net.tr(fl).entered,
        'loading_small': 0.0, 'loading_large': 0.0, 'conveyor_util': 0.0,
        'waits': waits,
    }
    if conv:
        r['loading_small'] = sum(sim.mean_mark(f'P4.{k}') + sim.mean_busy(f'T3.{k}') for k in range(1, K + 1)) / ns if ns else 0.0
        r['loading_large'] = sum(sim.mean_mark(f'P8.{k}') + sim.mean_busy(f'T7.{k}') for k in range(1, K + 1)) / nl if nl else 0.0
        r['conveyor_util'] = sum(sim.mean_busy(f'T3.{k}') + sim.mean_busy(f'T7.{k}') for k in range(1, K + 1)) / K
        departed = sum(p.small_capacity * net.tr(f'T4.{k}').entered_all + p.large_capacity * net.tr(f'T8.{k}').entered_all
                       for k in range(1, K + 1))
        inside = sum(net.p(f'P5.{k}').mark + net.p(f'P9.{k}').mark + len(net.tr(f'T3.{k}').buffer)
                     + len(net.tr(f'T7.{k}').buffer) for k in range(1, K + 1))
    else:
        departed = net.p('P7').mark
        inside = 0
    # баланс: надійшло контейнерів = вивезено + на складі + на конвеєрах і в літаках під вантаженням
    r['balance'] = net.p('P2').added == departed + net.p('P2').mark + inside
    return r


def replicate(p, runs, time=43200.0, warmup=1440.0, seed0=1):
    # повторні прогони з різними початковими значеннями генератора
    return [simulate(p, seed0 + k, time, warmup)[1] for k in range(runs)]


def average(res, key):
    return sum(r[key] for r in res) / len(res)
