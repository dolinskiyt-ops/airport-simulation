# Імітація стохастичної мережі Петрі з часовими затримками,
# багатоканальними і конфліктними переходами (пріоритет, ймовірність запуску)
import math
import random
from collections import deque

INF = math.inf


class Place:
    def __init__(self, name, tokens=0, track_age=False):
        self.name = name
        self.track_age = track_age     # збирати час перебування маркерів (від моменту їх появи)
        self.tokens = deque([0.0] * tokens)   # маркер - момент його появи в мережі
        self.area = 0.0                # інтеграл кількості маркерів за часом
        self.max = tokens
        self.added = 0                 # скільки маркерів надійшло в позицію
        self.ages = []                 # вік маркерів при виході з позиції

    @property
    def mark(self):
        return len(self.tokens)

    def put(self, items):
        self.tokens.extend(items)
        self.added += len(items)
        if len(self.tokens) > self.max:
            self.max = len(self.tokens)

    def take(self, k, t, warmup):
        items = [self.tokens.popleft() for _ in range(k)]
        if self.track_age:
            self.ages += [t - b for b in items if b >= warmup]
        return items


class Arc:
    def __init__(self, place, weight=1, carry=None):
        self.place = place
        self.weight = weight
        self.carry = carry             # для вихідної дуги: позиція, з якої переносяться маркери


class Transition:
    def __init__(self, name, delay, priority=0, probability=1.0):
        self.name = name
        self.delay = delay             # функція delay(rnd) - часова затримка
        self.priority = priority
        self.probability = probability
        self.ins = []
        self.outs = []
        self.buffer = []               # канали: (момент виходу, перенесені маркери)
        self.area = 0.0                # інтеграл кількості зайнятих каналів
        self.entered = 0               # кількість входів маркерів після перехідного періоду
        self.entered_all = 0           # кількість входів маркерів за весь час

    def add_in(self, place, weight=1):
        self.ins.append(Arc(place, weight))
        return self

    def add_out(self, place, weight=1, carry=None):
        self.outs.append(Arc(place, weight, carry))
        return self

    def active(self):
        # умова запуску: у кожній вхідній позиції маркерів не менше кратності дуги
        return all(a.place.mark >= a.weight for a in self.ins)

    def t_out(self):
        return min(c[0] for c in self.buffer) if self.buffer else INF

    def enter(self, t, rnd, warmup):
        # вхід маркерів у перехід
        taken = {a.place.name: a.place.take(a.weight, t, warmup) for a in self.ins}
        self.buffer.append((t + self.delay(rnd), taken))
        self.entered_all += 1
        if t >= warmup:
            self.entered += 1

    def leave(self, t, rnd):
        # вихід маркерів з каналів, у яких момент виходу збігається з поточним
        ready = [c for c in self.buffer if c[0] <= t]
        self.buffer = [c for c in self.buffer if c[0] > t]
        for _, taken in ready:
            for a in self.outs:
                if a.carry:
                    a.place.put(taken[a.carry])
                else:
                    a.place.put([t] * a.weight)
        return len(ready)


class PetriNet:
    def __init__(self, name, places, transitions):
        self.name = name
        self.places = {p.name: p for p in places}
        self.transitions = {tr.name: tr for tr in transitions}

    def p(self, name):
        return self.places[name]

    def tr(self, name):
        return self.transitions[name]


class PetriSim:
    def __init__(self, net, seed=None):
        self.net = net
        self.rnd = random.Random(seed)
        self.t = 0.0
        self.warmup = 0.0
        self.trace = None              # функція спостереження trace(t), викликається після кожної події
        self.places = list(net.places.values())
        self.transitions = list(net.transitions.values())

    def input(self):
        # вхід маркерів, поки є активні переходи; конфлікт - за пріоритетом, потім за ймовірністю
        while True:
            act = [tr for tr in self.transitions if tr.active()]
            if not act:
                return
            top = max(tr.priority for tr in act)
            act = [tr for tr in act if tr.priority == top]
            if len(act) > 1:
                tr = self.rnd.choices(act, weights=[x.probability for x in act])[0]
            else:
                tr = act[0]
            tr.enter(self.t, self.rnd, self.warmup)

    def output(self):
        # вихід маркерів з переходів у випадковому порядку
        trs = [tr for tr in self.transitions if tr.buffer and tr.t_out() <= self.t]
        self.rnd.shuffle(trs)
        for tr in trs:
            tr.leave(self.t, self.rnd)

    def collect(self, t_next):
        # статистика на інтервалі [t; t_next) тільки після перехідного періоду
        a = max(self.t, self.warmup)
        if t_next > a:
            dt = t_next - a
            for p in self.places:
                p.area += p.mark * dt
            for tr in self.transitions:
                tr.area += len(tr.buffer) * dt

    def run(self, time, warmup=0.0):
        self.warmup = warmup
        self.input()
        while True:
            t_next = min(tr.t_out() for tr in self.transitions)
            if t_next > time:
                self.collect(time)
                self.t = time
                break
            self.collect(t_next)
            if self.t < self.warmup <= t_next:
                # максимум черги рахуємо після перехідного періоду
                for p in self.places:
                    p.max = p.mark
            self.t = t_next
            self.output()
            self.input()
            if self.trace:
                self.trace(self.t)
        return self

    # середні значення після перехідного періоду
    def mean_mark(self, name):
        return self.net.p(name).area / (self.t - self.warmup)

    def mean_busy(self, name):
        return self.net.tr(name).area / (self.t - self.warmup)
