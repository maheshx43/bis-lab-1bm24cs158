"""Seven Bio Inspired Systems lab experiments. Run with Python 3.10 or later."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations
import json
from math import dist, exp, gamma, pi, sin, sqrt
from pathlib import Path
from random import Random
from statistics import mean


def genetic_algorithm():
    rng = Random(158)
    width = 5
    population = [rng.randrange(1 << width) for _ in range(20)]

    def fitness(chromosome):
        return chromosome ** 2

    def parent():
        return max(rng.sample(population, 3), key=fitness)

    history = []
    for generation in range(31):
        elite = max(population, key=fitness)
        history.append(fitness(elite))
        if generation == 30:
            break
        next_population = [elite]
        while len(next_population) < len(population):
            left, right = parent(), parent()
            child = left
            if rng.random() < 0.80:
                mask = (1 << rng.randrange(1, width)) - 1
                child = (left & ~mask) | (right & mask)
            for bit in range(width):
                if rng.random() < 0.04:
                    child ^= 1 << bit
            next_population.append(child)
        population = next_population
    return dict(x=elite, chromosome=f"{elite:05b}", fitness=fitness(elite),
                history=history)


def particle_swarm():
    rng = Random(158)
    bounds = [(-15.0, -5.0), (-3.0, 3.0)]

    def bukin(point):
        x, y = point
        return 100 * sqrt(abs(y - 0.01 * x * x)) + 0.01 * abs(x + 10)

    positions = [[rng.uniform(lo, hi) for lo, hi in bounds] for _ in range(40)]
    velocities = [[rng.uniform(-1, 1) for _ in bounds] for _ in positions]
    personal_best = [point[:] for point in positions]
    global_best = min(personal_best, key=bukin)
    history = [bukin(global_best)]
    for step in range(300):
        inertia = 0.9 - 0.5 * step / 299
        for i, point in enumerate(positions):
            for j, (lo, hi) in enumerate(bounds):
                velocity = (inertia * velocities[i][j]
                            + 1.5 * rng.random() * (personal_best[i][j] - point[j])
                            + 1.5 * rng.random() * (global_best[j] - point[j]))
                trial = point[j] + velocity
                point[j] = max(lo, min(hi, trial))
                velocities[i][j] = velocity if lo <= trial <= hi else 0.0
            if bukin(point) < bukin(personal_best[i]):
                personal_best[i] = point[:]
        global_best = min(personal_best, key=bukin)
        history.append(bukin(global_best))
    return dict(x=global_best[0], y=global_best[1], objective=history[-1],
                history=history)


def ant_colony():
    rng = Random(158)
    width, height = 112, 72
    image = []
    for y in range(height):
        for x in range(width):
            foreground = ((x - 38) ** 2 + (y - 40) ** 2 < 22 ** 2
                          or (68 < x < 99 and 15 < y < 53))
            level = 168 if foreground else 65
            value = round(rng.gauss(level, 16))
            image.append(max(0, min(255, value)))
    histogram = [0] * 256
    for value in image:
        histogram[value] += 1

    quality = []
    total = sum(value * count for value, count in enumerate(histogram))
    count_below = sum(histogram[:16])
    sum_below = sum(value * histogram[value] for value in range(16))
    thresholds = list(range(16, 240))
    for threshold in thresholds:
        count_below += histogram[threshold]
        sum_below += threshold * histogram[threshold]
        count_above = len(image) - count_below
        if count_below and count_above:
            lower_mean = sum_below / count_below
            upper_mean = (total - sum_below) / count_above
            difference = lower_mean - upper_mean
            score = count_below * count_above * difference ** 2 / len(image) ** 2
        else:
            score = 0.0
        quality.append(score)

    pheromone = [1.0] * len(thresholds)
    best = 0
    history = []
    for _ in range(40):
        weights = [trail * (score + 1) ** 2
                   for trail, score in zip(pheromone, quality)]
        ants = rng.choices(range(len(thresholds)), weights=weights, k=24)
        best = max([best, *ants], key=quality.__getitem__)
        pheromone = [0.75 * trail for trail in pheromone]
        for ant in ants:
            pheromone[ant] += quality[ant] / 1000
        history.append(quality[best])
    threshold = thresholds[best]
    segmented = [255 if value > threshold else 0 for value in image]
    return dict(threshold=threshold, score=quality[best],
                exact_score=max(quality), foreground=segmented.count(255),
                width=width, height=height, image=image, segmented=segmented,
                history=history)


def cuckoo_search():
    rng = Random(158)

    def sample(size):
        points = []
        for _ in range(size):
            label = rng.randrange(2)
            direction = 2 * label - 1
            values = [rng.gauss(1.2 * direction, 0.9),
                      rng.gauss(0.7 * direction, 0.9)]
            points.append((*values, label))
        return points

    validation = sample(240)
    holdout = sample(400)

    def accuracy(parameters, dataset):
        a, b, offset = parameters
        return mean((a * x + b * y + offset >= 0) == label
                    for x, y, label in dataset)

    def random_nest():
        return [rng.uniform(-3, 3) for _ in range(3)]

    beta = 1.5
    scale_numerator = gamma(1 + beta) * sin(pi * beta / 2)
    scale_denominator = gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2)
    sigma = (scale_numerator / scale_denominator) ** (1 / beta)
    nests = [(accuracy(point, validation), point)
             for point in (random_nest() for _ in range(22))]
    history = []
    for _ in range(30):
        for _, point in nests[:]:
            trial = []
            for value in point:
                numerator = rng.gauss(0, sigma)
                denominator = max(abs(rng.gauss(0, 1)), 1e-12) ** (1 / beta)
                jump = numerator / denominator
                trial.append(max(-3, min(3, value + 0.25 * jump)))
            candidate = accuracy(trial, validation), trial
            target = rng.randrange(len(nests))
            if candidate[0] > nests[target][0]:
                nests[target] = candidate
        nests.sort(key=lambda nest: nest[0], reverse=True)
        for i in range(17, 22):
            point = random_nest()
            nests[i] = accuracy(point, validation), point
        best_score, best_point = max(nests, key=lambda nest: nest[0])
        history.append(best_score)
    return dict(coefficients=best_point, validation=best_score,
                holdout=accuracy(best_point, holdout), history=history)


def grey_wolf():
    rng = Random(158)
    durations = [8, 4, 6, 7, 7, 4, 5, 4, 6, 9]
    machine_count = 3

    def assign(wolf):
        groups = [[] for _ in range(machine_count)]
        for job, coordinate in enumerate(wolf, 1):
            machine = min(machine_count - 1, int(coordinate))
            groups[machine].append(job)
        loads = [sum(durations[job - 1] for job in group) for group in groups]
        return groups, loads

    def makespan(wolf):
        return max(assign(wolf)[1])

    wolves = [[rng.uniform(0, machine_count) for _ in durations]
              for _ in range(48)]
    best = min(wolves, key=makespan)
    history = [makespan(best)]
    for step in range(50):
        leaders = sorted(wolves, key=makespan)[:3]
        coefficient = 2 * (1 - step / 49)
        next_wolves = [best]
        for wolf in wolves[1:]:
            updated = []
            for j, coordinate in enumerate(wolf):
                proposals = []
                for leader in leaders:
                    a = coefficient * (2 * rng.random() - 1)
                    c = 2 * rng.random()
                    distance = abs(c * leader[j] - coordinate)
                    proposals.append(leader[j] - a * distance)
                updated.append(max(0, min(machine_count, mean(proposals))))
            next_wolves.append(updated)
        wolves = next_wolves
        best = min(wolves, key=makespan)
        history.append(makespan(best))
    groups, loads = assign(best)
    lower_bound = -(-sum(durations) // machine_count)
    return dict(durations=durations, groups=groups, loads=loads,
                makespan=max(loads), lower_bound=lower_bound, history=history)


def cellular_tsp():
    rng = Random(158)
    cities = [(10, 20), (19, 13), (29, 10), (30, 60),
              (42, 40), (51, 20), (70, 9), (62, 39)]

    def length(tour):
        return sum(dist(cities[a], cities[b])
                   for a, b in zip(tour, (*tour[1:], tour[0])))

    grid_width = 4
    cells = [tuple(rng.sample(range(len(cities)), len(cities)))
             for _ in range(grid_width ** 2)]
    history = [min(map(length, cells))]

    def update(task):
        index, (i, j) = task
        row, col = divmod(index, grid_width)
        neighbors = [(row, col), (row - 1, col), (row + 1, col),
                     (row, col - 1), (row, col + 1)]
        local = [cells[(r % grid_width) * grid_width + c % grid_width]
                 for r, c in neighbors]
        best = min(local, key=length)
        candidate = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
        return min(best, candidate, key=length)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for _ in range(60):
            moves = [sorted(rng.sample(range(len(cities)), 2)) for _ in cells]
            cells = list(pool.map(update, enumerate(moves)))
            history.append(min(map(length, cells)))
    best = min(cells, key=length)
    first = best.index(0)
    tour = best[first:] + best[:first]
    candidates = permutations(range(1, len(cities)))
    optimum = min(length((0, *route)) for route in candidates)
    return dict(cities=cities, route=[i + 1 for i in (*tour, tour[0])],
                length=length(tour), exact_length=optimum, history=history)


def gene_expression():
    rng = Random(158)
    bounds = [(0.5, 1.6), (2.0, 4.0), (0.05, 0.6)]
    times = [i / 20 for i in range(201)]

    def express(chromosome, t):
        amplitude, angular_frequency, damping = chromosome
        return amplitude * exp(-damping * t) * sin(angular_frequency * t)

    target = [express([1.1, 3.0, 0.23], t) for t in times]

    def error(chromosome):
        return mean((express(chromosome, t) - value) ** 2
                    for t, value in zip(times, target))

    population = [[rng.uniform(lo, hi) for lo, hi in bounds] for _ in range(36)]
    history = []
    for generation in range(50):
        ranked = sorted(((error(genes), genes) for genes in population),
                        key=lambda item: item[0])
        best_error, best = ranked[0]
        history.append(best_error)
        if generation == 49:
            break
        elite = [genes for _, genes in ranked[:8]]
        population = elite[:2]
        while len(population) < 36:
            left, right = rng.sample(elite, 2)
            split = rng.randrange(1, 3) if rng.random() < 0.85 else 3
            child = left[:split] + right[split:]
            mutation_scale = 0.12 * (0.96 ** generation)
            for i, (lo, hi) in enumerate(bounds):
                if rng.random() < 0.35:
                    mutated = child[i] + rng.gauss(0, mutation_scale)
                    child[i] = max(lo, min(hi, mutated))
            population.append(child)
    return dict(parameters=best, mse=best_error, history=history, times=times,
                target=target, fitted=[express(best, t) for t in times])


EXPERIMENTS = (
    genetic_algorithm, particle_swarm, ant_colony, cuckoo_search,
    grey_wolf, cellular_tsp, gene_expression,
)
SERIES = {"history", "image", "segmented", "times", "target", "fitted"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", nargs="?", type=int, choices=range(1, 8))
    parser.add_argument("--json", type=Path, metavar="PATH", help="Save full results")
    args = parser.parse_args()
    selected = [args.program] if args.program else range(1, 8)
    results = {}
    for number in selected:
        experiment = EXPERIMENTS[number - 1]
        result = experiment()
        results[number] = result
        print(f"Program {number} - {experiment.__name__.replace('_', ' ').title()}")
        for key, value in result.items():
            if key not in SERIES:
                print(f"  {key.replace('_', ' ')}: {value}")
    if args.json:
        args.json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
