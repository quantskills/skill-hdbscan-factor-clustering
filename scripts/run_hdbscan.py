#!/usr/bin/env python3
from functools import partial
from curve_runtime import run_curve
from graph_methods import configure, fit_graph

if __name__ == '__main__':
    run_curve('hdbscan', partial(fit_graph, 'hdbscan'), partial(configure, 'hdbscan'), variable=True)
