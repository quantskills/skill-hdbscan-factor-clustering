"""Train-only graph, density and exemplar clustering."""
import warnings

import numpy as np
from sklearn.cluster import AffinityPropagation, HDBSCAN
from sklearn.exceptions import ConvergenceWarning

from curve_runtime import Result, correlation_distance, pca_embedding


def configure(method, parser):
    if method in ('leiden', 'markov'):
        parser.add_argument('--similarity-threshold', type=float, default=0.5)
    if method == 'leiden':
        parser.add_argument('--resolution', type=float, default=1.0)
    if method == 'markov':
        parser.add_argument('--inflation', type=float, default=2.0)
        parser.add_argument('--max-iter', type=int, default=100)
    if method == 'hdbscan':
        parser.add_argument('--min-cluster-size', type=int, default=5)
        parser.add_argument('--min-samples', type=int)
    if method == 'affinity_propagation':
        parser.add_argument('--preference', type=float, help='Default: median off-diagonal Train similarity')
        parser.add_argument('--damping', type=float, default=0.8)


def similarity_graph(distance, threshold):
    if not 0 <= threshold <= 1:
        raise ValueError('similarity-threshold must be in [0, 1]')
    sim = 1 - distance
    graph = np.where((sim >= threshold) & (sim > 0), sim, 0.0)
    np.fill_diagonal(graph, 0)
    return graph


def mcl(graph, inflation, max_iter):
    prune, tol = 1e-6, 1e-7
    walk = graph + np.eye(len(graph))
    walk /= walk.sum(axis=0)
    for i in range(1, max_iter + 1):
        expanded = (walk @ walk) ** inflation
        expanded /= expanded.sum(axis=0)
        keep = expanded.argmax(axis=0)
        weight = expanded[keep, np.arange(len(walk))].copy()
        expanded[expanded < prune] = 0
        expanded[keep, np.arange(len(walk))] = weight
        expanded /= expanded.sum(axis=0)
        delta = np.abs(expanded - walk).max()
        walk = expanded
        if delta <= tol:
            break
    else:
        raise ValueError('MCL did not converge; no partition emitted')
    attractors = np.flatnonzero(walk.diagonal() > prune)
    if not len(attractors) or (walk[attractors].max(axis=0) <= 0).any():
        raise ValueError('MCL attractors do not cover the factor graph')
    # Attractors with identical support describe the same community (e.g. a symmetric clique).
    support = {}
    for j in attractors:
        key = tuple(np.flatnonzero(walk[j] > 0))
        support.setdefault(key, []).append(j)
    mass = np.stack([walk[group].sum(axis=0) for group in support.values()])
    return mass.argmax(axis=0), walk, i


def fit_graph(method, data, k, args):
    n = len(data.names)
    if method == 'hdbscan':
        if not 2 <= args.min_cluster_size <= n:
            raise ValueError(f'min-cluster-size must be between 2 and {n}')
        if args.min_samples is not None and not 1 <= args.min_samples <= n:
            raise ValueError(f'min-samples must be between 1 and {n}')
        x = pca_embedding(data, args.random_state)
        model = HDBSCAN(min_cluster_size=args.min_cluster_size, min_samples=args.min_samples,
                        cluster_selection_method='eom', allow_single_cluster=False, n_jobs=1, copy=True).fit(x)
        return Result(model.labels_, dict(min_cluster_size=args.min_cluster_size,
                      min_samples=(args.min_cluster_size if args.min_samples is None else args.min_samples),
                      pca_components=x.shape[1], cluster_selection_method='eom', copy=True,
                      noise_policy='retain assignment -1; no representative (including all-noise)'),
                      embedding=x, fields={'membership_probability': model.probabilities_})
    distance = correlation_distance(data)
    if method == 'affinity_propagation':
        sim = -distance**2
        pref = args.preference if args.preference is not None else float(np.median(sim[np.triu_indices(n, 1)]))
        if not np.isfinite(pref) or not 0.5 <= args.damping < 1:
            raise ValueError('preference must be finite; damping must be in [0.5, 1)')
        with warnings.catch_warnings(record=True) as issued:
            warnings.simplefilter('always', ConvergenceWarning)
            model = AffinityPropagation(affinity='precomputed', preference=pref, damping=args.damping,
                                        max_iter=500, convergence_iter=30, random_state=args.random_state).fit(sim)
        if any(issubclass(w.category, ConvergenceWarning) for w in issued) or not len(model.cluster_centers_indices_):
            raise ValueError('Affinity Propagation did not converge to exemplars')
        centers = model.cluster_centers_indices_
        return Result(model.labels_, dict(similarity='negative squared correlation distance', preference=pref,
                      preference_source='explicit' if args.preference is not None else 'Train off-diagonal median',
                      damping=args.damping, max_iter=500, convergence_iter=30, iterations=int(model.n_iter_)),
                      distance=distance, forced=dict(enumerate(centers)), rule='actual AP exemplar; 80/20 diagnostic only',
                      arrays={'affinity': sim, 'exemplar_indices': centers})
    graph = similarity_graph(distance, args.similarity_threshold)
    degree = np.count_nonzero(graph, axis=1)
    params = dict(similarity_threshold=args.similarity_threshold, graph='positive weighted, undirected',
                  singleton_policy='retain singleton including isolates')
    arrays = {'train_graph': graph}
    if method == 'leiden':
        import igraph
        import leidenalg
        if not np.isfinite(args.resolution) or args.resolution <= 0:
            raise ValueError('resolution must be positive and finite')
        ii, jj = np.nonzero(np.triu(graph, 1))
        g = igraph.Graph(n=n, edges=list(zip(ii.tolist(), jj.tolist())), directed=False)
        g.es['weight'] = graph[ii, jj].tolist()
        if len(ii):
            fit = leidenalg.find_partition(g, leidenalg.RBConfigurationVertexPartition, weights='weight',
                                           resolution_parameter=args.resolution, seed=args.random_state, n_iterations=-1)
            labels = np.asarray(fit.membership, dtype=int)
            labels[degree == 0] = labels.max() + 1 + np.arange(np.count_nonzero(degree == 0))
        else:
            labels = np.arange(n)
        params.update(resolution=args.resolution, objective='RBConfiguration', iterations='until stable')
    elif method == 'markov':
        if not np.isfinite(args.inflation) or args.inflation <= 1 or args.max_iter < 1:
            raise ValueError('inflation must be finite and greater than one; max-iter must be positive')
        labels, walk, iterations = mcl(graph, args.inflation, args.max_iter)
        params.update(inflation=args.inflation, max_iter=args.max_iter, iterations=iterations, expansion=2,
                      pruning=1e-6, tolerance=1e-7, self_loop=1.0, overlaps='greatest attractor-group mass')
        arrays['markov_matrix'] = walk
    else:
        raise ValueError(f'Unknown graph method {method}')
    _, labels = np.unique(labels, return_inverse=True)
    return Result(labels, params, distance=distance, arrays=arrays, fields={'graph_degree': degree})
