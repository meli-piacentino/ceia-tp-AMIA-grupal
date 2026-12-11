"""Comparación de QDA usando el Benchmark original de la cátedra."""
import math
import numpy as np
import pandas as pd
from utils.bench import Benchmark
from utils.datasets import label_encode


def compare_qda_models(datasets, MODELS, COMPLEXITY, n_runs=20, warmup=3, mem_runs=5,
                       test_size=0.3, random_state=6553,
                       max_faster_tensor_mib=256):
    """Recibe {nombre: (X, y)}, con observaciones en filas; devuelve DataFrame.

    El límite de FasterQDA se aplica a un solo tensor float64, no a toda la RAM.
    None desactiva el límite. Los modelos omitidos o fallidos conservan su fila.
    """
    if not datasets or not 0 < test_size < 1 or min(n_runs, mem_runs) < 1 or warmup < 0:
        raise ValueError('Revisar datasets, test_size y cantidades de ejecuciones.')
    frames = []
    for name, (X, y) in datasets.items():
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y).reshape(-1, 1)
        if X.ndim != 2 or X.shape[0] != len(y) or not np.isfinite(X).all() or pd.isna(y).any():
            raise ValueError(f'{name}: se requieren X numérico finito e y sin faltantes, con igual número de filas.')
        y = label_encode(y)
        m, p = X.shape
        k = np.unique(y).size
        n = math.ceil(m * test_size)
        tensor_mib = 8 * k * n * n / 1024**2
        print(f'\nDataset: {name} | N={m-n}, n={n}, p={p}, k={k}')
        bench = Benchmark(X, y, n_runs=n_runs, warmup=warmup,
                          mem_runs=mem_runs, test_sz=test_size,
                          rng_seed=random_state, same_splits=True)
        status = {}
        for model in MODELS:
            key = model.__name__
            if key == 'FasterQDA' and max_faster_tensor_mib is not None and tensor_mib > max_faster_tensor_mib:
                status[key] = f'Omitido: tensor estimado {tensor_mib:.1f} MiB'
                continue
            try:
                bench.bench(model)
                status[key] = 'OK'
            except (np.linalg.LinAlgError, MemoryError, ValueError) as exc:
                import tracemalloc
                if tracemalloc.is_tracing():
                    tracemalloc.stop()
                status[key] = f'{type(exc).__name__}: {exc}'
        order = [model.__name__ for model in MODELS]
        df = bench.summary(baseline='QDA') if bench.data else pd.DataFrame()
        df = df.reindex(order).rename_axis('model')
        for col in ['train_median_ms','test_median_ms','train_std_ms','test_std_ms',
                    'train_mem_median_mb','test_mem_median_mb','mean_accuracy',
                    'train_speedup','test_speedup','train_mem_reduction','test_mem_reduction']:
            if col not in df:
                df[col] = np.nan
        df['total_median_ms'] = pd.Series({key: np.median(t[:,0]+t[:,1]) for key,(t,_) in bench.data.items()}, dtype=float)
        df['train_complexity'] = 'O(Np² + kp³ + kN)'
        df['predict_complexity'] = [COMPLEXITY[key][0] for key in order]
        df['space_complexity'] = [COMPLEXITY[key][1] for key in order]
        df['status'] = pd.Series(status)
        df = df.assign(dataset=name, n_samples=m, n_train=m-n, n_test=n,
                       n_features=p, n_classes=k, faster_tensor_mib=tensor_mib)
        frames.append(df.reset_index())
    return pd.concat(frames, ignore_index=True).set_index(['dataset','model'])
