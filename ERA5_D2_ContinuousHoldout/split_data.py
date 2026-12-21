"""One chronological holdout; reuse physical caches without copying fields."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from model import CHANNELS, LEVELS, SHAPE

SOURCES = ('train', 'val', 'test')


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def inspect(cache, allow_smoke=False):
    manifest = json.loads((cache / 'manifest.json').read_text())
    if manifest.get('smoke_hours_per_year') and not allow_smoke:
        raise ValueError('Synthetic/smoke cache requires explicit permission')
    if tuple(manifest['shape_per_sample']) != SHAPE or sorted(manifest['channel_names']) != sorted(CHANNELS):
        raise ValueError('Unexpected ERA5 shape/channels')
    arrays, timestamps, files = [], [], {}
    for split in SOURCES:
        path = cache / f'{split}.npy'
        fields = np.load(path, mmap_mode='r', allow_pickle=False)
        times = np.load(cache / f'{split}_time.npy', allow_pickle=False)
        if fields.shape != (len(times), *SHAPE) or times.ndim != 1 or times.dtype.kind != 'M' or np.isnat(times).any():
            raise ValueError(f'Invalid {split} cache')
        arrays.append(fields)
        timestamps.append(times.astype('datetime64[ns]'))
        files[split] = {'bytes': path.stat().st_size, 'mtime_ns': path.stat().st_mtime_ns,
                        'shape': list(fields.shape), 'dtype': str(fields.dtype),
                        'time_sha256': digest(cache / f'{split}_time.npy')}
    times = np.concatenate(timestamps)
    if not len(times) or np.any(times[1:] <= times[:-1]):
        raise ValueError('Source caches must be chronological, unique and disjoint')
    if not allow_smoke:
        expected = np.arange(np.datetime64('2018-01-01T00', 'h'), np.datetime64('2022-01-01T00', 'h'))
        if not np.array_equal(times, expected.astype('datetime64[ns]')):
            raise ValueError('Expected complete hourly 2018--2021 coverage')
    return manifest, arrays, times, files


def make_indices(count, seed=42):
    nval = int(np.floor(count * .2 + .5))
    if nval < 1 or nval >= count:
        raise ValueError('Not enough samples')
    start = int(np.random.default_rng(seed).integers(0, count - nval + 1))
    val = np.arange(start, start + nval, dtype=np.int64)
    train = np.concatenate((np.arange(start), np.arange(start + nval, count))).astype(np.int64)
    return train, val


def load_split(cache, split_dir, allow_smoke=False):
    manifest, arrays, times, files = inspect(cache, allow_smoke)
    plan = json.loads((split_dir / 'split_manifest.json').read_text())
    if plan['sources'] != files or plan['source_manifest_sha256'] != digest(cache / 'manifest.json'):
        raise ValueError('Source data metadata changed since split preparation')
    if plan['indices_sha256'] != digest(split_dir / 'indices.npz') or plan['normalization_sha256'] != digest(split_dir / 'normalization.npz'):
        raise ValueError('Split indices or normalization changed')
    with np.load(split_dir / 'indices.npz', allow_pickle=False) as data:
        train, val = data['train'], data['val']
    expected = make_indices(len(times), plan['seed'])
    if not all(np.array_equal(a, b) for a, b in zip((train, val), expected)):
        raise ValueError('Split indices do not match the locked contiguous split')
    with np.load(split_dir / 'normalization.npz', allow_pickle=False) as stats:
        mean, std = stats['mean'], stats['std']
    if mean.shape != (44,) or std.shape != (44,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError('Invalid normalization')
    identity = digest(split_dir / 'split_manifest.json')
    return manifest, arrays, times, train, val, mean, std, identity


class PooledFields(Dataset):
    def __init__(self, arrays, times, rows, channels, mean, std):
        self.arrays = arrays
        self.ends = np.cumsum([len(a) for a in arrays])
        self.rows, self.channels = rows, channels
        self.times = times[rows]
        self.mean, self.std = mean[:, None, None], std[:, None, None]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = int(self.rows[index])
        part = int(np.searchsorted(self.ends, row, side='right'))
        local = row - (int(self.ends[part - 1]) if part else 0)
        field = np.asarray(self.arrays[part][local][self.channels], dtype=np.float32)
        valid = np.isfinite(field)
        above_ground = np.tile(np.array(LEVELS, dtype=np.float32) * 100, 5)
        valid[:40] &= above_ground[:, None, None] <= field[43]
        values = np.where(valid, (field - self.mean) / self.std, 0)
        return torch.from_numpy(values), torch.from_numpy(valid)


def prepare(cache, output, allow_smoke=False):
    if output.exists():
        loaded = load_split(cache, output, allow_smoke)
        print('Verified existing split:', loaded[-1], flush=True)
        return
    manifest, arrays, times, files = inspect(cache, allow_smoke)
    train, val = make_indices(len(times))
    channels = [manifest['channel_names'].index(c) for c in CHANNELS]
    mean, m2, count = np.zeros(44), np.zeros(44), 0
    offset = 0
    for fields in arrays:
        for start in range(0, len(fields), 8):
            local = np.arange(start, min(start + 8, len(fields)))
            local = local[np.isin(local + offset, train, assume_unique=True)]
            if not len(local):
                continue
            values = fields[local][:, channels].transpose(1, 0, 2, 3).reshape(44, -1).astype(np.float64)
            if not np.isfinite(values).all():
                raise ValueError('Nonfinite source values; cannot fit normalization')
            n = values.shape[1]
            block_mean = values.mean(axis=1)
            delta = block_mean - mean
            m2 += ((values - block_mean[:, None]) ** 2).sum(axis=1) + delta ** 2 * count * n / (count + n)
            mean += delta * n / (count + n)
            count += n
        offset += len(fields)
        print(f'Normalization scanned {offset}/{len(times)} hours', flush=True)
    std = np.sqrt(m2 / count)
    if not np.isfinite(std).all() or (std < 1e-6).any():
        raise ValueError('Invalid train-only standard deviation')
    output.mkdir(parents=True, exist_ok=False)
    np.savez(output / 'indices.npz', train=train, val=val)
    np.savez(output / 'normalization.npz', mean=mean.astype(np.float32), std=std.astype(np.float32))
    plan = {'version': 'd2_contiguous_holdout_v1', 'seed': 42, 'validation_fraction_requested': .2,
            'train_hours': len(train), 'validation_hours': len(val), 'total_hours': len(times),
            'validation_start': str(times[val[0]]), 'validation_end': str(times[val[-1]]),
            'validation_selection': 'one seed42 uniformly sampled start; contiguous interval; no reroll',
            'normalization': 'train rows only, physical values over all spatial cells, canonical channel order',
            'boundary_gap_hours': 0, 'independent_test': False, 'initialization': 'random; no legacy weights',
            'sources': files, 'source_manifest_sha256': digest(cache / 'manifest.json'),
            'indices_sha256': digest(output / 'indices.npz'),
            'normalization_sha256': digest(output / 'normalization.npz')}
    (output / 'split_manifest.json').write_text(json.dumps(plan, indent=2) + '\n')
    print(json.dumps(plan, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allow-smoke', action='store_true')
    args = parser.parse_args()
    prepare(args.cache, args.output, args.allow_smoke)
