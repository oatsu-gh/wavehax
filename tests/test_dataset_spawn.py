"""AudioFeatDataset must be usable with spawn workers (Windows default)."""

import pickle
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from wavehax.datasets import AudioFeatDataset
from wavehax.utils import write_hdf5

HOP = 10
SR = 1000
N_FILES = 3
FRAMES = 20


@pytest.fixture
def lists(tmp_path: Path) -> tuple[str, str]:
    """Write tiny audio / feature files and return their list paths."""
    audio, feat = [], []
    rng = np.random.default_rng(0)
    for i in range(N_FILES):
        wav = tmp_path / f'u{i}.wav'
        h5 = tmp_path / f'u{i}.h5'
        sf.write(wav, rng.uniform(-0.5, 0.5, FRAMES * HOP), SR, subtype='PCM_16')
        write_hdf5(h5, 'hmc', rng.normal(size=(FRAMES, 4)).astype('float32'))
        write_hdf5(h5, 'cf0', rng.uniform(100, 200, size=(FRAMES, 1)).astype('float32'))
        audio.append(str(wav))
        feat.append(str(h5))
    (tmp_path / 'a.scp').write_text('\n'.join(audio))
    (tmp_path / 'f.list').write_text('\n'.join(feat))
    return str(tmp_path / 'a.scp'), str(tmp_path / 'f.list')


@pytest.mark.parametrize('allow_cache', [True, False])
def test_dataset_pickle_and_spawn_loader(lists: tuple[str, str], allow_cache: bool) -> None:
    """The dataset pickles and a spawn-context DataLoader iterates it."""
    scaler = StandardScaler()
    scaler.fit(np.zeros((2, 4)))
    ds = AudioFeatDataset(
        sample_rate=SR,
        hop_length=HOP,
        audio_list=lists[0],
        feat_list=lists[1],
        feat_names=['hmc'],
        use_continuous_f0=True,
        scaler={'hmc': scaler},
        allow_cache=allow_cache,
    )
    pickle.dumps(ds)
    loader = DataLoader(
        ds,
        batch_size=None,
        num_workers=2,
        multiprocessing_context='spawn',
        persistent_workers=True,
    )
    for _ in range(2):
        items = list(loader)
        assert len(items) == N_FILES
