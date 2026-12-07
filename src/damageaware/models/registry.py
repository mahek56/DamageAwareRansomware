from damageaware.models.bag import Bag
from damageaware.models.cnn import CNN
from damageaware.models.gru import GRU
from damageaware.models.lenproc import LenProc
from damageaware.models.transformer import Transformer

MODELS = {'bag': Bag, 'gru': GRU, 'cnn': CNN, 'transformer': Transformer, 'lenproc': LenProc}
EXT = {'bag': 'npz', 'gru': 'pt', 'cnn': 'pt', 'transformer': 'pt', 'lenproc': 'npz'}


def model_path(models_dir, name, seed): return f'{models_dir}/{name}_seed{seed}.{EXT[name]}'


def load(models_dir, name, seed): return MODELS[name].load(model_path(models_dir, name, seed))
