from alg.fedavg import fedavg
from alg.fedwsl import fedwsl
from alg.fedprox import fedprox
from alg.fedbn import fedbn
from alg.base import base
from alg.fedap import fedap
from alg.metafed import metafed
# from alg.expert import expert
from alg.focal_fedavg import focal_fedavg
# from alg.fedgrab import fedgrab
from alg.fedib import fedib
from alg.feddyn import feddyn
from alg.fedntd import fedntd
from alg.fednova import fednova
from alg.fedphp import fedphp
from alg.FedFed import fedfed
# from alg.fedme import fedme
from alg.fedrep import fedrep
from alg.dispfl import dispfl
# from alg.fedme_no import fedme_no
from alg.fed_cvae import fed_cvae
from alg.FedPGP import FedPGP
from alg.fedlerngene import fedlearn
# from alg.fed_cau import fed_causal
# from alg.fed_cauvae import fed_cauvae

ALGORITHMS = [
    'fedavg',
    'fedwsl',
    'fedprox',
    'fedbn',
    'base',
    'fedap',
    # 'metafed',
    'focal_fedavg',
    # 'fedgrab',
    # 'expert',
    'fedib',
    'feddyn',
    'fedntd',
    'fednova',
    'fedphp',
    'fedfed',
    'fedme',
    'fedrep',
    'dispfl',
    'fedme_no',
    'fed_cvae',
    'fedlearn'
]


def get_algorithm_class(algorithm_name):
    """Return the algorithm class with the given name."""
    if algorithm_name not in globals():
        raise NotImplementedError(
            "Algorithm not found: {}".format(algorithm_name))
    return globals()[algorithm_name]
