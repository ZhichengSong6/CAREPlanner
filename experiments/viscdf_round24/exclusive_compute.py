"""Round24 host lease; every Gazebo/big-offline phase is exclusive."""
from contextlib import contextmanager
from round24_common import allocation as host_allocation
@contextmanager
def allocation(role,parallel_offline=False):
    with host_allocation(role):yield
