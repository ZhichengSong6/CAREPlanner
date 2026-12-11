"""Run the previously qualified static checks with isolated Round33 receipts."""
from common33 import OUT, R32, save
import static29


def redirect(path, value):
    save(OUT/path.relative_to(R32),value)


def run():
    if static29.OUT!=R32:
        raise RuntimeError('Unexpected static authority')
    static29.save=redirect
    receipt=static29.run()
    if not receipt['qualified'] or len(receipt['rows'])!=16:
        raise RuntimeError('Static 16-configuration validation failed')


if __name__=='__main__':
    run()
