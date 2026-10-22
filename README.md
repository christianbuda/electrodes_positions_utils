# electrodes_positions_utils
Utilities to place electrodes on a scalp mesh

to install run (in order):

```pip install git+https://github.com/christianbuda/mesh_poisson_disk_sampling git+https://github.com/christianbuda/electrodes_positions_utils```

To use:

```from electrodes_positions.montages import create_standard_montage```

see the examples for more

## Development with Pixi

On Linux, install the locked environment and run the tests:

```sh
pixi install --locked
pixi run test
```

The environment installs this package in editable mode, so code changes are
available immediately. `pixi.lock` records the resolved dependencies; the sampling
library is pinned to a Git commit in `pixi.toml`.
