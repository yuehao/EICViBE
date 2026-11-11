# EICViBE

EICViBE is a virtual beam environment for the EIC's accelerators, starting with the electron injector
complex (EIN). It keeps a machine as a folder of files that people edit (lattice, names, power supplies,
operating settings), computes its optics and tracks its beam with Xsuite or TrackPad, runs it as a
virtual accelerator whose BPMs read like a real machine's, and shows all of it in a web viewer and in
Jupyter notebooks.

## Install

You need [uv](https://docs.astral.sh/uv/) and Node.js; TrackPad also needs Julia
([juliaup](https://github.com/JuliaLang/juliaup)).

```sh
git clone https://github.com/yuehao/EICViBE.git
cd EICViBE
uv sync                                      # Python 3.14, Xsuite, TrackPad's bridge, the web server, Jupyter
(cd web && npm install && npm run build)     # the viewer's pages and the notebooks' widgets
```

Run the commands below with `uv run` in the checkout, or activate `.venv` first.

**Engines.** Xsuite is ready after `uv sync`. TrackPad installs its Julia packages
(`src/eicvibe/juliapkg.json`) into `.venv/julia_env` the first time it is used, and starts Julia
in about half a minute each time a process first uses it. It uses all cores by default
(`EICVIBE_TRACKPAD_THREADS` to choose). Reach it through EICViBE (`engine("trackpad")`, or the
notebook helpers), not by importing `juliacall` yourself: that can make Julia re-resolve its
environment.

## A machine folder

Everything starts from a machine folder (ADR 0005): `machine.yaml`, one file per branch in `lattice/`,
`naming.yaml`, `devices/`, `settings/<mode>.yaml`, `routes.yaml`, `ramps/`, `pulses/` and `beams/`.
People edit these files and review them in version control; `build/` is generated. `pulses/` holds a
ring's pulsed kickers, the programs that inject a bunch into it and extract one (ADR 0019); `eicvibe
pulses FOLDER --solve` finds their kicks to each program's aim. `import.yaml` is the folder's import
recipe (ADR 0020): which design file makes which branch, how they join, and what the design files leave
out, each with its source. The package itself holds no machine's facts.

```sh
uv run eicvibe import /path/to/EIN/machine          # import the design files by its import.yaml
uv run eicvibe check /path/to/EIN/machine            # load it and report problems
uv run eicvibe build /path/to/EIN/machine            # check, then write build/
```

Running the import again shows what the design files would change, and writes only with `--write`.

## The viewer

```sh
uv run eicvibe-web --demo --open                     # a small made-up machine, with a ring and a route running
uv run eicvibe-web /path/to/EIN/machine --open       # your machine
```

The viewer is at <http://localhost:8000/>. It shows the floor plan; the lattice strip of the chosen
branch or route with its optics (Xsuite or TrackPad, at any fidelity, with the design's settings or an
operating mode's); a table of the elements; and an inspector with each element's parameters,
devices and PV names. A saved edit to the machine's files shows on the next request. The address bar
always holds the view, so a link shows a colleague the same element. The full guide is in
[web/README.md](web/README.md).

| Option | What it does |
| --- | --- |
| `--port 8001` | another port (default 8000) |
| `--runs DIR` | also show the BPM data of virtual runs in `DIR` (the Orbit and Check tabs) |
| `--va STATE` | also run the virtual accelerator, keeping its state in `STATE` (below) |
| `--ai MODEL`, `--no-ai` | the local model (Ollama) for the ✦ Ask and Explain buttons, or none |
| `--host 0.0.0.0` | let others on the network connect; reading needs no login, so only on a trusted network |

### The virtual accelerator

```sh
uv run eicvibe-web /path/to/EIN/machine --va va-state --open
```

The first start makes the user `admin` and prints its password once. Operators and administrators
manage the virtual machines (a ring tracked turn after turn, or a route shot after shot), their
settings, the users and the logs on `/admin.html`, which the viewer does not link to. In the viewer,
choose a machine in the top bar: the inspector shows its setpoints and the Orbit tab its BPMs. Looking
needs no login; the first change asks for one, and every change is logged with its user and reason.
"Sandbox" makes a copy of a machine to try things on without disturbing others.

Accounts, from the console, while the server runs:

```sh
uv run eicvibe-va add-user va-state alice --role physicist   # viewer, physicist, operator or admin; prints a password
uv run eicvibe-va token va-state alice                       # a token for the notebook client
uv run eicvibe-va log va-state --limit 20                    # the latest changes
```

### Virtual runs without the service

```sh
uv run eicvibe-virtual ring /path/to/EIN/machine --branch rcs --out runs/rcs-1 --kick-x 1e-4
uv run eicvibe-web /path/to/EIN/machine --runs runs --open
uv run eicvibe-virtual export runs/rcs-1 rcs-1.h5            # its turn-by-turn BPM data, HDF5 (or SDDS)
```

## Notebooks

```sh
uv run jupyter lab
```

Or use VS Code with the checkout's `.venv` as the kernel. `eicvibe.notebook` puts the library and the
helpers that every notebook needs in one namespace:

```python
import eicvibe.notebook as ev

m = ev.machine("/path/to/EIN/machine")       # the machine, shown as a table of its branches
rcs = ev.optics(m, "rcs", engine="xsuite")    # a branch's optics, as the viewer computes them
ev.plot_optics(rcs, m, s=(0, 200))            # beta and dispersion under the elements (matplotlib)
ev.table(rcs, m)                              # the same, an element a row (pandas)
ev.OpticsView(m, "rcs", result=rcs)           # the viewer's own optics view, interactive

with ev.session(m, "rcs", engine="trackpad") as s:   # an engine's session: orbits and tracking
    orbit = s.orbit(ev.OrbitRequest())

run = ev.start_ring(m, "rcs", "runs/rcs-1")   # a virtual ring tracking in the background
tbt = run.history.turn_by_turn()              # its BPMs' latest turns
ev.tune(tbt, "x")
run.stop()

va = ev.Client()                              # the virtual accelerator (EICVIBE_URL, EICVIBE_TOKEN)
```

- The engines run in worker processes of their own, never in the kernel, so the kernel stays free while
  they compute. Code from a notebook run as a script needs `if __name__ == "__main__":`.
- The views (`OpticsView`, `FloorView`, `OrbitView`, `ev.chart`) need `npm run build` in `web/`.
- Examples are in [notebooks/](notebooks/README.md): an RCS ramp, an orbit correction through the virtual
  accelerator, BPM data written to a file and analysed, the BAR with radiation (`Ex01_bar`), and merging
  linac bunches in the BAR (`Ex02_bar_merging`). They read the machine folder from `EICVIBE_MACHINE`.

## Other commands

| Command | What it does |
| --- | --- |
| `eicvibe check / build FOLDER` | check a machine folder; write its `build/` |
| `eicvibe-web` | the viewer, and with `--va` the virtual accelerator |
| `eicvibe-va` | the virtual accelerator's users, tokens and logs |
| `eicvibe-virtual ring / route / show / export` | run a virtual ring or route and read its BPM data |
| `eicvibe-engine serve` | an engine on another computer, reached through ssh (ADR 0015) |

## Tests

```sh
uv run pytest
(cd web && npm test)
```

## Design

The decisions behind EICViBE, one subject each, are in [docs/adr/](docs/adr/): the lattice model
(0001), machine files (0005), engines (0006), BPM data and virtual rings (0007), the virtual accelerator
(0008), notebooks (0016) and the rest.
