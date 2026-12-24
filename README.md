# EICViBE

EICViBE is a virtual beam environment for the EIC's accelerators, starting with the electron injector
complex (EIN). With it you can:

- **describe a machine** as a folder of plain files that people edit and review: lattice, names, power
  supplies, operating settings;
- **compute its optics and track its beam** with Xsuite or TrackPad;
- **run it as a virtual accelerator** whose BPMs read like a real machine's;
- **look at all of it** in a web viewer and in Jupyter notebooks.

## Quick start

You need [uv](https://docs.astral.sh/uv/) and Node.js.

```sh
git clone https://github.com/yuehao/EICViBE.git
cd EICViBE
uv sync                                      # Python 3.14 and everything EICViBE needs
(cd web && npm install && npm run build)     # the viewer's pages and the notebooks' widgets
uv run eicvibe-web --demo --open             # the viewer, on a small made-up machine
```

The viewer opens at <http://localhost:8000/> with a demo ring and a route running. Once that works,
point the same commands at your own machine folder.

Every command below is run with `uv run` in the checkout (or activate `.venv` first and drop `uv run`).

### Engines

| Engine | Setup |
| --- | --- |
| Xsuite | ready after `uv sync` |
| TrackPad | also needs Julia ([juliaup](https://github.com/JuliaLang/juliaup)); it installs its Julia packages into `.venv/julia_env` on first use |

TrackPad takes about half a minute to start Julia each time a process first uses it, and uses all
cores unless `EICVIBE_TRACKPAD_THREADS` says otherwise. Reach it through EICViBE (`engine("trackpad")`
or the notebook helpers), not by importing `juliacall` yourself, which can make Julia re-resolve its
environment.

## The machine folder

Everything starts from a machine folder. People edit its files and review them in version control; the
package itself holds no machine's facts.

| In the folder | What it holds |
| --- | --- |
| `machine.yaml` | the machine and its branches |
| `lattice/` | one file per branch |
| `naming.yaml`, `devices/` | names, power supplies, diagnostics (a BPM's acquisitions are in `devices/diagnostics.yaml`) |
| `settings/<mode>.yaml` | the settings of each operating mode |
| `routes.yaml` | the paths a beam takes through the branches, and the operating mode a path has, if any |
| `ramps/`, `pulses/`, `beams/` | energy ramps, pulsed kickers with their injection and extraction programs, beams |
| `tasks/` | commissioning tasks, one simulation each |
| `import.yaml` | the import recipe: which design file makes which branch, and what the design files leave out |
| `sources.yaml` | where the engineering data are recorded, outside the folder: workbooks, documents, tools, and each component's records in them |
| `build/` | generated; do not edit |

```sh
uv run eicvibe import FOLDER            # import the design files by import.yaml
uv run eicvibe check FOLDER             # load the folder and report problems
uv run eicvibe build FOLDER             # check, then write build/
uv run eicvibe pulses FOLDER --solve    # find the kicks of the pulse programs
uv run eicvibe sources FOLDER           # what each source gives, and which numbers have none
```

Running `import` again shows what the design files would change; it writes only with `--write` (the lattice)
or `--modes` (the operating modes the recipe takes from design files).

A route with a `mode` is always shown and run with that mode's settings, unless you choose another;
`design` means the lattice's own settings.

The folder keeps the engineering numbers the beam or a check needs, each with a reference to where it is
recorded, and links to the rest. A source can also be an engineering tool: `eicvibe sources FOLDER --ask NAME`
runs it, as your computer's `~/.config/eicvibe/tools.yaml` says how, and compares its numbers with the
folder's ([ADR 0024](docs/adr/0024-linked-engineering-data.md)).

## The viewer

```sh
uv run eicvibe-web FOLDER --open
```

The viewer shows:

- the floor plan;
- the lattice of the chosen branch or route with its optics, from either engine, with the design's
  settings or an operating mode's;
- a table of the elements;
- an inspector with each element's parameters, devices and PV names.

A saved edit to the machine's files shows on the next request. The address bar always holds the view,
so a link shows a colleague the same element. The full guide is in [web/README.md](web/README.md).

| Option | What it does |
| --- | --- |
| `--port 8001` | another port (default 8000) |
| `--runs DIR` | also show the BPM data of virtual runs in `DIR` (the Orbit and Check tabs) |
| `--va STATE` | also run the virtual accelerator, keeping its state in `STATE` (next section) |
| `--ai MODEL`, `--no-ai` | the local model (Ollama) for the ✦ Ask and Explain buttons, or none |
| `--host 0.0.0.0` | let others on the network connect; reading needs no login, so only on a trusted network |

## The virtual accelerator

```sh
uv run eicvibe-web FOLDER --va va-state --open
```

This adds virtual machines to the viewer: a ring tracked turn after turn, or a route shot after shot.
Choose one in the top bar; the inspector shows its setpoints and the Orbit tab its BPMs.

- **Looking needs no login.** The first change asks for one, and every change is logged with its user
  and reason.
- **Sandbox** makes a copy of a machine to try things on without disturbing others.
- **The first start** makes the user `admin` and prints its password once.
- **Operators and administrators** manage the machines, their settings, the users and the logs on
  `/admin.html`, which the viewer does not link to.

Accounts are managed from the console while the server runs:

```sh
uv run eicvibe-va add-user va-state alice --role physicist   # viewer, physicist, operator or admin; prints a password
uv run eicvibe-va token va-state alice                       # a token for the notebook client
uv run eicvibe-va tokens va-state alice                      # their tokens; `revoke va-state alice ID` takes one back
uv run eicvibe-va log va-state --limit 20                    # the latest changes
```

## Simulations from the command line

A virtual run needs no server. Run a ring, look at its BPM data in the viewer, and export it:

```sh
uv run eicvibe-virtual ring FOLDER --branch rcs --out runs/rcs-1 --kick-x 1e-4
uv run eicvibe-web FOLDER --runs runs --open
uv run eicvibe-virtual export runs/rcs-1 rcs-1.h5      # turn-by-turn BPM data, HDF5 (or SDDS)
```

A commissioning task in `tasks/<name>.yaml` describes one whole simulation: where its beam starts and
what it is, whether it is a ring, a transport or a ramp, its events, and which BPM data to keep.

```sh
uv run eicvibe-virtual task FOLDER          # list the folder's tasks
uv run eicvibe-virtual task FOLDER NAME     # run one
```

## Notebooks

```sh
uv run jupyter lab
```

Or use VS Code with the checkout's `.venv` as the kernel. `eicvibe.notebook` puts the library and its
helpers in one namespace:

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

Good to know:

- Engines run in worker processes, never in the kernel, so the kernel stays free while they compute.
  Notebook code run as a script needs `if __name__ == "__main__":`.
- The interactive views (`OpticsView`, `FloorView`, `OrbitView`, `ev.chart`) need `npm run build` in
  `web/`.

Worked examples are in [notebooks/](notebooks/README.md): an RCS ramp, an orbit correction through the
virtual accelerator, BPM data written to a file and analysed, the BAR with radiation, and merging linac
bunches in the BAR. They read the machine folder from `EICVIBE_MACHINE`.

## Commands at a glance

| Command | What it does |
| --- | --- |
| `eicvibe import / check / build / pulses` | work with a machine folder |
| `eicvibe-web` | the viewer, and with `--va` the virtual accelerator |
| `eicvibe-va` | the virtual accelerator's users, tokens and logs |
| `eicvibe-virtual ring / route / task / show / export` | run a virtual ring, route or task and read its BPM data |
| `eicvibe-engine serve` | an engine on another computer, reached through ssh |

Each command explains its options with `--help`.

## Tests

```sh
uv run pytest
(cd web && npm test)
```

GitHub runs what needs neither TrackPad nor the EIN's design files on every push to `main` and every
pull request ([.github/workflows/ci.yml](.github/workflows/ci.yml)); the tests that do need them skip
themselves there, so run the whole suite here too.

## Design

The decisions behind EICViBE are recorded one subject each in [docs/adr/](docs/adr/). Good places to
start:

| Subject | ADR |
| --- | --- |
| The lattice model | [0001](docs/adr/0001-lattice-description.md) |
| Machine files, the import recipe | [0005](docs/adr/0005-machine-files.md), [0020](docs/adr/0020-import-recipe.md) |
| Engines, engine hosts | [0006](docs/adr/0006-physics-engines.md), [0015](docs/adr/0015-engine-hosts.md) |
| BPM data, virtual rings, BPM acquisitions | [0007](docs/adr/0007-bpm-data-and-virtual-rings.md), [0022](docs/adr/0022-bpm-acquisitions.md) |
| The virtual accelerator | [0008](docs/adr/0008-virtual-accelerator-service.md) |
| Notebooks | [0016](docs/adr/0016-notebooks.md) |
| Pulsed injection and extraction | [0019](docs/adr/0019-pulsed-injection-and-extraction.md) |
| Commissioning tasks | [0021](docs/adr/0021-commissioning-tasks.md) |
| Engineering data: sources, links, tools | [0024](docs/adr/0024-linked-engineering-data.md) |
