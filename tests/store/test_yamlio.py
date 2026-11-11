from eicvibe.store.yamlio import read_yaml, write_yaml


def test_a_file_read_and_written_again_keeps_every_float_and_how_it_was_written(tmp_path):
    """ruamel rebuilds a float it read from its digits and exponent, and some came out a unit in the
    last place off (6.341121763384612e-05 as ...611e-05): an in-place update must not move a value."""
    path = tmp_path / "a.yaml"
    path.write_text("a: {z: 6.341121763384612e-05, w: 1.50e-05, q: 0.1, s: 1e3, n: -0.0}\n")
    write_yaml(path, read_yaml(path))
    assert path.read_text() == "a: {z: 6.341121763384612e-05, w: 1.50e-05, q: 0.1, s: 1e3, n: -0.0}\n"
    assert float(read_yaml(path)["a"]["z"]) == 6.341121763384612e-05
