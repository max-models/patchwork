# Verification

Machine-checked proofs, in [Dafny](https://dafny.org), of properties that patchwork's
bookkeeping relies on. A proof covers every input, not a sample of them; it is about a
model of the code, written next to the Python function it models. The property tests in
`src/patchwork/tests/unit/` assert the same lemmas on the Python functions themselves, on
random inputs ([Hypothesis](https://hypothesis.readthedocs.io)), so a change to the code
that breaks a proven property fails a test.

| File | Models | Proves | Property tests |
| --- | --- | --- | --- |
| `index_box.dfy` | `_refine_box`, `_coarsen_box`, `_shared_cells`, `_overlap`, `_box` (`mesh/hierarchy.py`) | coarsen ∘ refine = id; refine ∘ coarsen = id exactly on aligned boxes; coarsen rounds down by less than a cell; refining keeps a box valid and aligned and multiplies cells and shared cells by rᵈ; `_overlap` ⇔ shared cells > 0 | `test_index_box_properties.py` |

Integers in the model are unbounded, as Python's are. Floating-point code is out of
scope here; it is checked by the convergence tests of the method cards.

Run the proofs with `make verify` (Dafny 4.11 on the `PATH`; the
[release zip](https://github.com/dafny-lang/dafny/releases) bundles .NET and Z3). CI runs
them in `.github/workflows/verify_dafny.yml` when a file here changes.
