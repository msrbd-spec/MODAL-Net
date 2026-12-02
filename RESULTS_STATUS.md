> S7 update. Your `src/data/external.py` patch worked — the `102: AssertionError` stratified-split failures are gone (md5 of patched file: run `md5sum src/data/external.py`).
>
> But `tests/test_external_sustech.py` still shows 7 failures, all with a **new, server-only cause**, not test logic:
>
> ```
> TypeError: argument should be a str object or an os.PathLike object returning str, not <class 'bytes'>
>   File "messagestream.pyx", line 91, in scipy._lib.messagestream.MessageStream.close
>   File ".../tests/conftest.py", line 65, in guarded
>     _guard(path, f'run os.{_n} on')
>   File ".../tests/conftest.py", line 49, in _guard
>     tgt = Path(target).resolve()
> ```
>
> Cause: scipy's `MessageStream.__dealloc__` calls `os.remove(bytes_path)` during garbage collection; your `_protect_artifacts` guard in `tests/conftest.py` monkeypatches `os.remove`/`os.unlink` and runs `Path(target)`, which raises TypeError on bytes under Python 3.9. Pytest turns that into a test failure; GC timing decides which tests get hit (7 of 18 here, not always the same ones).
>
> `-p no:unraisableexception` does **not** help — same 7 failed, 11 passed.
>
> Failing now: `test_loader_excludes_grade5_and_resolves_images[jpg/stem/int]`, `test_split_independent_of_label_file_row_order`, `test_config_keeps_sustech_out_of_every_default_list`, `test_main_rejects_only_sets_with_other_modes`, `test_figures_ignore_unseen_prediction_files`.
>
> `tests/conftest.py` (md5 `9ce28c7d192aa2d5e76372ae297f842b`) is not part of `review1_code.tgz`, so I have not touched it.
>
> Server env: Python 3.9.16, pytest 8.4.2, scipy 1.13.1, scikit-learn 1.6.1, numpy 2.0.2, pandas 2.3.3.
>
> Proposed one-line fix in `conftest.py::_guard`:
> ```python
> tgt = Path(os.fsdecode(target)).resolve()   # was: Path(target).resolve()
> ```
> Shall I apply that (it keeps the guard's protection intact — `os.fsdecode` passes str through unchanged and decodes bytes), or do you want to send a new `conftest.py`?
