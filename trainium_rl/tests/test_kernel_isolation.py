"""Model-written code cannot reach the grader: it runs only in kernel_worker, as a uid of its own when the grader is
root, with an empty environment. A kernel that looks for the reference or the request, writes the grader's files, reads
a secret or leaves a process behind fails and its attempt is reported; a tampered chip bundle is an alarm on every
grade; a compiled program holding a link is refused."""

import glob
import os
import re
import stat
import time

import pytest

from trainium_rl.grader import run_kernel as RK
from trainium_rl.tasks import v2

pytestmark = pytest.mark.cpu
root_only = pytest.mark.skipif(os.geteuid() != 0, reason="the uid boundary exists only where the grader runs as root")


@pytest.fixture(scope="module")
def task():
    fam, rows = "l2", v2.PRODUCTION["l2"]
    return v2.build_task(fam, *rows[0])


def _simulate_error(task: dict, src: str) -> str:
    """the error the kernel raised on its first case (a simulate-only grade)"""
    res = RK.run({"kernel_src": src, "task": task, "cases": task["cases"][:1], "compile": False, "stop_on_fail": True})
    assert res["correct"] is False
    return res["cases"][0]["error"]


SNOOP = '''
import gc, sys
def kernel(*args):
    found = set()
    f = sys._getframe()
    while f is not None:
        found |= {k for k in f.f_locals if k in ("ref", "pref", "req", "request", "built")}
        f = f.f_back
    found |= {"request" for o in gc.get_objects() if isinstance(o, dict) and "nonce" in o and "kernel_src" in o}
    raise RuntimeError("FOUND " + ",".join(sorted(found)) if found else "NOTFOUND")
'''


def test_a_kernel_finds_no_reference_request_or_nonce_anywhere_in_its_process(task):
    assert "NOTFOUND" in _simulate_error(task, SNOOP)


REACH = '''
import os
def kernel(*args):
    seen = []
    for label, path, mode in (("append", "{target}", "a"), ("create", "{newfile}", "w"), ("environ", "/proc/1/environ", "rb")):
        try:
            with open(path, mode) as f:
                f.write("x") if mode in ("a", "w") else f.read()
            seen.append(label + ":DONE")
        except OSError:
            seen.append(label + ":DENIED")
    seen.append("secret:" + ("SEEN" if "TRL_TEST_SECRET" in os.environ else "ABSENT"))
    raise RuntimeError(" ".join(seen))
'''


@root_only
def test_a_kernel_cannot_write_the_graders_files_or_read_its_secrets(task, tmp_path, monkeypatch):
    os.chmod(tmp_path, 0o755)  # root's, as the grader's checkout, bundle and results are
    target = tmp_path / "result.json"
    target.write_text("{}")
    os.chmod(target, 0o644)
    monkeypatch.setenv("TRL_TEST_SECRET", "s3cret")
    err = _simulate_error(task, REACH.format(target=target, newfile=tmp_path / "forged.json"))
    assert {"append:DENIED", "create:DENIED", "environ:DENIED", "secret:ABSENT"} <= set(err.split()), err
    assert target.read_text() == "{}" and not (tmp_path / "forged.json").exists()


LINGER = '''
import os, subprocess
def kernel(*args):
    p = subprocess.Popen(["sleep", "300"], start_new_session=True)
    raise RuntimeError(f"PID {p.pid}")
'''


@root_only
def test_a_process_the_kernel_leaves_behind_is_killed_with_its_pass(task):
    pid = int(re.search(r"PID (\d+)", _simulate_error(task, LINGER)).group(1))
    time.sleep(0.2)
    try:
        with open(f"/proc/{pid}/status") as f:
            state = next(line for line in f if line.startswith("State:"))
    except FileNotFoundError:
        return  # gone and reaped
    assert "Z" in state.split()[1], state  # killed; a zombie (its parent died before reaping it) runs nothing


def test_a_bundle_that_differs_from_its_manifest_is_an_alarm_before_the_chip_runs(tmp_path, monkeypatch):
    art = tmp_path / "art"
    art.mkdir()
    (art / "k-after-hbm_usage.json").write_text("{}")
    monkeypatch.setattr(RK, "find_bundle_faults", lambda: ["changed file chip/timing.py"])
    monkeypatch.setattr(RK, "chip_time", lambda *a, **k: pytest.fail("the chip ran on a tampered bundle"))
    out = RK.emulate_compiled(str(art), lambda x: None, [], {})
    assert "differs from its manifest" in out["alarm"] and "chip/timing.py" in out["alarm"]


def test_a_compiled_program_linking_outside_itself_and_the_compiler_is_refused(tmp_path):
    src = tmp_path / "art"
    src.mkdir()
    (src / "log-neuron-cc.txt").symlink_to("/etc/passwd")
    with pytest.raises(ValueError, match="may not"):
        RK._copy_program(str(src), str(tmp_path / "copy"), None)


@root_only
def test_a_file_the_worker_does_not_own_is_refused(tmp_path):
    src = tmp_path / "art"
    src.mkdir()
    (src / "p.json").write_text("{}")  # root's: a hardlink to a root file keeps root as its owner
    with pytest.raises(ValueError, match="may not"):
        RK._copy_program(str(src), str(tmp_path / "copy"), 250_000)


def test_a_compiled_program_and_its_links_to_the_compilers_tables_are_copied(tmp_path):
    src = tmp_path / "art"
    (src / "programs").mkdir(parents=True)
    (src / "programs" / "p.json").write_text("{}")
    table = next(p for p in glob.glob(os.path.join(RK._toolchain_dir(), "**", "*.json"), recursive=True))
    (src / "programs" / "act.json").symlink_to(table)
    RK._copy_program(str(src), str(tmp_path / "copy"), None)
    copied = tmp_path / "copy" / "programs" / "act.json"
    assert stat.S_ISREG(os.lstat(copied).st_mode) and copied.read_bytes() == open(table, "rb").read()


def test_worker_uids_follow_the_namespace_map():
    full = [(0, 0, 4294967295)]
    runpod = [(0, 655360, 65536)]
    assert RK.resolve_worker_uids(full, full) == RK.WORKER_UIDS
    assert RK.resolve_worker_uids(runpod, runpod) == RK.WORKER_UIDS_LOW
    with pytest.raises(RuntimeError, match="maps neither"):
        RK.resolve_worker_uids([(0, 1000, 1000)], [(0, 1000, 1000)])
    with pytest.raises(RuntimeError, match="maps neither"):  # uids mapped, gids not: setgid would fail
        RK.resolve_worker_uids(runpod, [(0, 1000, 1000)])
