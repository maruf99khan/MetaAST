"""The overnight queues must only contain commands the scripts accept, with unique job names."""
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import overnight  # noqa: E402
import train  # noqa: E402
import zeroshot  # noqa: E402


def test_queues_are_valid_and_unique():
    names = []
    for q in overnight.QUEUES.values():
        for j in q():
            names.append(j["name"])
            argv = shlex.split(j["cmd"].format(out=j["out"]))
            if argv[1] == "scripts/train.py":
                a = train.parse_args(argv[2:])  # raises SystemExit on an unknown flag
                assert a.variant and a.fold in range(1, 6)
            elif argv[1] == "scripts/zeroshot.py":
                assert zeroshot.parse_args(argv[2:]).frames == 512
            else:
                assert argv[1] == "scripts/cnn_baseline.py" and "--protocol" in argv
    assert len(names) == len(set(names))


def test_queue_contents():
    a = [j["name"] for j in overnight.queue_a()]
    b = [j["name"] for j in overnight.queue_b()]
    assert len(a) == 10 + 10 + 15 + 5 + 1 + 15 and len(b) == 30 + 15 + 5 + 15
    assert a[0] == "cnn_metaast_s1_f1" and "ast_shuffle_labels_s12" in a and "m1fixed_env_s2_f5" in a and "m1hex_env_s0_f1" in a
    assert b[0] == "ast_frac10_env_s0_f1" and "cnn_frac50_s0_f5" in b and "m2nohour_env_s0_f5" in b


def test_each_job_has_its_own_output_folder():
    outs = [j["out"] for q in overnight.QUEUES.values() for j in q()]
    assert len(outs) == len(set(outs))
