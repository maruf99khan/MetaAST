"""The overnight queues must only contain commands the scripts accept, with unique job names."""
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cnn_baseline  # noqa: E402
import overnight  # noqa: E402
import train  # noqa: E402
import zeroshot  # noqa: E402


def test_queues_are_valid_and_unique():
    names = []
    for key, q in overnight.QUEUES.items():
        if key in ("P1", "P2"):
            continue  # same jobs as C + D (single-GPU split), checked below
        for j in q():
            names.append(j["name"])
            argv = shlex.split(j["cmd"].format(out=j["out"]))
            if argv[1] == "scripts/train.py":
                a = train.parse_args(argv[2:])  # raises SystemExit on an unknown flag
                assert a.variant and a.fold in range(1, 6)
            elif argv[1] == "scripts/zeroshot.py":
                za = zeroshot.parse_args(argv[2:])
                assert za.frames == 512 or za.backbone in ("efficientat", "passt")
            else:
                assert argv[1] == "scripts/cnn_baseline.py" and "--protocol" in argv
                cnn_baseline.parse_args(argv[2:])  # raises SystemExit on an unknown or inconsistent flag
    assert len(names) == len(set(names))


def test_queue_contents():
    a = [j["name"] for j in overnight.queue_a()]
    b = [j["name"] for j in overnight.queue_b()]
    assert len(a) == 10 + 10 + 15 + 5 + 1 + 15 and len(b) == 30 + 15 + 5 + 15
    assert a[0] == "cnn_metaast_s1_f1" and "ast_shuffle_labels_s12" in a and "m1fixed_env_s2_f5" in a and "m1hex_env_s0_f1" in a
    assert b[0] == "ast_frac10_env_s0_f1" and "cnn_frac50_s0_f5" in b and "m2nohour_env_s0_f5" in b


def test_each_job_has_its_own_output_folder():
    outs = [j["out"] for k, q in overnight.QUEUES.items() if k not in ("P1", "P2") for j in q()]
    assert len(outs) == len(set(outs))


def test_queues_of_2026_12_12():
    c = [j["name"] for j in overnight.queue_c()]
    d = [j["name"] for j in overnight.queue_d()]
    assert len(c) == 35 and len(d) == 45 and not set(c) & set(d)
    assert c[0] == "ast_st_env_s1_f1" and d[0] == "ast_st_env_s2_f1"  # self-training seeds first
    assert "m2posctrl90_s0_f5" in c and "cnn_st_s2_f5" in d and "m1m2_env_s0_f5" in d
    jobs = {j["name"]: j["cmd"] for j in overnight.queue_c() + overnight.queue_d()}
    # development runs never touch the held-out split or the env set; final configurations do
    assert "--score_env" not in jobs["m1lam01_s0_f1"] and "--score_env" not in jobs["m2abl_sensor_s0_f1"]
    assert "--score_env --score_heldout" in jobs["m1m2_env_s0_f1"] and "--selftrain" in jobs["ast_st_env_s2_f3"]
    assert "--selftrain" in jobs["cnn_st_s1_f1"] and "--variant cnn_mfcc_st" in jobs["cnn_st_s1_f1"]


def test_single_gpu_split_has_exactly_the_jobs_of_c_and_d():
    cd = {j["name"]: j for j in overnight.queue_c() + overnight.queue_d()}
    p = {j["name"]: j for j in overnight.queue_p1() + overnight.queue_p2()}
    assert len(p) == len(overnight.queue_p1()) + len(overnight.queue_p2()) == 80
    assert p == cd
    assert overnight.queue_p1()[0]["name"] == "ast_st_env_s1_f1" and len(overnight.queue_p1()) == 35


def test_backbone_queue():
    e = overnight.backbone_jobs()
    assert [j["name"] for j in e] == ["zeroshot_probe_efficientat", "zeroshot_probe_passt"]
    assert all("--backbone" in j["cmd"] for j in e)


def test_curve_queue():
    jobs = overnight.QUEUES["F"]()
    assert len(jobs) == 5 and all("--patience 100" in j["cmd"] and "--epochs 15" in j["cmd"] for j in jobs)
    assert len({j["out"] for j in jobs}) == 5


def test_queue_g_is_the_prior_05_rerun():
    g = overnight.QUEUES["G"]()
    assert len(g) == 15 and len({j["name"] for j in g}) == 15
    assert all("--selftrain" in j["cmd"] and "--st_prior 0.5" in j["cmd"] for j in g)
    assert {j["out"].split("/")[3] for j in g} == {"runs_ast_st05"}
