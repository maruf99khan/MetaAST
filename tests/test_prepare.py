import json
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import fetch_weather  # noqa: E402
import prepare_audio  # noqa: E402


def test_prepare_audio_crops_and_resamples(tmp_path):
    sr = 22050
    audio = tmp_path / "audio"
    (audio / "1").mkdir(parents=True)
    (audio / "0").mkdir()
    t = np.arange(sr * 20) / sr
    sf.write(audio / "1" / "abc123_x.wav", 0.1 * np.sin(2 * np.pi * 440 * t), sr)
    sf.write(audio / "0" / "000000_y.wav", np.stack([t * 0, t * 0], 1)[: sr * 9], sr)
    meta = pd.DataFrame({"train-test": ["train", "train"], "fold": [1, 2],
                         "filename": ["abc123_x.wav", "000000_y.wav"], "class": [1, 0],
                         "offset": [2.0, 0.0], "duration": [12.0, 9.0]})
    meta.to_csv(tmp_path / "m.csv", index=False)
    rc = prepare_audio.main(["--meta", str(tmp_path / "m.csv"), "--audio_dir", str(audio),
                             "--out", str(tmp_path / "out"), "--workers", "1"])
    assert rc == 0
    a = np.load(tmp_path / "out" / "abc123_x.npy")
    b = np.load(tmp_path / "out" / "000000_y.npy")
    assert a.dtype == np.float32 and a.ndim == 1 and len(a) == 12 * 16000
    assert len(b) == 9 * 16000
    # 440 Hz tone survives resampling
    f = np.fft.rfftfreq(len(a), 1 / 16000)[np.argmax(np.abs(np.fft.rfft(a)))]
    assert abs(f - 440) < 2
    man = pd.read_csv(tmp_path / "out" / "_manifest.csv")
    assert (man.status == "ok").all()


def test_prepare_audio_flags_short_clip(tmp_path):
    sr = 22050
    (tmp_path / "a" / "0").mkdir(parents=True)
    sf.write(tmp_path / "a" / "0" / "s.wav", np.zeros(sr * 4), sr)
    pd.DataFrame({"filename": ["s.wav"], "class": [0], "offset": [0.0], "duration": [4.0]}
                 ).to_csv(tmp_path / "m.csv", index=False)
    rc = prepare_audio.main(["--meta", str(tmp_path / "m.csv"), "--audio_dir", str(tmp_path / "a"),
                             "--out", str(tmp_path / "o"), "--workers", "1"])
    assert rc == 1


def test_parse_locations_shapes():
    assert fetch_weather.parse_locations({"0": {"lat": -34.8, "lon": 138.6}}) == {"0": (-34.8, 138.6)}
    assert fetch_weather.parse_locations([{"id": 3, "latitude": 1, "longitude": 2}]) == {"3": (1.0, 2.0)}
    assert fetch_weather.parse_locations({"locations": [{"Latitude": 1, "Longitude": 2}]}) == {"0": (1.0, 2.0)}
    assert fetch_weather.parse_coords("0=-34.79,138.63;1=1,2") == {"0": (-34.79, 138.63), "1": (1.0, 2.0)}


def test_fetch_weather_main(tmp_path):
    meta = pd.DataFrame({"train-test": ["train"] * 2, "fold": [1, 1], "filename": ["a.wav", "b.wav"],
                         "class": [0, 1], "date": ["2022-12-08", "2022-12-09"],
                         "time": ["09-05-46", "23-59-00"], "location": [0, 0], "mic": [0, 0]})
    meta.to_csv(tmp_path / "m.csv", index=False)
    (tmp_path / "loc.json").write_text(json.dumps({"0": {"lat": -34.79, "lon": 138.63}}))
    times = pd.date_range("2022-12-08", "2022-12-09 23:00", freq="h").strftime("%Y-%m-%dT%H:%M")
    hourly = {"time": list(times), **{c: [1.0] * len(times) for c in fetch_weather.F.WEATHER_FIELDS}}
    resp = mock.Mock(status_code=200)
    resp.json.return_value = {"hourly": hourly}
    with mock.patch.object(fetch_weather.requests.Session, "get", return_value=resp) as g:
        rc = fetch_weather.main(["--meta", str(tmp_path / "m.csv"), "--locations", str(tmp_path / "loc.json"),
                                 "--out", str(tmp_path / "w.csv")])
    assert rc == 0
    params = g.call_args.kwargs["params"]
    assert params["start_date"] == "2022-12-08" and params["models"] == "era5"
    w = pd.read_csv(tmp_path / "w.csv")
    assert list(w.columns) == ["location", "date", "hour"] + fetch_weather.F.WEATHER_FIELDS
    assert len(w) == 48
