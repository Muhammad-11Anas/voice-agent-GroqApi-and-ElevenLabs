"""Diagnostic: list every input device and test which ones actually open."""
from __future__ import annotations

import sounddevice as sd

import config
from audio_io import _can_open   # noqa: PLC2701 - diagnostic reuses the real probe


def main() -> None:
    hostapis = sd.query_hostapis()
    print(f"{'idx':>4}  {'host API':<16} {'in':>3}  {'rate':>6}  {'probe':<6} name")
    print("-" * 92)

    for index, device in enumerate(sd.query_devices()):
        if device["max_input_channels"] < 1:
            continue
        api = hostapis[device["hostapi"]]["name"]
        status = "OK" if _can_open(index, config.INPUT_CHANNELS) else "FAIL"
        print(f"{index:>4}  {api:<16} {device['max_input_channels']:>3}  "
              f"{int(device['default_samplerate']):>6}  {status:<6} {device['name']}")

    print(f"\nWindows default input index: {sd.default.device[0]}")
    print("Pin one by setting INPUT_DEVICE in config.py; None means auto-select.")


if __name__ == "__main__":
    main()