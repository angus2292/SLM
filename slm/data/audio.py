import torchaudio

_resample_buffer = {}


def resample_to_16k(waveform, orig_sr, device):
    if orig_sr != 16000:
        if orig_sr not in _resample_buffer:
            _resample_buffer[orig_sr] = torchaudio.transforms.Resample(
                orig_freq=orig_sr, new_freq=16000
            ).to(device)

        waveform = _resample_buffer[orig_sr](waveform.to(device))
    return waveform[0].cpu().numpy()
