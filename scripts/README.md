# Trigger scripts

One-command demos of the NeuroAudio pipeline. Run them from anywhere; each
`cd`s to the repository root itself.

| Script | What it does |
|--------|--------------|
| [`neural-demo.sh`](neural-demo.sh) | **Milestone 5.** Trains a shared model, encodes to a `.naf` that holds only latents + a model id, decodes, and plays it — reconstruction from the on-device model. |
| [`progressive-demo.sh`](progressive-demo.sh) | **Milestones 2 & 4.** Encodes with the lossy progressive codec and plays it over a simulated slow link so you hear it sharpen. No training. |

```bash
# Neural codec, on the historical Philipp Reis phrase:
scripts/neural-demo.sh

# ...or on your own file (wav / m4a / mp3 / flac / ogg):
scripts/neural-demo.sh ~/Music/clip.m4a

# Progressive streaming demo at 96 kbit/s:
scripts/progressive-demo.sh examples/audio_horse.m4a 96
```

Outputs land in `./demo-out/` (the trained model in
`./demo-out/models/`). Delete that folder anytime to start fresh.

## Prefer the raw commands?

The scripts are thin wrappers over the CLI. The tool is built by
`cargo build -p neuroaudio-cli` and lives at `target/debug/neuroaudio`
(also as `naf`). Everything it does:

```bash
neuroaudio train <in>... --frame-len 512 --levels 8,16,32,64   # → model id
neuroaudio encode <in> <out.naf> --codec neural --model <id>   # latents only
neuroaudio encode <in> <out.naf> --codec dummy-latent          # lossy, no model
neuroaudio info   <file.naf>                                   # inspect
neuroaudio verify <file.naf>                                   # check CRCs
neuroaudio decode <file.naf> <out.wav>                         # → WAV
neuroaudio play   <file.naf> [--bandwidth-kbps N]              # → speakers
```

Run `neuroaudio --help` or `neuroaudio <command> --help` for all options.
