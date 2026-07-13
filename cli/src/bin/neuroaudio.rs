//! `neuroaudio` — the NeuroAudio command-line tool (full name), per the
//! Milestone 6 spec (`neuroaudio encode …` / `neuroaudio decode …`).

fn main() -> anyhow::Result<()> {
    neuroaudio_cli::run()
}
