//! Diagnostic: list the default output device's supported configurations.
//!
//! Run with: `cargo run -p neuroaudio-player --features output --example list_audio_configs`

fn main() {
    use cpal::traits::{DeviceTrait, HostTrait};

    let host = cpal::default_host();
    let Some(device) = host.default_output_device() else {
        println!("no default output device");
        return;
    };
    println!("device: {:?}", device.name());
    match device.default_output_config() {
        Ok(config) => println!("default config: {config:?}"),
        Err(e) => println!("default config error: {e}"),
    }
    match device.supported_output_configs() {
        Ok(configs) => {
            for (i, c) in configs.enumerate() {
                println!("config {i}: {c:?}");
            }
        }
        Err(e) => println!("supported configs error: {e}"),
    }
}
