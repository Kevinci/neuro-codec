//! CRC-32 (IEEE 802.3, reflected, polynomial `0xEDB88320`).
//!
//! **Design:** implemented locally (~30 lines, table built at compile time)
//! instead of pulling in a crate, so `neuroaudio-core` stays dependency-free
//! (decision D2). This is the same CRC variant used by PNG, gzip and zlib,
//! which makes third-party implementations of the spec trivial to validate.
//!
//! **Limitations:** a byte-at-a-time table lookup, not the fastest possible
//! implementation. Integrity checking is not on the decode hot path, so this
//! is deliberate — correctness over optimization.

const fn build_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

static TABLE: [u32; 256] = build_table();

/// Compute the CRC-32 of `data` in one shot.
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc = (crc >> 8) ^ TABLE[((crc ^ byte as u32) & 0xFF) as usize];
    }
    crc ^ 0xFFFF_FFFF
}

#[cfg(test)]
mod tests {
    use super::crc32;

    #[test]
    fn known_vectors() {
        // Standard check value for CRC-32/ISO-HDLC.
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
        assert_eq!(crc32(b"NeuroAudio"), crc32(b"NeuroAudio"));
        assert_ne!(crc32(b"NeuroAudio"), crc32(b"neuroaudio"));
    }
}