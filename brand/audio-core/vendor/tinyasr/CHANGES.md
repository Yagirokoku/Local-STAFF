# TinyASR in Local STAFF

Vendored from [dkaraush/tinyasr at 82df8aa](https://github.com/dkaraush/tinyasr/tree/82df8aaa266baacd80f54f80459028dd24e55b31)
under Apache-2.0. This directory contains the Rust crate without weights.
Local STAFF exposes the mean probability of text tokens from the decoder
in text.rs, file.rs and session.rs. Language and end-of-turn scores are
separate signals. No network or model installation runs during compilation.
The trailing blank line in src/lid/gemm.rs was removed.
