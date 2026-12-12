//! Fixture paths shared by the integration tests; `QORTEX_STUDENTS` points them at a fresh export (e.g. the 5090 run).
pub fn fixture(name: &str) -> String {
    let dir = std::env::var("QORTEX_STUDENTS").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures").into());
    format!("{dir}/{name}")
}
