//! The HTTP client every request goes through.

use std::time::Duration;

/// Timeouts per connection and per read, as client.py's requests calls have; a download may
/// take longer as a whole.
pub fn client() -> reqwest::Result<reqwest::Client> {
    reqwest::Client::builder()
        .user_agent(concat!("crowdgpt-burn/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(30))
        .read_timeout(Duration::from_secs(120))
        .build()
}
