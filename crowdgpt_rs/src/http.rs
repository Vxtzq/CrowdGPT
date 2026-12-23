//! Small blocking HTTP layer used by the volunteer client and the dataset
//! downloader.  Every non-transport response (including 4xx/5xx) is returned as
//! an `HttpResponse` so callers can implement the coordinator's refusal rules.

use anyhow::{Result, anyhow};
use std::io::Read;
use std::time::Duration;

#[derive(Clone, Debug)]
pub struct HttpResponse {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpResponse {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    pub fn json(&self) -> Option<serde_json::Value> {
        serde_json::from_slice(&self.body).ok()
    }

    /// Short, redacted coordinator error detail (same idea as client.py's
    /// `_http_detail`).
    pub fn detail(&self) -> String {
        let mut out = String::new();
        if let Some(v) = self.json() {
            if let Some(o) = v.as_object() {
                for k in ["detail", "message", "status", "error"] {
                    if let Some(s) = o.get(k) {
                        let t = match s {
                            serde_json::Value::String(s) => s.clone(),
                            other => other.to_string(),
                        };
                        if !t.is_empty() {
                            out = t;
                            break;
                        }
                    }
                }
            } else {
                out = v.to_string();
            }
        }
        if out.is_empty() {
            out = self.text();
        }
        let lower = out.trim_start().to_ascii_lowercase();
        if (lower.starts_with("<!doctype") || lower.starts_with("<html"))
            && let (Some(a), Some(b)) = (lower.find("<title"), out.rfind("</title>"))
        {
            let open_end = out[a..].find('>').map(|p| a + p + 1).unwrap_or(0);
            if open_end > 0 && open_end <= b {
                out = out[open_end..b].to_string();
            }
        }
        let redacted = redact_ids(&out);
        let clean: Vec<&str> = redacted.split_whitespace().collect();
        let mut s = clean.join(" ");
        if s.len() > 180 {
            s.truncate(180);
        }
        s
    }
}

fn redact_ids(s: &str) -> String {
    // Redact UUID-looking tokens and IPv4 addresses without pulling in regex.
    let mut out = String::with_capacity(s.len());
    let bytes: Vec<char> = s.chars().collect();
    let mut i = 0usize;
    while i < bytes.len() {
        let c = bytes[i];
        if c.is_ascii_hexdigit() && i + 32 <= bytes.len() {
            let mut ok = true;
            let mut j = i;
            let mut hyphens = 0usize;
            while j < bytes.len() && j < i + 36 {
                let ch = bytes[j];
                if ch.is_ascii_hexdigit() {
                    j += 1;
                } else if ch == '-' {
                    hyphens += 1;
                    j += 1;
                } else {
                    break;
                }
            }
            let len = j - i;
            if !ok {
                ok = false;
            }
            if ok && len >= 32 && hyphens >= 3 {
                out.push_str("<id>");
                i = j;
                continue;
            }
        }
        if c.is_ascii_digit() {
            let mut j = i;
            let mut dots = 0usize;
            let mut seg_start = i;
            let good = true;
            while j < bytes.len() {
                if bytes[j].is_ascii_digit() {
                    j += 1;
                } else if bytes[j] == '.' && j - seg_start <= 3 {
                    dots += 1;
                    j += 1;
                    seg_start = j;
                } else {
                    break;
                }
            }
            if good
                && dots == 3
                && j - seg_start <= 3
                && (j == bytes.len() || !bytes[j].is_ascii_alphanumeric())
            {
                out.push_str("<ip>");
                i = j;
                continue;
            }
        }
        out.push(c);
        i += 1;
    }
    out
}

#[derive(Clone)]
pub struct HttpClient {
    agent: ureq::Agent,
    no_redirect: ureq::Agent,
}

impl HttpClient {
    pub fn new() -> Self {
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(15))
            .timeout_read(Duration::from_secs(120))
            .timeout_write(Duration::from_secs(120))
            .redirects(10)
            .build();
        let no_redirect = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(15))
            .timeout_read(Duration::from_secs(30))
            .redirects(0)
            .build();
        Self { agent, no_redirect }
    }

    pub fn agent(&self) -> &ureq::Agent {
        &self.agent
    }

    fn collect(status: u16, resp: ureq::Response, want_body: bool) -> Result<HttpResponse> {
        let mut headers = Vec::new();
        for name in resp.headers_names() {
            if let Some(v) = resp.header(&name) {
                headers.push((name, v.to_string()));
            }
        }
        let mut body = Vec::new();
        if want_body {
            let mut reader = resp.into_reader();
            reader
                .read_to_end(&mut body)
                .map_err(|e| anyhow!("read response body: {e}"))?;
        }
        Ok(HttpResponse {
            status,
            headers,
            body,
        })
    }

    fn finish(
        res: std::result::Result<ureq::Response, ureq::Error>,
        want_body: bool,
    ) -> Result<HttpResponse> {
        match res {
            Ok(r) => {
                let st = r.status();
                Self::collect(st, r, want_body)
            }
            Err(ureq::Error::Status(code, r)) => Self::collect(code, r, want_body),
            Err(ureq::Error::Transport(t)) => Err(anyhow!("transport error: {t}")),
        }
    }

    pub fn get(
        &self,
        url: &str,
        headers: &[(String, String)],
        timeout: Option<Duration>,
    ) -> Result<HttpResponse> {
        let mut req = self.agent.get(url);
        if let Some(t) = timeout {
            req = req.timeout(t);
        }
        for (k, v) in headers {
            req = req.set(k, v);
        }
        Self::finish(req.call(), true)
    }

    pub fn head(
        &self,
        url: &str,
        headers: &[(String, String)],
        timeout: Option<Duration>,
    ) -> Result<HttpResponse> {
        let mut req = self.agent.head(url);
        if let Some(t) = timeout {
            req = req.timeout(t);
        }
        for (k, v) in headers {
            req = req.set(k, v);
        }
        Self::finish(req.call(), false)
    }

    /// HEAD without following redirects (Hugging Face returns the content
    /// identity headers on the resolve URL itself).
    pub fn head_no_redirect(&self, url: &str, timeout: Option<Duration>) -> Result<HttpResponse> {
        let mut req = self.no_redirect.head(url);
        if let Some(t) = timeout {
            req = req.timeout(t);
        }
        Self::finish(req.call(), false)
    }

    pub fn post(
        &self,
        url: &str,
        headers: &[(String, String)],
        body: &[u8],
        timeout: Option<Duration>,
    ) -> Result<HttpResponse> {
        let mut req = self.agent.post(url);
        if let Some(t) = timeout {
            req = req.timeout(t);
        }
        for (k, v) in headers {
            req = req.set(k, v);
        }
        Self::finish(req.send_bytes(body), true)
    }

    pub fn post_json(
        &self,
        url: &str,
        headers: &[(String, String)],
        payload: &serde_json::Value,
        timeout: Option<Duration>,
    ) -> Result<HttpResponse> {
        let text = serde_json::to_string(payload)?;
        let mut h = headers.to_vec();
        h.push(("Content-Type".into(), "application/json".into()));
        self.post(url, &h, text.as_bytes(), timeout)
    }
}

pub fn header_value<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(name))
        .map(|(_, v)| v.as_str())
}
