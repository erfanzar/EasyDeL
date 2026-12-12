// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Cloud host interruption and Spot preemption metadata watcher.
//!
//! Mirrors `eyvan.worker.runtime.interruption_watcher` with strict link-local
//! direct HTTP (proxy bypass via `.no_proxy()`) and mandatory
//! `Metadata-Flavor: Google` response header verification on GCP.

use std::future::Future;
use std::pin::Pin;
use std::time::Duration;

use reqwest::redirect::Policy;
use serde::{Deserialize, Serialize};
use time::format_description::well_known::Rfc3339;
use time::OffsetDateTime;

pub const GCP_METADATA_BASE: &str = "http://metadata.google.internal/computeMetadata/v1";
pub const AWS_METADATA_BASE: &str = "http://169.254.169.254/latest";
pub const AZURE_METADATA_URL: &str =
    "http://169.254.169.254/metadata/scheduledevents?api-version=2020-07-01";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DetectedInterruption {
    pub kind: String,
    pub source: String,
    pub detected_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub deadline_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub notice_window_s: Option<u64>,
    pub detail: String,
}

#[derive(Debug, Clone)]
pub struct MetadataHttpResponse {
    pub status: u16,
    pub body: String,
    /// Value of the `Metadata-Flavor` HTTP response header, if present.
    pub metadata_flavor: Option<String>,
}

pub trait MetadataFetcher: Send + Sync {
    fn fetch<'a>(
        &'a self,
        method: &'a str,
        url: &'a str,
        headers: &'a [(&'a str, &'a str)],
        timeout: Duration,
    ) -> Pin<Box<dyn Future<Output = MetadataHttpResponse> + Send + 'a>>;
}

/// Direct link-local HTTP fetcher that explicitly bypasses all HTTP(S) proxies
/// and never follows redirects.
#[derive(Clone)]
pub struct DirectMetadataFetcher {
    client: reqwest::Client,
}

impl DirectMetadataFetcher {
    pub fn new() -> Result<Self, String> {
        let client = reqwest::Client::builder()
            .no_proxy()
            .redirect(Policy::none())
            .build()
            .map_err(|e| format!("could not build direct metadata HTTP client: {e}"))?;
        Ok(Self { client })
    }
}

impl MetadataFetcher for DirectMetadataFetcher {
    fn fetch<'a>(
        &'a self,
        method: &'a str,
        url: &'a str,
        headers: &'a [(&'a str, &'a str)],
        timeout: Duration,
    ) -> Pin<Box<dyn Future<Output = MetadataHttpResponse> + Send + 'a>> {
        Box::pin(async move {
            let http_method = match method {
                "PUT" => reqwest::Method::PUT,
                _ => reqwest::Method::GET,
            };
            let mut req = self.client.request(http_method, url).timeout(timeout);
            for &(k, v) in headers {
                req = req.header(k, v);
            }
            let Ok(resp) = req.send().await else {
                return MetadataHttpResponse {
                    status: 0,
                    body: String::new(),
                    metadata_flavor: None,
                };
            };
            let status = resp.status().as_u16();
            let metadata_flavor = resp
                .headers()
                .get("Metadata-Flavor")
                .and_then(|v| v.to_str().ok())
                .map(|s| s.trim().to_string());
            let body = resp.text().await.unwrap_or_default();
            MetadataHttpResponse {
                status,
                body,
                metadata_flavor,
            }
        })
    }
}

fn format_utc(dt: OffsetDateTime) -> String {
    dt.format(&Rfc3339)
        .unwrap_or_else(|_| "1970-01-01T00:00:00Z".to_string())
}

fn parse_iso_utc(raw: Option<&str>) -> Option<OffsetDateTime> {
    let trimmed = raw?.trim();
    if trimmed.is_empty() {
        return None;
    }
    OffsetDateTime::parse(trimmed, &Rfc3339).ok()
}

fn has_google_metadata_flavor(resp: &MetadataHttpResponse) -> bool {
    resp.metadata_flavor.as_deref() == Some("Google")
}

/// Parse GCP `instance/upcoming-maintenance` key-value text.
pub fn parse_gcp_upcoming_maintenance(
    body: &str,
    now: OffsetDateTime,
) -> Option<DetectedInterruption> {
    let stripped = body.trim();
    if stripped.is_empty() || stripped.eq_ignore_ascii_case("NONE") {
        return None;
    }
    let mut status = String::new();
    let mut window_start: Option<String> = None;
    let mut latest_window_start: Option<String> = None;
    let mut maint_type = String::new();
    for line in stripped.lines() {
        let mut parts = line.trim().splitn(2, char::is_whitespace);
        let Some(k) = parts.next() else {
            continue;
        };
        let Some(v) = parts.next() else {
            continue;
        };
        let val = v.trim();
        match k.trim().to_ascii_lowercase().as_str() {
            "maintenance-status" => status = val.to_ascii_uppercase(),
            "window-start-time" => window_start = Some(val.to_string()),
            "latest-window-start-time" => latest_window_start = Some(val.to_string()),
            "type" => maint_type = val.to_ascii_uppercase(),
            _ => {}
        }
    }
    let start_str = window_start.or(latest_window_start);
    if status != "PENDING" && status != "ONGOING" && start_str.is_none() {
        return None;
    }
    let deadline = parse_iso_utc(start_str.as_deref());
    let notice_window_s = deadline.map(|d| {
        let diff = (d - now).as_seconds_f64();
        if diff <= 0.0 {
            0
        } else {
            diff.round() as u64
        }
    });
    Some(DetectedInterruption {
        kind: "scheduled_maintenance".to_string(),
        source: "worker_metadata".to_string(),
        detected_at: format_utc(now),
        deadline_at: deadline.map(format_utc),
        notice_window_s,
        detail: format!(
            "gcp upcoming-maintenance status={} type={}",
            if status.is_empty() {
                "UNKNOWN"
            } else {
                &status
            },
            if maint_type.is_empty() {
                "UNKNOWN"
            } else {
                &maint_type
            }
        ),
    })
}

/// Probe GCP metadata endpoints with strict `Metadata-Flavor: Google` verification
/// on both the request and every accepted response.
pub async fn probe_gcp_interruption(
    fetcher: &dyn MetadataFetcher,
    base_url: &str,
    timeout: Duration,
    now: OffsetDateTime,
) -> Option<DetectedInterruption> {
    let base = base_url.trim_end_matches('/');
    let headers = [("Metadata-Flavor", "Google")];

    let resp = fetcher
        .fetch(
            "GET",
            &format!("{base}/instance/preempted"),
            &headers,
            timeout,
        )
        .await;
    if resp.status == 200
        && has_google_metadata_flavor(&resp)
        && resp.body.trim().eq_ignore_ascii_case("TRUE")
    {
        return Some(DetectedInterruption {
            kind: "spot_preemption".to_string(),
            source: "worker_metadata".to_string(),
            detected_at: format_utc(now),
            deadline_at: None,
            notice_window_s: Some(30),
            detail: "gcp metadata instance/preempted=TRUE".to_string(),
        });
    }

    let resp = fetcher
        .fetch(
            "GET",
            &format!("{base}/instance/maintenance-event"),
            &headers,
            timeout,
        )
        .await;
    if resp.status == 200 && has_google_metadata_flavor(&resp) {
        let event = resp.body.trim().to_ascii_uppercase();
        if !event.is_empty() && event != "NONE" {
            let notice_window_s = if event.contains("TERMINATE") { 60 } else { 300 };
            return Some(DetectedInterruption {
                kind: "scheduled_maintenance".to_string(),
                source: "worker_metadata".to_string(),
                detected_at: format_utc(now),
                deadline_at: None,
                notice_window_s: Some(notice_window_s),
                detail: format!("gcp metadata instance/maintenance-event={event}"),
            });
        }
    }

    let resp = fetcher
        .fetch(
            "GET",
            &format!("{base}/instance/upcoming-maintenance"),
            &headers,
            timeout,
        )
        .await;
    if resp.status == 200 && has_google_metadata_flavor(&resp) {
        return parse_gcp_upcoming_maintenance(&resp.body, now);
    }

    None
}

/// Probe AWS EC2 IMDSv2 Spot instance-action and rebalance recommendation endpoints.
pub async fn probe_aws_interruption(
    fetcher: &dyn MetadataFetcher,
    base_url: &str,
    timeout: Duration,
    now: OffsetDateTime,
) -> Option<DetectedInterruption> {
    let base = base_url.trim_end_matches('/');
    let token_resp = fetcher
        .fetch(
            "PUT",
            &format!("{base}/api/token"),
            &[("X-aws-ec2-metadata-token-ttl-seconds", "60")],
            timeout,
        )
        .await;
    let token = token_resp.body.trim().to_string();
    let hdr_storage: Vec<(&str, &str)> = if token_resp.status == 200 && !token.is_empty() {
        vec![("X-aws-ec2-metadata-token", token.as_str())]
    } else {
        Vec::new()
    };

    let spot = fetcher
        .fetch(
            "GET",
            &format!("{base}/meta-data/spot/instance-action"),
            &hdr_storage,
            timeout,
        )
        .await;
    if spot.status == 200 && !spot.body.trim().is_empty() {
        let doc: serde_json::Value = serde_json::from_str(&spot.body).unwrap_or_default();
        let deadline = parse_iso_utc(doc.get("time").and_then(|v| v.as_str()));
        let notice_window_s = deadline
            .map(|d| {
                let diff = (d - now).as_seconds_f64();
                if diff <= 0.0 {
                    0
                } else {
                    diff.round() as u64
                }
            })
            .unwrap_or(120);
        let action = doc
            .get("action")
            .and_then(|v| v.as_str())
            .unwrap_or("terminate");
        return Some(DetectedInterruption {
            kind: "spot_preemption".to_string(),
            source: "worker_metadata".to_string(),
            detected_at: format_utc(now),
            deadline_at: deadline.map(format_utc),
            notice_window_s: Some(notice_window_s),
            detail: format!("aws ec2 spot instance-action={action}"),
        });
    }

    let rebal = fetcher
        .fetch(
            "GET",
            &format!("{base}/meta-data/events/recommendations/rebalance"),
            &hdr_storage,
            timeout,
        )
        .await;
    if rebal.status == 200 && !rebal.body.trim().is_empty() {
        return Some(DetectedInterruption {
            kind: "scheduled_maintenance".to_string(),
            source: "worker_metadata".to_string(),
            detected_at: format_utc(now),
            deadline_at: None,
            notice_window_s: Some(300),
            detail: "aws ec2 spot rebalance recommendation".to_string(),
        });
    }
    None
}

/// Probe Azure Instance Metadata Scheduled Events.
pub async fn probe_azure_interruption(
    fetcher: &dyn MetadataFetcher,
    url: &str,
    timeout: Duration,
    now: OffsetDateTime,
) -> Option<DetectedInterruption> {
    let resp = fetcher
        .fetch("GET", url, &[("Metadata", "true")], timeout)
        .await;
    if resp.status != 200 || resp.body.trim().is_empty() {
        return None;
    }
    let doc: serde_json::Value = serde_json::from_str(&resp.body).ok()?;
    let events = doc.get("Events")?.as_array()?;
    for event in events {
        let Some(obj) = event.as_object() else {
            continue;
        };
        let event_type = obj
            .get("EventType")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if !matches!(
            event_type,
            "Preempt" | "Freeze" | "Reboot" | "Redeploy" | "Terminate"
        ) {
            continue;
        }
        let kind = if matches!(event_type, "Preempt" | "Terminate") {
            "spot_preemption"
        } else {
            "scheduled_maintenance"
        };
        let deadline = parse_iso_utc(obj.get("NotBefore").and_then(|v| v.as_str()));
        let notice_window_s = deadline
            .map(|d| {
                let diff = (d - now).as_seconds_f64();
                if diff <= 0.0 {
                    0
                } else {
                    diff.round() as u64
                }
            })
            .unwrap_or(30);
        return Some(DetectedInterruption {
            kind: kind.to_string(),
            source: "worker_metadata".to_string(),
            detected_at: format_utc(now),
            deadline_at: deadline.map(format_utc),
            notice_window_s: Some(notice_window_s),
            detail: format!("azure scheduled-event={event_type}"),
        });
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::Mutex;

    type RecordedMetadataRequest = (String, Vec<(String, String)>);

    struct FakeMetadataFetcher {
        responses: HashMap<String, MetadataHttpResponse>,
        seen_headers: Mutex<Vec<RecordedMetadataRequest>>,
    }

    impl MetadataFetcher for FakeMetadataFetcher {
        fn fetch<'a>(
            &'a self,
            _method: &'a str,
            url: &'a str,
            headers: &'a [(&'a str, &'a str)],
            _timeout: Duration,
        ) -> Pin<Box<dyn Future<Output = MetadataHttpResponse> + Send + 'a>> {
            let url_s = url.to_string();
            let hdrs = headers
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            self.seen_headers
                .lock()
                .unwrap()
                .push((url_s.clone(), hdrs));
            let resp = self
                .responses
                .get(&url_s)
                .cloned()
                .unwrap_or(MetadataHttpResponse {
                    status: 404,
                    body: String::new(),
                    metadata_flavor: None,
                });
            Box::pin(async move { resp })
        }
    }

    #[tokio::test]
    async fn gcp_probe_requires_metadata_flavor_google_response_header() {
        let base = "http://127.0.0.1:18080/computeMetadata/v1";
        let now = OffsetDateTime::from_unix_timestamp(1_780_000_000).unwrap();

        // Spoofed reply missing Metadata-Flavor: Google MUST be ignored!
        let mut bad_responses = HashMap::new();
        bad_responses.insert(
            format!("{base}/instance/preempted"),
            MetadataHttpResponse {
                status: 200,
                body: "TRUE".to_string(),
                metadata_flavor: None,
            },
        );
        let bad_fetcher = FakeMetadataFetcher {
            responses: bad_responses,
            seen_headers: Mutex::new(Vec::new()),
        };
        assert!(
            probe_gcp_interruption(&bad_fetcher, base, Duration::from_secs(2), now)
                .await
                .is_none()
        );

        // Authentic reply with Metadata-Flavor: Google succeeds
        let mut ok_responses = HashMap::new();
        ok_responses.insert(
            format!("{base}/instance/preempted"),
            MetadataHttpResponse {
                status: 200,
                body: "TRUE".to_string(),
                metadata_flavor: Some("Google".to_string()),
            },
        );
        let ok_fetcher = FakeMetadataFetcher {
            responses: ok_responses,
            seen_headers: Mutex::new(Vec::new()),
        };
        let detected = probe_gcp_interruption(&ok_fetcher, base, Duration::from_secs(2), now)
            .await
            .unwrap();
        assert_eq!(detected.kind, "spot_preemption");
        assert_eq!(detected.notice_window_s, Some(30));
        let seen = ok_fetcher.seen_headers.lock().unwrap();
        assert!(seen[0]
            .1
            .contains(&("Metadata-Flavor".to_string(), "Google".to_string())));
    }

    #[tokio::test]
    async fn gcp_probe_parses_maintenance_event_and_upcoming_maintenance() {
        let base = "http://127.0.0.1:18080/computeMetadata/v1";
        let now = OffsetDateTime::from_unix_timestamp(1_780_000_000).unwrap();

        let mut responses = HashMap::new();
        responses.insert(
            format!("{base}/instance/preempted"),
            MetadataHttpResponse {
                status: 200,
                body: "FALSE".to_string(),
                metadata_flavor: Some("Google".to_string()),
            },
        );
        responses.insert(
            format!("{base}/instance/maintenance-event"),
            MetadataHttpResponse {
                status: 200,
                body: "TERMINATE_ON_HOST_MAINTENANCE".to_string(),
                metadata_flavor: Some("Google".to_string()),
            },
        );
        let fetcher = FakeMetadataFetcher {
            responses,
            seen_headers: Mutex::new(Vec::new()),
        };
        let detected = probe_gcp_interruption(&fetcher, base, Duration::from_secs(2), now)
            .await
            .unwrap();
        assert_eq!(detected.kind, "scheduled_maintenance");
        assert_eq!(detected.notice_window_s, Some(60));
    }

    #[tokio::test]
    async fn direct_metadata_fetcher_verifies_header_against_loopback_http_server() {
        use axum::http::HeaderValue;
        use axum::response::IntoResponse;
        use axum::routing::get;
        use axum::Router;

        let fetcher = DirectMetadataFetcher::new().unwrap();
        let app = Router::new().route(
            "/computeMetadata/v1/instance/preempted",
            get(|| async {
                let mut resp = "TRUE".into_response();
                resp.headers_mut()
                    .insert("Metadata-Flavor", HeaderValue::from_static("Google"));
                resp
            }),
        );
        let listener = match tokio::net::TcpListener::bind("127.0.0.1:0").await {
            Ok(l) => l,
            Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied => return,
            Err(err) => panic!("failed to bind loopback listener: {err}"),
        };
        let addr = listener.local_addr().unwrap();
        // Skip only when an OS sandbox blocks local loopback TCP connect.
        if let Err(err) = tokio::net::TcpStream::connect(addr).await {
            if err.kind() == std::io::ErrorKind::PermissionDenied {
                return;
            }
        }
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let base = format!("http://{addr}/computeMetadata/v1");
        let now = OffsetDateTime::now_utc();
        let notice = probe_gcp_interruption(&fetcher, &base, Duration::from_secs(2), now)
            .await
            .unwrap();
        assert_eq!(notice.kind, "spot_preemption");
        assert_eq!(notice.notice_window_s, Some(30));

        server.abort();
    }
}
