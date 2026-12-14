// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Anti-SSRF address validation and pinned-IP Hyper upstream connector.
//!
//! Guarantees that upstream dialing connects directly to the validated, pinned
//! `SocketAddr` (derived from `cell_head_ip`) with zero DNS lookups on the
//! request path, blocking cloud metadata, link-local, loopback, unique-local,
//! and unpinned private/RFC1918 addresses unless `--allow-loopback-upstreams`
//! is explicitly enabled.

use std::fmt;
use std::future::Future;
use std::io;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use http::Uri;
use hyper::rt::{Read, ReadBufCursor, Write};
use hyper_util::client::legacy::connect::{Connected, Connection};
use hyper_util::rt::TokioIo;
use rustls::ClientConfig;
use rustls_pki_types::ServerName;
use serde::Serialize;
use tokio::net::TcpStream;
use tokio_rustls::client::TlsStream;
use tokio_rustls::TlsConnector;
use tower_service::Service;
use url::Url;

/// Structured anti-SSRF rejection reason.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SsrfError {
    pub code: &'static str,
    pub message: String,
}

impl fmt::Display for SsrfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}
impl std::error::Error for SsrfError {}
impl SsrfError {
    fn new(code: &'static str, msg: impl Into<String>) -> Self {
        Self {
            code,
            message: msg.into(),
        }
    }
}

/// Validated upstream target with an explicit pinned socket address.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PinnedEndpoint {
    pub scheme: String,
    pub host_header: String,
    pub sni_hostname: String,
    pub pinned_ip: IpAddr,
    pub port: u16,
    pub base_path: String,
}

impl PinnedEndpoint {
    pub fn socket_addr(&self) -> SocketAddr {
        SocketAddr::new(self.pinned_ip, self.port)
    }
}

/// Normalize IPv4-mapped IPv6 addresses (`::ffff:a.b.c.d`) to plain IPv4.
pub fn normalize_ip(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V6(v6) => v6.to_ipv4_mapped().map_or(IpAddr::V6(v6), IpAddr::V4),
        v4 => v4,
    }
}

fn is_v6_link_local(v6: Ipv6Addr) -> bool {
    (v6.segments()[0] & 0xffc0) == 0xfe80
}
fn is_v6_unique_local(v6: Ipv6Addr) -> bool {
    (v6.segments()[0] & 0xfe00) == 0xfc00
}
fn is_v4_cgnat(v4: Ipv4Addr) -> bool {
    let o = v4.octets();
    o[0] == 100 && (o[1] & 0xc0) == 64
}

fn is_always_forbidden(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            v4.is_unspecified()
                || v4.octets()[0] == 0
                || v4.is_link_local()
                || v4.is_multicast()
                || v4.is_broadcast()
        }
        IpAddr::V6(v6) => v6.is_unspecified() || is_v6_link_local(v6) || v6.is_multicast(),
    }
}

/// Check if an IP address is private (RFC 1918) or CGNAT (RFC 6598).
pub fn is_private_or_cgnat(ip: IpAddr) -> bool {
    match normalize_ip(ip) {
        IpAddr::V4(v4) => v4.is_private() || is_v4_cgnat(v4),
        IpAddr::V6(v6) => is_v6_unique_local(v6),
    }
}

/// Validate a probe/upstream IP matching Eyvan's `_checked_probe_address` contract.
pub fn checked_probe_address(ip: IpAddr) -> Result<IpAddr, SsrfError> {
    let norm = normalize_ip(ip);
    let err = match norm {
        IpAddr::V4(v) if v.is_unspecified() || v.octets()[0] == 0 => Some((
            "unspecified_address",
            "upstream endpoint must not resolve to an unspecified address",
        )),
        IpAddr::V6(v) if v.is_unspecified() => Some((
            "unspecified_address",
            "upstream endpoint must not resolve to an unspecified address",
        )),
        IpAddr::V4(v) if v.is_loopback() => Some((
            "loopback_address",
            "upstream endpoint must not resolve to a loopback address",
        )),
        IpAddr::V6(v) if v.is_loopback() => Some((
            "loopback_address",
            "upstream endpoint must not resolve to a loopback address",
        )),
        IpAddr::V4(v) if v.is_link_local() => Some((
            "link_local_address",
            "upstream endpoint must not resolve to a link-local or metadata address",
        )),
        IpAddr::V6(v) if is_v6_link_local(v) => Some((
            "link_local_address",
            "upstream endpoint must not resolve to a link-local address",
        )),
        IpAddr::V6(v) if is_v6_unique_local(v) => Some((
            "unique_local_address",
            "upstream endpoint must not resolve to a unique-local IPv6 address",
        )),
        IpAddr::V4(v) if v.is_multicast() || v.is_broadcast() => Some((
            "special_address",
            "upstream endpoint must not resolve to multicast or broadcast",
        )),
        IpAddr::V6(v) if v.is_multicast() => Some((
            "special_address",
            "upstream endpoint must not resolve to multicast",
        )),
        _ => None,
    };
    err.map_or(Ok(norm), |(code, msg)| Err(SsrfError::new(code, msg)))
}

fn parse_ip_str(raw: &str) -> Option<IpAddr> {
    raw.trim().trim_matches(&['[', ']'][..]).parse().ok()
}

/// Validate `endpoint_url` against `pinned_cell_ip` and produce a pinned dial target.
pub fn validate_and_pin_endpoint(
    endpoint_url: &str,
    pinned_cell_ip: Option<&str>,
    allow_loopback: bool,
) -> Result<PinnedEndpoint, SsrfError> {
    fn err(code: &'static str, msg: impl Into<String>) -> SsrfError {
        SsrfError::new(code, msg)
    }
    let parsed = Url::parse(endpoint_url)
        .map_err(|e| err("invalid_url", format!("invalid endpoint URL: {e}")))?;
    let scheme = parsed.scheme();
    if scheme != "http" && scheme != "https" {
        return Err(err(
            "invalid_scheme",
            "upstream endpoint scheme must be http or https",
        ));
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(err(
            "userinfo_forbidden",
            "upstream endpoint URL must not include userinfo credentials",
        ));
    }
    let host_str = parsed
        .host_str()
        .ok_or_else(|| err("missing_host", "upstream endpoint URL must specify a host"))?;
    let port = parsed.port_or_known_default().ok_or_else(|| {
        err(
            "missing_port",
            "upstream endpoint port could not be determined",
        )
    })?;
    let url_ip = parse_ip_str(host_str).map(normalize_ip);
    if scheme == "https" && url_ip.is_none() {
        return Err(err(
            "non_ip_https_endpoint",
            "HTTPS upstream endpoints must use a literal numeric IP matching cell_head_ip",
        ));
    }
    let pinned_ip = pinned_cell_ip
        .filter(|s| !s.trim().is_empty())
        .map(|raw| {
            parse_ip_str(raw).map(normalize_ip).ok_or_else(|| {
                err(
                    "invalid_pinned_ip",
                    "pinned cell IP is not a valid IP address",
                )
            })
        })
        .transpose()?;

    let target_ip = if allow_loopback {
        let ip = match (url_ip, pinned_ip) {
            (Some(uip), Some(p)) if uip != p => {
                return Err(err(
                    "pinned_ip_mismatch",
                    format!("endpoint IP {uip} does not match leased cell_head_ip {p}"),
                ));
            }
            (Some(uip), _) => uip,
            (None, p_opt) if host_str.eq_ignore_ascii_case("localhost") => {
                let local = IpAddr::V4(Ipv4Addr::LOCALHOST);
                if let Some(p) = p_opt.filter(|p| *p != local && !p.is_loopback()) {
                    return Err(err(
                        "pinned_ip_mismatch",
                        format!("endpoint host localhost does not match leased cell_head_ip {p}"),
                    ));
                }
                local
            }
            (None, Some(p)) => p,
            (None, None) => {
                return Err(err(
                    "unpinned_hostname",
                    "hostname upstream requires a pinned IP address or localhost",
                ))
            }
        };
        if is_always_forbidden(ip) {
            return Err(err(
                "forbidden_address",
                "link-local, unspecified, multicast, and broadcast addresses are forbidden",
            ));
        }
        ip
    } else if let Some(p) = pinned_ip {
        let checked_p = checked_probe_address(p)?;
        if let Some(uip) = url_ip {
            let checked_u = checked_probe_address(uip)?;
            if checked_u != checked_p {
                return Err(err(
                    "pinned_ip_mismatch",
                    format!(
                        "endpoint IP {checked_u} does not match leased cell_head_ip {checked_p}"
                    ),
                ));
            }
        }
        checked_p
    } else {
        let uip = url_ip.ok_or_else(|| {
            err(
                "unpinned_hostname",
                "unpinned hostname endpoints are rejected to prevent DNS rebinding",
            )
        })?;
        let checked = checked_probe_address(uip)?;
        if is_private_or_cgnat(checked) {
            return Err(err("unpinned_private_ip", format!("unpinned private/RFC1918 address {checked} is rejected without a matching cell_head_ip")));
        }
        checked
    };

    Ok(PinnedEndpoint {
        scheme: scheme.to_string(),
        host_header: parsed
            .port()
            .map_or_else(|| host_str.to_string(), |p| format!("{host_str}:{p}")),
        sni_hostname: host_str.trim_matches(&['[', ']'][..]).to_string(),
        pinned_ip: target_ip,
        port,
        base_path: parsed.path().trim_end_matches('/').to_string(),
    })
}

/// Stream wrapper supporting both plain TCP and Rustls TLS over a pinned socket.
pub enum PinnedStream {
    Plain(TokioIo<TcpStream>),
    Tls(Box<TokioIo<TlsStream<TcpStream>>>),
}

macro_rules! fwd_stream {
    ($self:expr, $method:ident ($($arg:expr),*)) => {
        match $self.get_mut() {
            Self::Plain(s) => Pin::new(s).$method($($arg),*),
            Self::Tls(s) => Pin::new(s.as_mut()).$method($($arg),*),
        }
    };
}

impl Read for PinnedStream {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: ReadBufCursor<'_>,
    ) -> Poll<io::Result<()>> {
        fwd_stream!(self, poll_read(cx, buf))
    }
}

impl Write for PinnedStream {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        fwd_stream!(self, poll_write(cx, buf))
    }
    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        fwd_stream!(self, poll_flush(cx))
    }
    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        fwd_stream!(self, poll_shutdown(cx))
    }
}

impl Connection for PinnedStream {
    fn connected(&self) -> Connected {
        Connected::new()
    }
}

/// Hyper connector that ONLY dials literal numeric IP:port authorities (zero DNS lookups).
#[derive(Clone)]
pub struct PinnedIpConnector {
    tls_connector: TlsConnector,
    connect_timeout: Duration,
    allow_loopback: bool,
}

impl PinnedIpConnector {
    pub fn new(connect_timeout: Duration, allow_loopback: bool) -> Self {
        let mut roots = rustls::RootCertStore::empty();
        roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        #[allow(deprecated)]
        let crypto = Arc::new(rustls::crypto::ring::default_provider());
        let tls_cfg = ClientConfig::builder_with_provider(crypto)
            .with_safe_default_protocol_versions()
            .expect("rustls default protocol versions")
            .with_root_certificates(roots)
            .with_no_client_auth();
        Self {
            tls_connector: TlsConnector::from(Arc::new(tls_cfg)),
            connect_timeout,
            allow_loopback,
        }
    }
}

impl Service<Uri> for PinnedIpConnector {
    type Response = PinnedStream;
    type Error = io::Error;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, dst: Uri) -> Self::Future {
        let tls = self.tls_connector.clone();
        let timeout = self.connect_timeout;
        let allow_loopback = self.allow_loopback;
        Box::pin(async move {
            let scheme = dst.scheme_str().unwrap_or("http");
            if scheme != "http" && scheme != "https" {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("unsupported upstream scheme: {scheme}"),
                ));
            }
            let host = dst.host().ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "upstream URI missing host")
            })?;
            let ip = normalize_ip(parse_ip_str(host).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "pinned connector refuses non-numeric hostnames",
                )
            })?);
            if !allow_loopback {
                checked_probe_address(ip)
                    .map_err(|e| io::Error::new(io::ErrorKind::PermissionDenied, e.to_string()))?;
            } else if is_always_forbidden(ip) {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "forbidden address in loopback mode",
                ));
            }
            let addr = SocketAddr::new(
                ip,
                dst.port_u16()
                    .unwrap_or(if scheme == "https" { 443 } else { 80 }),
            );
            let stream = tokio::time::timeout(timeout, TcpStream::connect(addr))
                .await
                .map_err(|_| {
                    io::Error::new(
                        io::ErrorKind::TimedOut,
                        format!("timed out connecting to pinned upstream {addr}"),
                    )
                })??;
            let _ = stream.set_nodelay(true);
            if scheme == "https" {
                let tls_stream =
                    tokio::time::timeout(timeout, tls.connect(ServerName::from(ip), stream))
                        .await
                        .map_err(|_| {
                            io::Error::new(
                                io::ErrorKind::TimedOut,
                                format!("TLS handshake timed out for {addr}"),
                            )
                        })??;
                Ok(PinnedStream::Tls(Box::new(TokioIo::new(tls_stream))))
            } else {
                Ok(PinnedStream::Plain(TokioIo::new(stream)))
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_metadata_loopback_and_unpinned_private_by_default() {
        assert!(validate_and_pin_endpoint("http://169.254.169.254/latest", None, false).is_err());
        assert!(validate_and_pin_endpoint(
            "http://169.254.169.254/latest",
            Some("169.254.169.254"),
            false
        )
        .is_err());
        assert!(validate_and_pin_endpoint("http://169.254.169.254/latest", None, true).is_err());
        assert!(validate_and_pin_endpoint("http://127.0.0.1:8001", None, false).is_err());
        assert!(validate_and_pin_endpoint("http://[::1]:8001", None, false).is_err());
        assert!(validate_and_pin_endpoint("http://[::ffff:127.0.0.1]:8001", None, false).is_err());
        assert!(
            validate_and_pin_endpoint("http://[::ffff:169.254.169.254]:8001", None, false).is_err()
        );
        assert!(validate_and_pin_endpoint("http://10.0.0.5:8001", None, false).is_err());
        assert!(validate_and_pin_endpoint("http://192.168.1.5:8001", None, false).is_err());
        assert!(validate_and_pin_endpoint("http://172.16.0.5:8001", None, false).is_err());
        assert!(validate_and_pin_endpoint("http://evil.example:8001", None, false).is_err());
        assert!(
            validate_and_pin_endpoint("http://user:pass@198.51.100.10:8001", None, false).is_err()
        );
    }

    #[test]
    fn allows_pinned_cell_ip_and_rejects_mismatch() {
        let pinned_vpc =
            validate_and_pin_endpoint("http://10.0.0.10:8001", Some("10.0.0.10"), false).unwrap();
        assert_eq!(
            pinned_vpc.pinned_ip,
            IpAddr::V4(Ipv4Addr::new(10, 0, 0, 10))
        );
        assert_eq!(pinned_vpc.port, 8001);

        let pinned_doc =
            validate_and_pin_endpoint("http://198.51.100.10:8001", Some("198.51.100.10"), false)
                .unwrap();
        assert_eq!(
            pinned_doc.pinned_ip,
            IpAddr::V4(Ipv4Addr::new(198, 51, 100, 10))
        );

        let mismatch =
            validate_and_pin_endpoint("http://198.51.100.11:8001", Some("198.51.100.10"), false);
        assert_eq!(mismatch.unwrap_err().code, "pinned_ip_mismatch");

        let loopback_allowed =
            validate_and_pin_endpoint("http://127.0.0.1:9000", None, true).unwrap();
        assert_eq!(loopback_allowed.pinned_ip, IpAddr::V4(Ipv4Addr::LOCALHOST));
        assert_eq!(loopback_allowed.port, 9000);

        let loopback_mismatch =
            validate_and_pin_endpoint("http://198.51.100.99:8001", Some("127.0.0.1"), true);
        assert_eq!(loopback_mismatch.unwrap_err().code, "pinned_ip_mismatch");

        let https_hostname =
            validate_and_pin_endpoint("https://replica.example:8001", Some("198.51.100.10"), false);
        assert_eq!(https_hostname.unwrap_err().code, "non_ip_https_endpoint");

        let https_ip =
            validate_and_pin_endpoint("https://198.51.100.10:8443", Some("198.51.100.10"), false)
                .unwrap();
        assert_eq!(https_ip.scheme, "https");
        assert_eq!(
            https_ip.pinned_ip,
            IpAddr::V4(Ipv4Addr::new(198, 51, 100, 10))
        );
    }
}
